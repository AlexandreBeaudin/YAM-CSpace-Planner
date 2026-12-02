#!/usr/bin/env python3
"""Clear-scene kinematic tabletop experiment using the lab's pose tools."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import time

import astra_run as run  # Sets up the vendored policy and tool imports.
import httpx
import numpy as np
from PIL import Image

from cspace_transit import plan_transit
from demo import offline_only
from planned_motion import PlanningError
from sim_tabletop_render import IMAGE_CENTER, SIZE, WorkcellRenderer, image_point


MODEL = 'gpt-6.2-astra'
MOTION_TOOLS = {'move_gripper_to_pose', 'set_gripper', 'pick_and_place'}
BLOCK_SIZE = .06
GRASP_TOLERANCE_M = .012


class TabletopSimulation:
    """Ideal joint tracking, a fixed table, and a cube that can be held or dropped."""

    def __init__(self, planner, seed, *, layout='classic', overhead_offset_mm=(0., 0.), obstacle_demo=False):
        self.planner = planner
        self.overhead_offset_mm = np.asarray(overhead_offset_mm, dtype=float)
        self.joints = np.array([.30, 1.15, 1.06, -1.47, 0., -.36, 1., 0., 0., 0., 0., 0., 0., 1.])
        position, rotation = planner.fk(self.joints[:7])
        self.center = position[:2].copy()
        self.table_z = float(position[2] - .09)
        rng = np.random.default_rng(seed)
        if layout == 'varied':
            side = rng.choice([-1, 1])
            block_xy = [rng.uniform(.064, .125), side * rng.uniform(.056, .103)]
            goal_xy = [rng.uniform(.064, .125), -side * rng.uniform(.056, .103)]
        else:
            block_xy = [.105, .066] + rng.uniform(-.004, .004, 2)
            goal_xy = [.08, -.072] + rng.uniform(-.004, .004, 2)
        self.block = np.r_[self.center + block_xy, self.table_z + BLOCK_SIZE / 2]
        self.goal = np.r_[self.center + goal_xy, self.table_z]
        self.fixture = None
        if obstacle_demo:
            middle = (self.block[:2] + self.goal[:2]) / 2
            self.fixture = (np.r_[middle + [.010, 0.], self.table_z + .045],
                            np.array([.014, .014, .045]))
        self.yaw = float(np.arctan2(rotation[1, 1], rotation[0, 1]))
        self.offset = None
        self.block_rotation = np.eye(3)
        self.attachment_rotation = None
        self.lifted = self.released_at_surface = False
        self.renderer = WorkcellRenderer(planner, self.center, self.table_z, self.goal, BLOCK_SIZE,
                                         fixture=self.fixture)
        self.steps = 0
        self.frames = {}
        self.approach_errors_mm = []
        self.first_close = None

    def calibration(self):
        transform = np.eye(4)
        transform[:3, 3], transform[:3, :3] = self.renderer.main
        # Shift only the planner's estimate. The rendered image and table stay fixed.
        transform[:2, 3] += self.overhead_offset_mm / 1000
        focal = self.renderer.main_focal
        return dict(arm_side='left', main_size_px=SIZE,
                    main_intrinsics_px=[focal, focal, *IMAGE_CENTER],
                    left_base_T_main_optical=transform.tolist(),
                    table_point_left_base_m=[*self.center, self.table_z], table_normal_left_base=[0, 0, 1])

    def get_joint_state(self):
        return self.joints.copy()

    def get_diagnostics(self):
        return {'followers': {'left': {'source_time_ns': time.time_ns(), 'position': self.joints[:7].copy()}}}

    def command_joint_state(self, target):
        old_opening = self.joints[6]
        self.joints = target.copy()
        self.steps += 1
        position, rotation = self.planner.fk(target[:7])
        if self.offset is not None:
            self.block = position + rotation @ self.offset
            self.block_rotation = rotation @ self.attachment_rotation
            if target[6] >= .5:
                self.released_at_surface = self.lifted and self.block[2] <= self.table_z + BLOCK_SIZE / 2 + .009
                self.block[2] = self.table_z + BLOCK_SIZE / 2
                yaw = np.arctan2(self.block_rotation[1, 0], self.block_rotation[0, 0])
                self.block_rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0.],
                                                [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]])
                self.offset = None
                self.attachment_rotation = None
            elif self.block[2] > self.table_z + BLOCK_SIZE / 2 + .025:
                self.lifted = True
        elif old_opening >= .5 > target[6]:
            error = position - self.block
            grasped = bool(np.linalg.norm(error) <= GRASP_TOLERANCE_M)
            if self.first_close is None:
                self.first_close = dict(xy_error_mm=float(1000 * np.linalg.norm(error[:2])),
                                        grasped=grasped)
            if grasped:
                self.offset = rotation.T @ (self.block - position)
                self.attachment_rotation = rotation.T @ self.block_rotation
                self.lifted = self.released_at_surface = False
        return {'applied_joint_state': target.copy(), 'limited': False, 'accepted_time_ns': time.time_ns()}

    def check_path(self, path, context, observation):
        """Check sampled tool clearance and the simplified carried cube envelope."""
        offset = self.offset
        attachment = self.attachment_rotation
        if context.get('segment') == 'transfer_cube':
            _, rotation = self.planner.fk(path[0])
            offset = rotation.T @ (self.block - np.asarray(context['pickup_position_m']))
            attachment = rotation.T @ self.block_rotation
        # Provisional simulation geometry. The fixture test covers the gripper
        # proxy and carried cube. A station checker must cover the entire arm.
        def fixture_hit(center, half_extent):
            if self.fixture is None:
                return False
            fixture_center, fixture_half = self.fixture
            return bool(np.all(np.abs(center - fixture_center) <= fixture_half + half_extent + .003))

        previous_opening = path[0, 6]
        for point in path:
            position, rotation = self.planner.fk(point)
            opening = point[6]
            if position[2] < self.table_z + .002:
                return False
            if fixture_hit(position, .020) or fixture_hit(position - .04 * rotation[:, 2], .020):
                return False
            if offset is not None:
                carried_center = position + rotation @ offset
                if carried_center[2] < self.table_z + BLOCK_SIZE / 2 - .002:
                    return False
                if self.fixture is not None and fixture_hit(
                    carried_center, np.abs(rotation @ attachment).sum(axis=1) * BLOCK_SIZE / 2
                ):
                    return False
                if opening >= .5:
                    offset = None
            elif previous_opening >= .5 > opening:
                if np.linalg.norm(position - self.block) <= GRASP_TOLERANCE_M:
                    offset = rotation.T @ (self.block - position)
                    attachment = rotation.T @ self.block_rotation
                elif context.get('action') == 'pick_and_place':
                    return False
            previous_opening = opening
        return True

    def placed_on_x(self):
        position, _ = self.planner.fk(self.joints[:7])
        return bool(self.offset is None and self.released_at_surface and self.joints[6] >= .95
                    and np.linalg.norm(self.block[:2] - self.goal[:2]) <= .012
                    and (position[2] >= self.table_z + .06 or np.linalg.norm(position[:2] - self.goal[:2]) >= .05))

    def pickup_alignment(self):
        first = self.approach_errors_mm[0] if self.approach_errors_mm else None
        close = self.first_close['xy_error_mm'] if self.first_close else None
        return dict(pre_close_pose_errors_xy_mm=self.approach_errors_mm,
                    first_approach_xy_error_mm=first, first_close_xy_error_mm=close,
                    improvement_mm=first - close if first is not None and close is not None else None,
                    first_close_grasped=self.first_close['grasped'] if self.first_close else None,
                    recovered_from_outside_grasp_tolerance=bool(
                        len(self.approach_errors_mm) >= 2 and first > 1000 * GRASP_TOLERANCE_M
                        and self.first_close and self.first_close['grasped']))

    def frame(self, view, timeout):
        # During motion, render at 5 fps in the nominal 30 Hz trajectory. Each
        # model decision flushes the cache and sees the exact current pose.
        key = (view, self.steps // 6)
        if view not in self.frames or self.frames[view][0] != key:
            image = self.renderer.render(view, self.joints[:7], self.block,
                                         self.block_rotation, self.offset is not None)
            output = BytesIO()
            image.save(output, format='JPEG', quality=89)
            self.frames[view] = key, output.getvalue()
        return self.frames[view][1], time.time_ns(), time.monotonic_ns()

    def scripted_decisions(self):
        def hover(point):
            height = .09
            pixel = image_point([*point[:2], self.table_z + height], self.renderer.main, self.renderer.main_focal)
            return dict(u=pixel[0] / 639, v=pixel[1] / 479, height_m=height,
                        yaw_rad=self.yaw, note='Scripted smoke-test destination')

        step = self.steps
        yield 'move_gripper_to_pose', hover(self.block)
        if self.steps == step:
            yield 'give_up', dict(reason='The approach to the cube was rejected.', hindsight='None')
            return
        yield 'set_gripper', dict(opening=0., contact_height_m=BLOCK_SIZE / 2, note='Scripted pickup')
        if not self.lifted or self.offset is None:
            yield 'give_up', dict(reason='The cube did not lift with the gripper. Stopping before transfer to X.',
                                  hindsight='This scripted baseline uses fixed targets without visual correction.')
            return
        step = self.steps
        yield 'move_gripper_to_pose', hover(self.goal)
        if self.steps == step:
            yield 'give_up', dict(reason='The transfer to X was rejected. Holding the cube in place.', hindsight='None')
            return
        yield 'set_gripper', dict(opening=1., contact_height_m=BLOCK_SIZE / 2 + .002, note='Scripted placement')
        if self.placed_on_x():
            yield 'done', dict(summary='Scripted placement verified in the simulator.', hindsight='None')
        else:
            yield 'give_up', dict(reason='The cube did not end up centered on X.',
                                  hindsight='This scripted baseline uses fixed targets without visual correction.')

    def scripted_visual_hover(self, correct):
        transform = np.asarray(self.calibration()['left_base_T_main_optical'])
        estimated_main = (transform[:3, 3], transform[:3, :3])
        _, _, project = run.tabletop_projection(self.calibration(), SIZE)
        image_scale = np.asarray(SIZE) - 1
        hover_height = .09

        def pink_pixel(view):
            self.frames.pop(view, None)
            jpg, _, _ = self.frame(view, 1.)
            red, green, blue = np.moveaxis(np.asarray(Image.open(BytesIO(jpg)), dtype=float), -1, 0)
            y, x = np.nonzero((red > 100) & (red > 1.45 * green) & (blue > 1.15 * green))
            if len(x) < 30:
                raise ValueError(f'Pink cube is obscured in the {view} image.')
            return np.array([np.median(x), np.median(y)])

        def hover(point, note):
            u, v = image_point(point, estimated_main, self.renderer.main_focal) / image_scale
            return dict(u=float(u), v=float(v), height_m=hover_height, yaw_rad=self.yaw, note=note)

        u, v = pink_pixel('main') / image_scale
        coarse = project(dict(u=float(u), v=float(v)), BLOCK_SIZE, 'pink cube')
        coarse[2] = self.table_z + hover_height
        start_step = self.steps
        yield 'move_gripper_to_pose', hover(coarse, 'Approach using the biased overhead map.')
        if self.steps == start_step:
            yield 'give_up', dict(reason='The coarse hover was rejected.', hindsight='None')
            return
        if correct:
            position, rotation = self.planner.fk(self.get_joint_state()[:7])
            (eye, axes), focal = self.renderer.camera('left', position, rotation)
            try:
                pixel = pink_pixel('left')
            except ValueError as exc:
                yield 'give_up', dict(reason=str(exc), hindsight='The coarse hover could not be refined.')
                return
            ray = axes @ [*((pixel - IMAGE_CENTER) / focal), 1.]
            distance = (self.table_z + BLOCK_SIZE - eye[2]) / ray[2]
            refined = eye + distance * ray
            refined[2] = coarse[2]
            if not np.isfinite(refined).all() or distance <= 0 or np.linalg.norm(refined[:2] - position[:2]) > .05:
                yield 'give_up', dict(reason='Wrist correction falls outside the 50 mm refinement envelope.',
                                      hindsight='None')
                return
            start_step = self.steps
            yield 'move_gripper_to_pose', hover(refined, 'Refine XY from the fresh wrist image and measured pose.')
            if self.steps == start_step:
                yield 'give_up', dict(reason='The visual correction was rejected.', hindsight='None')
                return
        yield 'done', dict(summary='Hover complete with open gripper.', hindsight='None')

    def scripted_pick_place(self):
        def pixel(point):
            u, v = image_point(point, self.renderer.main, self.renderer.main_focal)
            return dict(u=u / 639, v=v / 479)

        yield 'pick_and_place', dict(
            cube=pixel(self.block + [0., 0., BLOCK_SIZE / 2]), destination=pixel(self.goal),
            cube_height_m=BLOCK_SIZE, pickup_height_m=BLOCK_SIZE / 2,
            release_height_m=BLOCK_SIZE / 2 + .002, hover_height_m=.09, yaw_rad=self.yaw,
            note='Pink cube and placement mark visible in the overhead view.')
        yield 'give_up', dict(reason='The planned pick and place was rejected.', hindsight='None')


class FastSimulatedArm(run.StationArm):
    observation_frame_source = 'preview_recording'
    policy_cameras = ('main', 'left')
    include_main_comparison = False

    def __init__(self, *args, main_only=False, transit_mode=None, seed=0, **kwargs):
        if main_only:
            self.policy_cameras = ('main',)
        super().__init__(*args, **kwargs)
        self.transit_mode = transit_mode
        self.transit_seed = seed
        self.plan_pose_transit = self._plan_pose_transit if transit_mode else None

    def _plan_pose_transit(self, start, target, context, observation, max_steps):
        low, high = self.space.low.copy(), self.space.high.copy()
        bounds = self.pose_planner.model.jnt_range[self.pose_planner.joints]
        low[:6] = np.maximum(low[:6], bounds[:, 0])
        high[:6] = np.minimum(high[:6], bounds[:, 1])
        plan = plan_transit(
            start, target, low, high, lambda path: self.path_clearance_check(path, context, observation),
            search=self.transit_mode == 'detour', seed=self.transit_seed,
            max_steps=max_steps - self.t if max_steps is not None else run.MAX_STEPS)
        self.record(dict(kind='transit_plan', step=self.t, target_position_m=context['position_m'],
                         carrying_cube=(context.get('segment') == 'transfer_cube'
                                        or self.preview.offset is not None), **plan.evidence))
        if plan.waypoints is None:
            raise PlanningError('transit rejected: ' + plan.evidence['status'].replace('_', ' '))
        context['transit'] = plan.evidence
        return plan.waypoints

    def observation_guidance(self):
        if self.policy_cameras == ('main',):
            return 'The overhead main image is the available camera view. Review it and the latest readback.'
        return super().observation_guidance()

    def decision_observation(self, rollout_observation):
        self.preview.frames.clear()
        return super().decision_observation(rollout_observation)

    def observe(self):
        observation = super().observe()
        if self.journal is not None:
            replay_views = ('spectator', 'left') if self.policy_cameras == ('main',) else ('spectator',)
            for view in replay_views:
                raw, wall, mono = self.preview.frame(view, 1.)
                self.journal.frame(view, raw, wall, mono, source='preview_recording')
        return observation

    def step(self, action):
        result = super().step(action)
        sim = self.preview
        if action.meta.get('tabletop_action') == 'move_gripper_to_pose' and sim.first_close is None:
            position, _ = sim.planner.fk(sim.joints[:7])
            sim.approach_errors_mm.append(float(1000 * np.linalg.norm(position[:2] - sim.block[:2])))
        return result

    def verify_pickup(self, observation):
        return self.preview.lifted and self.preview.offset is not None

    def verify_placement(self, observation):
        return self.preview.placed_on_x()

    def wait_for_next_waypoint(self, started):
        # The shared planner still computes nominal 30 Hz waypoints.
        pass


class TrialTransport(run.GatewayTransport):
    def __init__(self, inner, max_calls):
        super().__init__(inner, max_calls=max_calls)
        self.replies = []

    def handle_request(self, request):
        response = super().handle_request(request)
        tools = []
        if response.is_success:
            tools = [item.get('name') for item in response.json().get('output', [])
                     if item.get('type') == 'function_call']
        self.replies.append({'status': response.status_code, 'tools': tools})
        return response


def simulate(output, seed, model, use_astra, max_calls, *, layout='classic',
             overhead_offset_mm=(0., 0.), main_only=False, transit_mode=None, one_shot=False,
             visual_hover=None):
    simulator = TabletopSimulation(run.PosePlanner(arm_type='yam_pro'), seed,
                                   layout=layout, overhead_offset_mm=overhead_offset_mm,
                                   obstacle_demo=transit_mode is not None)
    projection = run.tabletop_projection(simulator.calibration(), SIZE)
    arm = FastSimulatedArm(simulator, simulator, {'joint_limits': [[-3., 3.]] * 14}, simulated=True,
                           task_id='tabletop-pose', pose_planner=simulator.planner, pose_projection=projection,
                           path_clearance_check=simulator.check_path, main_only=main_only,
                           transit_mode=transit_mode, seed=seed)
    arm.one_shot_pick_place = one_shot
    spec = run.task_configuration('tabletop-pose', 'left')
    spec['instruction'] += f' The foam cube is {BLOCK_SIZE:g} m tall.'
    if one_shot:
        spec['prompt'] = spec['prompt'].with_name('one_shot_prompt.txt')
    decisions = (simulator.scripted_pick_place() if one_shot else simulator.scripted_decisions()) if not use_astra else None
    if visual_hover:
        spec['instruction'] = 'Hover above the pink cube with the left gripper open.'
        decisions = simulator.scripted_visual_hover(correct=visual_hover == 'corrected')

    def scripted_response(request):
        name, args = next(decisions)
        return httpx.Response(200, json={'status': 'completed', 'output': [dict(
            type='function_call', call_id=str(transport.calls), name=name, arguments=json.dumps(args))]})

    environment = None if use_astra else {'RHOS_API_KEY': 'mock-transport'}
    transport = TrialTransport(None if use_astra else httpx.MockTransport(scripted_response), max_calls)
    transport.timing_sink = arm.record
    policy = run.make_policy(transport, arm.pre_check, env=environment, station=arm, prompt_path=spec['prompt'],
                             model=model, max_llm_calls=max_calls, model_attempts=1, timeout_s=120.)
    output.mkdir(parents=True, exist_ok=False)
    error = None
    completed = False
    try:
        if use_astra:
            log = run.execute(policy, arm, output, task_spec=spec, store_frames=False)
        else:
            with offline_only():
                log = run.execute(policy, arm, output, task_spec=spec, store_frames=False)
        completed = log.status == 'success'
        if not completed:
            evidence = log.to_dict()
            error = next((sample['error'] for sample in evidence.get('samples', []) if sample.get('error')),
                         evidence.get('error') or f'Evaluation ended with status {log.status}')
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        transport.close()
    if error:
        key = os.environ.get('RHOS_API_KEY') if use_astra else None
        error = str(error).replace(key, '[redacted]') if key else str(error)
    moves = [event['action'] for event in arm.events if event['kind'] == 'tabletop_completed']
    requested_moves = [name for reply in transport.replies for name in reply['tools'] if name in MOTION_TOOLS]
    termination_reasons = [reason for event in arm.events if event['kind'] == 'policy_termination'
                           for reason in event['termination_reasons']]
    done = 'done' in termination_reasons
    placed = simulator.placed_on_x()
    report = dict(mode='astra' if use_astra else 'scripted', model=model if use_astra else None,
                  seed=seed, policy_cameras=list(arm.policy_cameras), model_calls=transport.calls if use_astra else 0, policy_replies=transport.replies,
                  requested_motion_calls=requested_moves, completed_cartesian_actions=moves,
                  placed_on_x=placed, ended_with_done=done, evaluation_completed=completed,
                  termination_reasons=termination_reasons,
                  four_action_success=bool(completed and done and placed and len(moves) == len(requested_moves) == 4),
                  error=error)
    if one_shot:
        report['policy_requests'] = transport.calls
        report['one_call_success'] = bool(completed and done and placed and
                                          moves == requested_moves == ['pick_and_place'] and transport.calls == 1)
    if visual_hover:
        errors = simulator.approach_errors_mm
        report['visual_hover'] = dict(
            mode=visual_hover, xy_errors_mm=errors, open_gripper=bool(simulator.joints[6] >= .95),
            replies=transport.calls, hover_completed=bool(completed and done and len(errors) ==
                                                           (2 if visual_hover == 'corrected' else 1)))
    if layout != 'classic' or np.any(simulator.overhead_offset_mm) or main_only:
        report['calibration_experiment'] = dict(
            layout=layout, overhead_offset_mm=simulator.overhead_offset_mm.tolist(),
            pickup=simulator.pickup_alignment(),
            final_block_xy_error_mm=float(1000 * np.linalg.norm(simulator.block[:2] - simulator.goal[:2])))
    if transit_mode:
        fixture_center, fixture_half = simulator.fixture
        report['transit_experiment'] = dict(
            planner=transit_mode, fixture_center_m=fixture_center.tolist(), fixture_size_m=(2*fixture_half).tolist(),
            plans=[{key: value for key, value in event.items() if key != 'kind'}
                   for event in arm.events if event['kind'] == 'transit_plan'])
    run.atomic_json(output / 'attempt-result.json', report)
    if (output / 'station-events.jsonl').exists():
        title = 'YAM obstacle detour experiment' if transit_mode else 'YAM clear-scene pose simulation'
        run.export_replay(output, title=title, harness_label='Kinematic simulation')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--astra', action='store_true', help='Call the lab gateway using RHOS_API_KEY')
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--layout', choices=['classic', 'varied'], default='classic',
                        help='Use varied block and X positions sampled from the seed')
    parser.add_argument('--overhead-offset-mm', type=float, nargs=2, default=(0., 0.), metavar=('DX', 'DY'),
                        help='Bias overhead projection along the left base X/Y axes')
    parser.add_argument('--main-only', action='store_true',
                        help='Withhold the wrist camera from the policy for the comparison run')
    parser.add_argument('--obstacle-demo', choices=('direct', 'detour'),
                        help='Add a fixture and compare direct-only planning with C-space detours')
    parser.add_argument('--one-shot', action='store_true', help='Plan and execute the task in one tool call')
    parser.add_argument('--visual-hover', choices=('coarse-only', 'corrected'),
                        help='Compare scripted open-gripper hovers with and without wrist image refinement')
    parser.add_argument('--max-calls', type=int, default=12)
    parser.add_argument('--output', type=Path, required=True, help='New directory for the report and replay')
    args = parser.parse_args()
    if args.astra and not os.environ.get('RHOS_API_KEY'):
        parser.error('--astra requires RHOS_API_KEY in the environment')
    if args.visual_hover and (args.astra or args.one_shot or args.main_only):
        parser.error('--visual-hover requires the scripted pose tools and both camera views')
    if args.max_calls < 1 or args.seed < 0:
        parser.error('max-calls must be positive and seed must be nonnegative')
    if not np.all(np.isfinite(args.overhead_offset_mm)):
        parser.error('--overhead-offset-mm requires finite numbers')
    if args.output.exists():
        parser.error('--output must be a new directory')
    report = simulate(args.output, args.seed, args.model, args.astra, args.max_calls,
                      layout=args.layout, overhead_offset_mm=args.overhead_offset_mm, main_only=args.main_only,
                      transit_mode=args.obstacle_demo, one_shot=args.one_shot, visual_hover=args.visual_hover)
    print(json.dumps(report, indent=2))
    if args.visual_hover:
        return 0 if report['visual_hover']['hover_completed'] else 1
    if args.one_shot:
        return 0 if report['one_call_success'] else 1
    if 'calibration_experiment' in report or args.obstacle_demo:
        return 0 if report['placed_on_x'] and report['ended_with_done'] and report['evaluation_completed'] else 1
    return 0 if report['four_action_success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
