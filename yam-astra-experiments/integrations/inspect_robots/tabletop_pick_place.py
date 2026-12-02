"""Plan a complete tabletop pick and place from one policy tool call."""

import numpy as np

from inspect_robots import Action, ActionChunk
from inspect_robots.tools import Tool, ToolResult
from planned_motion import PlanningError, trajectory
from tabletop_targets import top_down_grasp_rotation


def pick_place_tool(arm, max_steps):
    def execute(args, observation):
        arm.check()
        arm._approved_path = []
        try:
            if not args['note'].strip():
                raise PlanningError('Describe the visible cube and target before planning.')
            pickup_height = args['pickup_height_m']
            release_height = args['release_height_m']
            hover = args['hover_height_m']
            cube_height = args['cube_height_m']
            yaw = args['yaw_rad']
            if not np.all(np.isfinite([pickup_height, release_height, hover, cube_height, yaw])):
                raise PlanningError('Heights and jaw angle must be finite.')
            if not (0 < pickup_height <= cube_height < hover and 0 < release_height < hover):
                raise PlanningError('Hover must be above the cube and both contact heights.')
            start = arm.last.copy()
            measured = np.asarray(arm.measured_feedback()['position'])
            if start[6] < .95 or measured[6] < .95 or np.max(np.abs(measured[:6] - start[:6])) > .008:
                raise PlanningError('Start with the arm settled and the gripper open.')
            frame, normal, project = arm.pose_projection
            surface = project(args['destination'], 0., 'placement mark')
            top = project(args['cube'], cube_height, 'cube top')
            target_pick = top + (pickup_height - cube_height) * normal
            target_release = surface + release_height * normal
            position, current_rotation = arm.pose_planner.fk(start)
            rotation = top_down_grasp_rotation([np.cos(yaw), np.sin(yaw), 0.], normal, current_rotation)
            start_height = float(normal @ (position - surface))
            context = dict(action='pick_and_place', frame=frame, step=arm.t, active_arm=arm.active_side,
                           measured_joints=measured.tolist(), parked_joints=arm.initial[arm.parked_slice].tolist(),
                           arguments=args, segments=[], pickup_position_m=target_pick.tolist(),
                           release_position_m=target_release.tolist())
            current = start
            paths = []

            def append(name, path):
                paths.append(path)
                context['segments'].append(dict(name=name, waypoints=len(path)))
                return path[-1].copy()

            if start_height < hover:
                goal = arm.pose_planner.solve(current, position + (hover - start_height) * normal,
                                             current_rotation, arm.space.low, arm.space.high)
                current = append('initial_lift', trajectory(current, goal))
            for name, point in (
                ('approach_cube', top + (hover - cube_height) * normal),
                ('descend_to_cube', target_pick),
                ('close_gripper', None),
                ('lift_cube', top + (hover - cube_height) * normal),
                ('transfer_cube', surface + hover * normal),
                ('lower_to_target', target_release),
                ('open_gripper', None),
                ('retreat', surface + hover * normal),
            ):
                if point is None:
                    goal = current.copy()
                    goal[6] = float(name == 'open_gripper')
                else:
                    goal = arm.pose_planner.solve(current, point, rotation, arm.space.low, arm.space.high)
                transit = getattr(arm, 'plan_pose_transit', None)
                if name == 'transfer_cube':
                    before_transfer = sum(map(len, paths))
                if name == 'transfer_cube' and (callable(transit) or not arm.info.is_simulated):
                    transfer_context = {**context, 'segment': name, 'target_joints': goal.tolist(),
                                        'position_m': point.tolist()}
                    if callable(transit):
                        remaining = max_steps - before_transfer if max_steps is not None else None
                        path = transit(current, goal, transfer_context, observation, remaining)
                    else:
                        from cspace_transit import plan_transit

                        def transfer_clear(path):
                            path.flags.writeable = False
                            return arm.path_clearance_check(path, transfer_context, observation)

                        bounds = arm.pose_planner.model.jnt_range[arm.pose_planner.joints]
                        low, high = arm.space.low.copy(), arm.space.high.copy()
                        low[:6] = np.maximum(low[:6], bounds[:, 0])
                        high[:6] = np.minimum(high[:6], bounds[:, 1])
                        plan = plan_transit(current, goal, low, high, transfer_clear,
                                            search=True, max_steps=max_steps - arm.t - before_transfer)
                        arm.record(dict(kind='transit_plan', step=arm.t, **plan.evidence))
                        if plan.waypoints is None:
                            raise PlanningError('Transfer rejected: ' + plan.evidence['status'])
                        path = plan.waypoints
                else:
                    path = trajectory(current, goal)
                current = append(name, path)

            points = np.concatenate(paths)
            if max_steps is not None and arm.t + len(points) > max_steps:
                raise PlanningError('Pick and place exceeds the remaining waypoint budget.')
            context['target_joints'] = current.tolist()

            def whole_path_clear(path):
                return arm.path_clearance_check(path, context, observation)

            if message := arm.pre_check(points, planned=True, planned_checker=whole_path_clear):
                raise PlanningError(message)
        except (AttributeError, KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
            return ToolResult(error=str(exc))

        actions = [Action(data=point.copy()) for point in points]
        actions[before_transfer] = Action(data=points[before_transfer].copy(), meta={'verify_pickup': True})
        actions[-1] = Action(data=points[-1].copy(), meta={'chunk_final': True, 'tabletop_action': 'pick_and_place'})
        arm.record(dict(kind='pose_plan', **context, waypoints=points.tolist()))
        return ToolResult(chunk=ActionChunk(actions=actions, control_hz=30.), target=current,
                          note=f'Planned pick and place in {len(actions)} local waypoints.')

    pixel = dict(type='object', additionalProperties=False, required=['u', 'v'], properties={
        key: dict(type='number', minimum=0, maximum=1) for key in ('u', 'v')})
    properties = dict(cube={**pixel, 'description': 'Center of the visible cube top in the full main image.'},
                      destination={**pixel, 'description': 'Center of the target mark on the table.'},
                      cube_height_m={'type': 'number'}, pickup_height_m={'type': 'number'},
                      release_height_m={'type': 'number'}, hover_height_m={'type': 'number'},
                      yaw_rad={'type': 'number', 'description': 'Jaw-closing angle in the active arm base.'},
                      note={'type': 'string'})
    name = 'pick_and_place'
    return Tool(name, {'type': 'function', 'function': {'name': name,
        'description': 'Plan the lift, approach, grasp, transfer, release and retreat in one tool call. '
                       'Image coordinates are fractions of the full overhead image. Heights are above the table.',
        'parameters': {'type': 'object', 'properties': properties, 'required': list(properties),
                       'additionalProperties': False}}}, execute, 'control')
