"""Local pose planning; no drivers, sockets, model calls or scene assumptions."""
import math

import numpy as np

from inspect_robots import Action, ActionChunk
from inspect_robots.tools import Tool, ToolLibrary, ToolResult


class PlanningError(ValueError):
    pass


def checked_vector(value, shape):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f'expected finite vector {shape}')
    return array.copy()


def trajectory(start, target):
    """Rest-to-rest quintic timing, <= existing .003/.02 steps at 30 Hz.

    Conservative acceleration bound .09 rad/s² (gripper .6/s²). Hardware
    speed/acceleration limiters remain authoritative and are never reconfigured.
    """
    distance = np.abs(target - start)
    speed = np.array([.09] * 6 + [.6])
    acceleration = np.array([.09] * 6 + [.6])
    seconds = max(float(np.max(1.875 * distance / speed)),
                  float(np.max(np.sqrt(5.774 * distance / acceleration))), 1 / 30)
    steps = math.ceil(seconds * 30)
    if steps > 5400:
        raise PlanningError('planned move exceeds episode step budget')
    u = np.arange(1, steps + 1) / steps
    fraction = 10*u**3 - 15*u**4 + 6*u**5
    points = start + fraction[:, None] * (target - start)
    points[-1] = target
    return points


class PosePlanner:
    """Nominal YAM/linear-4310 grasp_site IK in the arm's base axes.

    The scene registration and swept-path checker are separate trusted inputs;
    a successful IK solve alone never certifies real-world clearance.
    """
    def __init__(self, *, arm_type='yam_pro'):
        import mujoco
        from pathlib import Path
        from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml
        path = Path(combine_arm_and_gripper_xml(ArmType(arm_type), GripperType.LINEAR_4310))
        try:
            self.model = mujoco.MjModel.from_xml_path(str(path))
        finally:
            path.unlink()
        self.mj = mujoco
        self.data = mujoco.MjData(self.model)
        self.site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'grasp_site')
        self.joints = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f'joint{i+1}') for i in range(6)]
        if self.site < 0 or min(self.joints) < 0:
            raise PlanningError('station model lacks grasp_site or joint1..joint6')

    def fk(self, q):
        for joint, value in zip(self.joints, q[:6]):
            self.data.qpos[self.model.jnt_qposadr[joint]] = value
        for name in ('joint7', 'joint8'):
            joint = self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_JOINT, name)
            lo, hi = self.model.jnt_range[joint]
            self.data.qpos[self.model.jnt_qposadr[joint]] = lo + q[6]*(hi-lo)
        self.mj.mj_forward(self.model, self.data)
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, start, position, rotation, low, high):
        lo = np.maximum(low[:6], self.model.jnt_range[self.joints, 0])
        hi = np.minimum(high[:6], self.model.jnt_range[self.joints, 1])
        if np.any(lo >= hi):
            raise PlanningError('station/model joint limits do not intersect')
        q = start.copy()
        q[:6] = np.clip(q[:6], lo, hi)
        # Matrix residual avoids Euler singularities. Deterministic local solve.
        def residual(value):
            p, r = self.fk(value)
            return np.r_[p-position, .2*(r-rotation).ravel()]
        for _ in range(400):
            error = residual(q)
            p, r = self.fk(q)
            if np.linalg.norm(p-position) < .0005 and np.linalg.norm(r-rotation) < .002:
                return q
            jac = np.empty((12, 6))
            for j in range(6):
                probe = q.copy()
                probe[j] += 1e-5
                jac[:, j] = (residual(probe)-error)/1e-5
            dq = -np.linalg.solve(jac.T@jac + 1e-5*np.eye(6), jac.T@error)
            dq *= min(1., .1/max(np.max(np.abs(dq)), 1e-12))
            q[:6] = np.clip(q[:6]+dq, lo, hi)
        raise PlanningError('pose IK did not converge within station/model joint limits')


def pose_tool_available(arm):
    """Only trusted station setup can supply these prerequisites."""
    return (arm.pose_inputs_available is True and callable(getattr(arm.pose_planner, 'solve', None))
            and callable(arm.path_clearance_check))


def goal_tools(arm, max_steps=None):
    projection = arm.pose_projection
    if projection and getattr(arm, 'one_shot_pick_place', False) and pose_tool_available(arm):
        from tabletop_pick_place import pick_place_tool

        return ToolLibrary([pick_place_tool(arm, max_steps)])

    def execute(args, observation, *, gripper=False):
        arm.check()
        arm._approved_path = []
        try:
            if not isinstance(args.get('note'), str) or not args['note'].strip():
                raise PlanningError('note required')
            start = arm.last.copy()
            context = None
            segments = None
            if projection:
                measured = checked_vector(arm.measured_feedback()['position'], (7,))
                if np.max(np.abs(measured[:6] - start[:6])) > .008:
                    raise PlanningError('arm must settle within 0.008 rad before another goal')
                context = dict(action='set_gripper' if gripper else 'move_gripper_to_pose',
                               step=arm.t, frame=projection[0], active_arm=arm.active_side,
                               measured_joints=measured.tolist(), previous_action=arm.tabletop_last_action,
                               parked_joints=arm.initial[arm.parked_slice].tolist(), arguments=args)
            if gripper:
                value = args.get('opening')
                if isinstance(value, bool) or not isinstance(value, (float, int)) or not 0 <= value <= 1:
                    raise PlanningError('opening must be between 0 (closed) and 1 (open)')
                target = start.copy()
                target[6] = value
                if projection and 'contact_height_m' in args:
                    _, normal, project = projection
                    surface = project({'u': .5, 'v': .5}, 0., 'table center')
                    position, rotation = arm.pose_planner.fk(start)
                    height = args['contact_height_m']
                    current_height = float(normal @ (position - surface))
                    if (type(height) not in (int, float) or not 0 <= height < current_height
                            or rotation[:, 2] @ normal > -.99 or value == start[6]):
                        raise PlanningError('contact height must be below the current top-down pose and change the jaw opening')
                    contact = position + (height - current_height) * normal
                    lower = arm.pose_planner.solve(start, contact, rotation, arm.space.low, arm.space.high)
                    actuated = lower.copy()
                    actuated[6] = value
                    segments = [('lower', trajectory(start, lower)), ('actuate', trajectory(lower, actuated)),
                                ('return', trajectory(actuated, target))]
                    context['contact_position_m'] = contact.tolist()
                    context['segments'] = [dict(name=name, waypoints=len(path)) for name, path in segments]
            else:
                if not pose_tool_available(arm):
                    raise PlanningError('pose prerequisites unavailable')
                if projection:
                    from tabletop_targets import top_down_grasp_rotation

                    _, normal, project = projection
                    height, yaw = args['height_m'], args['yaw_rad']
                    if type(height) not in (int, float) or type(yaw) not in (int, float) or not np.isfinite(yaw):
                        raise PlanningError('height_m and yaw_rad must be finite numbers')
                    position = project({'u': args['u'], 'v': args['v']}, height, 'pose target')
                    _, measured_rotation = arm.pose_planner.fk(measured)
                    rotation = top_down_grasp_rotation([np.cos(yaw), np.sin(yaw), 0.], normal, measured_rotation)
                    context.update(position_m=position.tolist(), rotation_matrix=rotation.tolist())
                else:
                    if args.get('frame') != 'right_base':
                        raise PlanningError('pose frame must be right_base; never treat camera pixels as metres')
                    position = np.asarray(args.get('position_m'), dtype=float)
                    rotation = np.asarray(args.get('rotation_matrix'), dtype=float)
                    if (position.shape != (3,) or rotation.shape != (3, 3)
                            or not np.all(np.isfinite(position)) or not np.all(np.isfinite(rotation))
                            or not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-5)
                            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-5)):
                        raise PlanningError('supply finite position_m[3] and proper rotation_matrix[3][3]')
                target = arm.pose_planner.solve(start, position, rotation, arm.space.low, arm.space.high)
            # The optional transit experiment is installed by the simulator.
            # Station motion and contact macros use their existing planning path.
            transit = getattr(arm, 'plan_pose_transit', None)
            if not gripper and context is not None and callable(transit):
                context['target_joints'] = target.tolist()
                points = transit(start, target, context, observation, max_steps)
            else:
                points = trajectory(start, target) if segments is None else np.concatenate([path for _, path in segments])
            if max_steps is not None and arm.t + len(points) > max_steps:
                raise PlanningError('planned goal exceeds the remaining control-step budget')
            checker = None
            if context is not None:
                context['target_joints'] = target.tolist()

                def checker(path):
                    return arm.path_clearance_check(path, context, observation)

            if message := arm.pre_check(points, planned=True, planned_checker=checker):
                return ToolResult(error='pre-check rejected planned motion: '+message)
        except (ImportError, KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
            return ToolResult(error=str(exc))
        actions = [Action(data=p.copy()) for p in points]
        meta = {'chunk_final': True}
        if context is not None:
            arm.record(dict(kind='pose_plan', **context, waypoints=points.tolist()))
            meta['tabletop_action'] = context['action']
        actions[-1] = Action(data=points[-1].copy(), meta=meta)
        return ToolResult(chunk=ActionChunk(actions=actions, control_hz=30.),
                          target=target.copy(),
                          note=f'Planned goal in {len(actions)} local waypoints; observe again after completion.')

    def tool(name, description, properties, required, fn):
        properties = {**properties, 'note': {'type': 'string'}}
        return Tool(name, {'type': 'function', 'function': {'name': name,
            'description': description, 'parameters': {'type': 'object', 'properties': properties,
            'required': required+['note'], 'additionalProperties': False}}}, fn, 'control')
    tools = [
        tool('move_gripper_to_pose',
             'Plan one right gripper grasp_site pose goal. Local IK and timing generate all intermediate joint waypoints. '
             'Metres and rotation matrix in right_base axes. Gripper opening stays fixed. '
             'No 0.15 rad total cap; joint/step limits, tracking and whole-path clearance checks apply. '
             'Requires a grounded pose and installed trusted swept-path checker. One action, then fresh camera observations.',
             {'frame': {'type': 'string', 'enum': ['right_base']},
              'position_m': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3},
              'rotation_matrix': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3}, 'minItems': 3, 'maxItems': 3}},
             ['frame', 'position_m', 'rotation_matrix'], execute),
    ]
    if projection:
        tools[0] = tool('move_gripper_to_pose',
            'Choose an absolute destination for the grasp point. Specify where it would appear in the full '
            'main image at the requested height above the table, and choose a jaw angle. '
            'The planner solves IK and checks the path. Jaw opening stays fixed. Check arrival after each action.',
            {'u': {'type': 'number', 'minimum': 0, 'maximum': 1, 'description': 'Image fraction from the left.'},
             'v': {'type': 'number', 'minimum': 0, 'maximum': 1, 'description': 'Image fraction from the top.'},
             'height_m': {'type': 'number', 'minimum': 0, 'description': 'Grasp-point height above the table in metres.'},
             'yaw_rad': {'type': 'number', 'description': 'Jaw-closing line angle from base +X toward +Y. The jaws point down.'}},
            ['u', 'v', 'height_m', 'yaw_rad'], execute)
    gripper_properties = {'opening': {'type': 'number', 'minimum': 0, 'maximum': 1}}
    gripper_description = ('Open or close the jaws at the current grasp pose. 0=closed, 1=open. '
                           'Whole-path checks apply. Observe before the next action.')
    if projection:
        gripper_properties['contact_height_m'] = {
            'type': 'number', 'minimum': 0,
            'description': 'Optional contact height above the table, at the current XY and jaw angle.',
        }
        gripper_description += (' With contact_height_m, lower from the current hover, actuate the jaws at that '
                                'height, then return to the hover. Confirm alignment and intended contact first.')
    tools.append(tool('set_gripper', gripper_description, gripper_properties, ['opening'],
                      lambda args, obs: execute(args, obs, gripper=True)))
    return ToolLibrary([tool for tool in tools
                        if (tool.name == 'move_gripper_to_pose' and pose_tool_available(arm))
                        or (tool.name == 'set_gripper' and callable(arm.path_clearance_check))])
