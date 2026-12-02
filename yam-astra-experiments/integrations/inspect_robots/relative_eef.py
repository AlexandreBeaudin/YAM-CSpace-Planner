"""Bounded relative end-effector tools for a visually guided tabletop trial."""

import numpy as np

from inspect_robots import Action, ActionChunk
from inspect_robots.tools import Tool, ToolLibrary, ToolResult
from planned_motion import checked_vector, trajectory


MOVE_LIMITS = {
    'near_object': (.05, .25),
    'clear_transit': (.20, 1.0),
}
MAX_APPROACH_ORIENTATION_DRIFT = 2 * np.sqrt(2) * np.sin(np.deg2rad(.5))  # 1 degree in matrix norm.
MAX_TILT_POSITION_DRIFT_M = .002
MAX_HOVER_HEIGHT_DRIFT_M = .002


def relative_tools(arm, max_steps):
    hover_only = arm.hover_only
    fixed_orientation = arm.fixed_orientation_approach
    grid_axes = arm.tabletop_grid_axes if hover_only else None
    delta_field = 'delta_grid_m' if grid_axes is not None else 'delta_m'

    def execute(args, observation, *, gripper=False):
        arm.check()
        try:
            if not isinstance(args.get('note'), str) or not args['note'].strip():
                raise ValueError('describe the visual evidence for this move')
            start = arm.last.copy()
            measured = checked_vector(arm.measured_feedback()['position'], (7,))
            target = start.copy()
            delta = None
            if gripper:
                opening = args.get('opening')
                if type(opening) not in (int, float) or not 0 <= opening <= 1:
                    raise ValueError('opening must be between 0 and 1')
                target[6] = opening
            else:
                phase = args.get('phase', 'near_object')
                if not isinstance(phase, str) or phase not in MOVE_LIMITS:
                    raise ValueError('phase must be near_object or clear_transit')
                max_translation, max_rotation = MOVE_LIMITS[phase]
                delta = checked_vector(args[delta_field], (3,))
                if grid_axes is not None:
                    delta = grid_axes @ delta
                rotation_delta = checked_vector(args['rotation_vector_rad'], (3,))
                distance = np.linalg.norm(delta)
                angle = np.linalg.norm(rotation_delta)
                if hover_only and (delta[2] < 0 or (angle and (fixed_orientation or phase != 'clear_transit'))):
                    raise ValueError('hover requires horizontal or upward translation and clear_transit for rotation')
                if distance > max_translation + 1e-9 or angle > max_rotation + 1e-9:
                    raise ValueError(f'{phase} allows up to {max_translation:g} m translation and '
                                     f'{max_rotation:g} rad rotation per call')
                if fixed_orientation:
                    if bool(distance) == bool(angle):
                        raise ValueError('request either a translation or an in-place rotation; observe between them')
                    if angle and phase != 'clear_transit':
                        raise ValueError('in-place rotation requires clear_transit with visible swept clearance')
                position, measured_rotation = arm.pose_planner.fk(measured)
                rotation = measured_rotation
                if hover_only:
                    # The timed path starts at the accepted joint setpoint.
                    # Measure planned rotation from that pose. Encoder tracking
                    # error is checked separately by the station.
                    _, rotation = arm.pose_planner.fk(start)
                if angle:
                    x, y, z = rotation_delta / angle
                    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                    rotation = (np.eye(3) + np.sin(angle)*cross + (1-np.cos(angle))*(cross@cross)) @ rotation
                target = arm.pose_planner.solve(start, position + delta, rotation, arm.space.low, arm.space.high)
            points = trajectory(start, target)
            if arm.t + len(points) > max_steps:
                raise ValueError('move exceeds the remaining step budget')
            if (fixed_orientation or hover_only) and not gripper:
                for waypoint in np.vstack((start, points)):
                    point, orientation = arm.pose_planner.fk(waypoint)
                    if fixed_orientation and angle and np.linalg.norm(point - position) > MAX_TILT_POSITION_DRIFT_M:
                        raise ValueError('in-place rotation would shift the grasp point by more than 2 mm')
                    if not angle and np.linalg.norm(orientation - rotation) > MAX_APPROACH_ORIENTATION_DRIFT:
                        raise ValueError('translation would change the grasp orientation by more than 1 degree')
                    if hover_only and point[2] < position[2] - MAX_HOVER_HEIGHT_DRIFT_M:
                        raise ValueError('hover path would dip more than 2 mm below the measured starting height')
            if rejection := arm.pre_check(points):
                raise ValueError(rejection)
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
            return ToolResult(error=str(exc))
        arm.record(dict(kind='relative_eef_plan', step=arm.t, action='set_gripper' if gripper else 'move_eef_by',
                        arguments=args, measured_start=measured.tolist(), waypoints=points.tolist(),
                        resolved_delta_base_m=delta.tolist() if delta is not None else None))
        actions = [Action(data=point.copy()) for point in points]
        actions[-1] = Action(data=points[-1].copy(), meta={'chunk_final': True, 'tabletop_action':
                                                       'set_gripper' if gripper else 'move_eef_by'})
        return ToolResult(chunk=ActionChunk(actions=actions, control_hz=30.), target=target.copy(),
                          note=f'Executing over {len(points)} steps. Check the new view and readback.')

    vector = {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3}
    axes_description = 'Both vectors use the left arm base axes in XYZ order. Positive Z raises the tool. '
    motion_description = ('Translate and rotate the grasp point relative to its measured pose. '
                          + axes_description + 'Use rotation_vector_rad = [0,0,0] to keep orientation. ')
    phase_description = 'clear_transit allows 0.20 m and 1.0 rad. near_object is the default and allows 0.05 m and 0.25 rad.'
    if fixed_orientation:
        motion_description = ('Move the grasp point relative to its measured pose. ' + axes_description
                              + 'Translate with rotation_vector_rad = [0,0,0]. After reviewing the new views '
                              'and readback, tilt with delta_m = [0,0,0] in clear_transit with visible swept clearance. ')
        phase_description = ('clear_transit allows 0.20 m translation or 1.0 rad rotation. '
                             'near_object is the default and allows 0.05 m translation.')
    if hover_only:
        translation_axes = ('delta_grid_m uses [right in the full overhead image, away from the front edge, up]. '
                            'The controller converts these table directions into left-base axes. '
                            if grid_axes is not None else 'delta_m uses left-base XYZ, with positive Z up. ')
        motion_description = (translation_axes
                              + 'Combine translation and rotation in clear_transit. Use a right-hand rotation '
                              'vector in left-base XYZ with magnitude in radians. Positive base-Y rotation '
                              'pitches forward-pointing jaws down. Add upward translation for wrist clearance. '
                              'The interpolated arm path can curve between the endpoints. ')
        phase_description = ('clear_transit allows 0.20 m translation and 1 rad of rotation together. '
                             'near_object allows 0.05 m translation with fixed orientation.')
        if fixed_orientation:
            motion_description = translation_axes + 'Keep rotation_vector_rad = [0,0,0]. '
            phase_description = 'clear_transit allows 0.20 m translation. near_object allows 0.05 m translation.'
    phase_guidance = ('Use near_object for fine alignment.' if hover_only else
                      'Use near_object for descent, final alignment, or work close to the table or block.')

    def tool(name, description, properties, *, gripper=False, optional=()):
        properties = {**properties, 'note': {'type': 'string'}}
        return Tool(name, {'type': 'function', 'function': {'name': name, 'description': description,
            'parameters': {'type': 'object', 'properties': properties,
                           'required': [key for key in properties if key not in optional],
                           'additionalProperties': False}}},
            lambda args, obs: execute(args, obs, gripper=gripper), 'control')

    tools = [
        tool('move_eef_by', motion_description
             + ('' if hover_only else 'The vector direction is the right-hand rotation axis and its length is the angle. ')
             + 'Use clear_transit only when the views show free space for the arm and gripper along the move. '
             + phase_guidance,
             {delta_field: vector, 'rotation_vector_rad': vector,
              'phase': {'type': 'string', 'enum': list(MOVE_LIMITS),
                        'description': phase_description}}, optional=('phase',)),
    ]
    if not hover_only:
        tools.append(tool('set_gripper', 'Set gripper opening independently. 1 is open and 0 is closed.',
                          {'opening': {'type': 'number', 'minimum': 0, 'maximum': 1}}, gripper=True))
    return ToolLibrary(tools)
