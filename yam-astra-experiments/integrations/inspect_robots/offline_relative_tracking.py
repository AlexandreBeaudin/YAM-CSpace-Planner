"""Compare saved relative moves with encoder FK and a fixed-orientation IK solve."""

import argparse
import json
from pathlib import Path

import numpy as np

from astra_run import PosePlanner
from planned_motion import PlanningError


def millimeters(vector):
    return (1000 * np.asarray(vector)).round(2).tolist()


def audit_trial(directory, planner):
    plans, acceptances, observations, tracking_stops = [], {}, {}, []
    with (directory / 'station-events.jsonl').open() as log:
        for line in log:
            event = json.loads(line)
            kind = event['kind']
            if kind == 'relative_eef_plan':
                plans.append(event)
            elif kind == 'command_acceptance':
                acceptances[event['step']] = event
            elif kind == 'observation':
                observations[event['step']] = event
            elif kind == 'guard_intervention' and event.get('cause') == 'tracking residual':
                tracking_stops.append({'step': event['step'], 'residual_rad': event['residual_rad']})
    if not plans:
        raise ValueError('no relative moves in station event log')

    moves = []
    for plan in plans:
        start_step = plan['step']
        waypoints = plan['waypoints']
        accepted_steps = [step for step in range(start_step + 1, start_step + len(waypoints) + 1)
                          if step in acceptances]
        measured_start = np.asarray(plan['measured_start'])
        endpoint = np.asarray(waypoints[-1])
        start_position, start_orientation = planner.fk(measured_start)
        planned_position, _ = planner.fk(endpoint)
        move = {
            'action': plan['action'],
            'start_step': start_step,
            'planned_waypoints': len(waypoints),
            'accepted_waypoints': len(accepted_steps),
            'planned_translation_mm': millimeters(planned_position - start_position),
            'planned_max_joint_excursion_rad': round(float(np.max(abs(endpoint[:6] - measured_start[:6]))), 5),
        }
        if accepted_steps:
            step = accepted_steps[-1]
            move['last_accepted_step'] = step
            observation = observations.get(step)
            if observation is not None:
                acceptance = acceptances[step]
                side = observation['active_arm']
                offset = {'left': 0, 'right': 7}[side]
                target = np.asarray(acceptance['applied'][offset:offset + 7])
                measured = np.asarray(observation['measured_joints'])
                measured_position, _ = planner.fk(measured)
                target_position, _ = planner.fk(target)
                move['last_readback'] = {
                    'seconds_after_acceptance': round(
                        (observation['recorded_monotonic_ns'] - acceptance['recorded_monotonic_ns']) / 1e9, 3),
                    'translation_mm': millimeters(measured_position - start_position),
                    'error_from_accepted_position_mm': millimeters(measured_position - target_position),
                    'max_joint_error_rad': round(float(np.max(abs(measured[:6] - target[:6]))), 5),
                }
        if plan['action'] == 'move_eef_by':
            translation = np.asarray(plan['arguments']['delta_m'])
            move['requested_translation_mm'] = millimeters(translation)
            try:
                fixed = planner.solve(measured_start, start_position + translation, start_orientation,
                                      np.full(7, -np.inf), np.full(7, np.inf))
            except PlanningError as exc:
                move['fixed_orientation_ik_error'] = str(exc)
            else:
                move['fixed_orientation_max_joint_excursion_rad'] = round(
                    float(np.max(abs(fixed[:6] - measured_start[:6]))), 5)
        moves.append(move)
    return {'trial': str(directory), 'moves': moves, 'tracking_stops': tracking_stops}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path, nargs='+', help='Recorded trial directories')
    parser.add_argument('--arm-type', choices=('yam', 'yam_pro'), default='yam_pro')
    args = parser.parse_args()
    planner = PosePlanner(arm_type=args.arm_type)
    result = {
        'arm_model': args.arm_type,
        'position_estimate': 'Nominal arm forward kinematics applied to recorded encoders.',
        'fixed_orientation_comparison': 'IK with model joint limits only. Hardware tracking and clearance require separate validation.',
        'trials': [audit_trial(directory, planner) for directory in args.trial],
    }
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
