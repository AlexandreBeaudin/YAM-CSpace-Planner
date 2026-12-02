# YAM C-space planner

## Run the YAM pose simulation on a laptop

From the repository root, set up Python 3.11 and the local YAM dependencies.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python Pillow './yam-astra-experiments/YAM/i2rt[yam]'
```

Run the scripted smoke test first. It uses the same policy interface, waypoint
planner, and generic pose tools as the `tabletop-pose` station task.

```bash
.venv/bin/python -B yam-astra-experiments/integrations/inspect_robots/sim_tabletop_pose.py \
  --output /tmp/yam-pose-smoke
```

For a live policy test, use the lab RHOS key if your lab permits laptop
access. Run these lines in the same terminal. At the prompt, paste the key and
press Return. The key stays hidden as you paste it, and the export lasts for
that terminal session.

```bash
printf 'RHOS API key: '
read -rs RHOS_API_KEY
printf '\n'
export RHOS_API_KEY
yam_run_dir="/tmp/yam-pose-astra-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -B yam-astra-experiments/integrations/inspect_robots/sim_tabletop_pose.py \
  --astra --model gpt-6.2-astra --seed 0 --output "$yam_run_dir"
```

Use a new output directory per episode and change `--seed` to vary the block
and X positions. Open `replay.html` to review the rendered YAM Pro arm and
60 mm cube. Astra sees the overhead and active wrist cameras. The side camera
is for replay viewers. `attempt-result.json`
counts requested motion calls, completed motions, and model requests. A
four-action success requires the simulated block to rest on X, the gripper
to withdraw, exactly four motion calls to execute, and the policy to call
`done`. The prompt leaves the order and destinations to the policy. The
simulator assumes ideal joint tracking and simplified grasp, release, and table
clearance. It measures policy decisions in a modeled clear scene.

### Compare direct motion and C-space detours

This provisional simulation experiment uses the same arm, cube, fixture, and
pick-and-place targets for both planners. Run it from the repository root.
The scripted targets control for policy variation and require no API key.

```bash
sim=yam-astra-experiments/integrations/inspect_robots/sim_tabletop_pose.py
demo_dir=$(mktemp -d /tmp/yam-cspace-demo.XXXXXX)
.venv/bin/python -B "$sim" --obstacle-demo direct --seed 0 --output "$demo_dir/direct"
.venv/bin/python -B "$sim" --obstacle-demo detour --seed 0 --output "$demo_dir/detour"
open "$demo_dir/direct/replay.html" "$demo_dir/detour/replay.html"
```

The direct-only run rejects the blocked transfer and exits with status 1.
The detour planner keeps direct motion for clear paths. For a blocked
fixed-jaw transit, it grows two trees in joint space, removes intermediate
segments when the shortcut passes a clearance check, and rechecks the
quintic-timed trajectory before dispatch. Pickup and release still use the
existing contact trajectories.

`attempt-result.json` records whether the direct path was clear, the
search time and check counts, route length, and the timed waypoint counts
before and after shortening. The replay identifies the planner and transfer
outcome. Compare `raw_timed_steps` with `planned_steps` to measure the effect of
shortcutting on the nominal transfer time. Both use the same 30 Hz timestep.

The prototype is available only through the simulator. Its obstacle check
uses a gripper proxy and a conservative box for the carried cube. A physical
trial needs registered fixture geometry and a validated checker for the full
arm, tool, carried object, and parked arm. The simulation assumes ideal
joint tracking.

### Test wrist corrections with an overhead calibration error

After exporting `RHOS_API_KEY` as above, run three conditions with the same seed
from the repository root.

```bash
sim=yam-astra-experiments/integrations/inspect_robots/sim_tabletop_pose.py
trial_root=$(mktemp -d /tmp/yam-wrist-test.XXXXXX)
seed=3
.venv/bin/python -B "$sim" --astra --layout varied --seed "$seed" \
  --output "$trial_root/calibrated"
.venv/bin/python -B "$sim" --astra --layout varied --seed "$seed" \
  --overhead-offset-mm 16 -8 --output "$trial_root/shifted-with-wrist"
.venv/bin/python -B "$sim" --astra --layout varied --seed "$seed" \
  --overhead-offset-mm 16 -8 --main-only --output "$trial_root/shifted-overhead-only"
open "$trial_root/shifted-with-wrist/replay.html"
```

The offset shifts where the planner sends the gripper along the left arm's
base X and Y axes. The rendered cameras, cube, and X stay in the same physical
positions within each set. Use a fresh output directory and another seed to
move both objects. The policy receives its usual task prompt and camera
observations. The injected offset and simulation measurements are logged for
review after the run.

Compare the first approach and the first jaw close in `attempt-result.json`.
The report lists horizontal alignment error for every completed pose move
before closing, whether the first close grasped the cube, and the final
placement outcome. A recovery requires a follow-up pose move, an initial
horizontal miss beyond 12 mm, and a successful first close. Compare the
same-seed shifted runs with and without the wrist camera to see whether
access to the wrist view helped. A failed pickup or placement still produces
a report and replay. In this experiment, extra correction moves can still
count as a successful placement.

The replay banner shows the layout seed, calibration offset, cameras supplied
to the policy, and pickup measurements. To export a video with the same
banner, set `yam_run_dir="$trial_root/shifted-with-wrist"` and use the MP4
command below.

Without `--astra`, the simulator runs a scripted baseline using fixed targets.
It stops if the cube fails to lift. Use `--astra` to test whether the policy
can spot misalignment in its camera views and correct it before closing.

### Export a simulation replay as MP4

On macOS with Homebrew and Google Chrome installed, install these export
dependencies once from the repository root.

```bash
brew install ffmpeg
uv pip install --python .venv/bin/python playwright
```

Use the `yam_run_dir` from the simulation command above, or set it to an
existing run folder. The exporter saves `replay_4x.mp4` in that folder. Use
`--speed 1` for real-time playback.

```bash
.venv/bin/python -B yam-astra-experiments/integrations/inspect_robots/export_replay_mp4.py \
  --run-dir "$yam_run_dir" --title 'YAM clear-scene pose simulation' \
  --harness-label 'Kinematic simulation' --speed 4 --fps 30 \
  --browser-path '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
```

## Original text-only policy probe

The first experiment measures whether Astra chooses four high-level actions
for a foam-block transfer. The expected calls are `move_ee` above the foam
block, `grasp`, `move_ee` above X, and `place`. Astra receives the same
three tools and the current scene on each turn. It can choose intermediate
destinations anywhere in the mock XYZ workspace.

The tabletop coordinates are synthetic. This test uses a position and block
state model with ideal arrival, grasp, and release. It measures policy decisions
with known target positions. A physical trial requires calibrated targets and
collision-checked arm trajectories, including the grasp and place motions.

From this folder, run the scripted smoke test with Python 3.8 or later.

```sh
python3 policy_probe.py
```

To query the lab gateway from this probe, first export `RHOS_API_KEY` using
the key prompt above, then run:

```sh
python3 policy_probe.py --astra
```

The JSON report includes the action arguments, mock outcome, request timings,
and whether the policy placed the block in exactly four actions. The scripted
smoke test reports zero model calls.
