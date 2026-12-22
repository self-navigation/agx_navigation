# ROS-free execution and plan reuse

Both policies start with the production full-field and BVP planner. R1 stops
on every map update. R2 checks whether the robot can keep driving or reuse
part of its current plan. The command defaults to R1.

## Run the full-stop reference

From the repository root, using the environment already used for field tests:

```bash
.venv/bin/python tools/replan_bench.py \
  --config config/replanning/execution_smoke.yaml \
  --out run_data/execution-smoke
```

Use a new output directory. The supplied small scenario reveals an object away
from the route after one second. R1 deliberately stops after any map reveal.
It validates and executes a wheel-space brake, builds a complete replacement
from the stopped state, validates the replacement, and resumes. This checks the
event sequence; it is not a route-quality or floor-6 evaluation campaign.

The runner records expanded settings, map hashes, source and native binary
identity, input maps, events, execution states, and every activated full plan.
Known planning failures are retained as outcomes. An unexpected exception
creates failure.json. Exit code 0 means the final execution checks passed;
1 means a recorded unsuccessful outcome; 2 means input or runtime error.

Initial plan construction is setup time. Later field, BVP, and candidate
validation costs advance the execution clock while the robot is stopped.
Brake duration is separate. The simulator's replay and true-map scoring cost
is excluded. An injected delay is explicitly labelled injected_stop_replay.
Measured stop replay does not establish moving-worker scheduling performance.

## Run automatic repair

Run the same observation schedule with each policy from the repository root.

```bash
for arm in R1 R2; do
  .venv/bin/python tools/replan_bench.py --arm "$arm" \
    --config config/replanning/repair/center.yaml \
    --out "run_data/center-$arm"
done
```

Use [the revision collector](revision_comparison.md) for repeated measurements.
The five fixtures use an 8 m by 4.2 m grid with 5 cm cells. Both policies
start at (0.5, 1.5) m and aim for (7.5, 1.5) m. The planner sees the updated
map at the declared observation. The true map is only for evaluation and
discovery. The YAML files contain no departure or landing points.

| Case | Block centre x, m | Top edge y, m | Reveal, s | Purpose |
| --- | ---: | ---: | ---: | --- |
| near | 3.4 | 1.65 | 2.5 | Obstruction near the moving robot |
| center | 4.0 | 1.65 | 2.5 | Obstruction in the middle |
| far | 4.6 | 1.65 | 2.5 | Less original route available after the obstruction |
| off_path | 4.0 | 0.50 | 2.5 | Check if the robot can keep the plan |
| short_lead | 3.4 | 1.65 | 4.0 | Same obstacle as near with less time to react |

### How the planner chooses A and B

1. At a map update, identify the current command boundary on the active
   plan. Check all remaining swept footprints. Keep the plan if it is clear.
   Otherwise, reserve a future braking point on the valid prefix. Stop the
   experiment if the model cannot certify a stop.
2. Choose A from future segment starts at least `min_lead_s` ahead and no
   later than the brake deadline. Scan backwards from the goal to find the
   last blocked interval. B must start a complete clear suffix with at least
   one command left. Never cut a stored spline inside a segment.
3. Try margins of two, one and three robot lengths along the original path.
   Clamp to available boundaries and skip duplicate or expired pairs. The
   margins and the lateral offsets for the initial solver guess are heuristics.
   They can miss a feasible detour.
4. Solve the middle with the effort objective and a footprint penalty on
   the updated map. Only this solve uses the repair settings `w_fp` and
   `fp_margin`. Pin position, heading and both wheel speeds at A and B.
   The new arrival time at B can differ from its old time. Keep the old
   commands and splines from B to the goal.
5. Check the complete replacement, including the retained suffix. Check
   wheel speed, acceleration and command limits. The body speed and yaw
   targets are soft costs in the production planner. Each trial records
   the peak detour speed when available. The coordinator checks continuity,
   provenance, timing, clearance and stopping support before staging.
6. Continue on the old plan to A. Switch only after a fresh state, time and
   map check. Another reveal cancels the pending action and triggers a new
   assessment. If no detour qualifies, take an earlier checked stop when
   available or brake at the reserved time. Start a full plan from rest.
   A certified stop does not guarantee a feasible new route.

### Timing and evidence

R2 supports nominal replay on static snapshots with zero state uncertainty.
A reveal between raw boundaries uses a checked full stop. R2 rejects injected
latency and command replay. It measures search time through validation,
then replays the old motion against the resulting timeline. A late assessment
cannot reserve a stop in the past. If a solve overruns an existing reserve,
the simulator discards its result and applies the independent brake deadline.
It assumes superseded work can be abandoned immediately. This does not test
real worker scheduling, ROS communication or actuator response.

A `repair_search` event records the decision, timings, original plan indices,
candidate attempts and brake deadline. For an accepted pair, compare
`parent_landing_at` and `rejoin_at` to see the time shift. Check
`plan_activated` for the actual switch at A and `plan_rejoined` for arrival
at B. Use the saved plan records and `execution.npz` to recover the map
trajectory. The `repairs` count only includes activated replacements.
A final goal stop also contributes to `brake_s`. Count the map-change stops
separately using the reason in each `brake_reservation` event.

## Execution and discovery models

- `nominal` follows stored full BVP polynomials.
- `command` integrates exact arcs under ideal held wheel setpoints. It does not
  model actuator ramps or prove physical tracking. Published commands remain
  separate from raw BVP wheel states.
- The brake model ramps each current wheel speed independently to zero after
  a declared delay. Its acceleration is an explicit model assumption, not a
  measured stopping capability. Position integration has a conservative bound.
- Filled rectangles are checked against occupied cell areas, including motion
  between samples. Curved paths require conservative interval motion bounds.
- Observation ticks are independent of the collision step. Initial and plan-end
  observations are explicit additional observation points. Whole-object reveal
  uses range, FOV and conservative grid visibility, or a declared schedule.
- Only the reveal model and evaluator use the true map. The planner callback
  receives the revealed immutable snapshot. Updates observed during computation
  reject the stale candidate and cause a fresh request before activation.

Evaluation success requires final position, heading, wheel-speed and collision
checks. A solver success is insufficient. Near-goal stagnation remains a
separate solver status, even if the final execution passes all common checks.
An unsafe brake result means this configured brake has no certificate; it does
not prove that every possible maneuver is unsafe.

## Plan storage and coordinator

PlanRecord owns N commands and N+1 raw state boundaries. SegmentSolution stores
the full spline, including its uncommitted horizon. Save/load uses NPZ plus
versioned JSON, with no pickle. Legacy files expose their missing capabilities.
Warm seeds can reuse stored states or states plus costates. They cannot
extrapolate past a saved horizon without an explicit fresh-tail builder.

MovingRepairRunner uses ReplanningCoordinator through search_repair. The
coordinator makes these decisions without publishing commands.

- KEEP after checking the complete remaining path on the current map.
- REPAIR and SPLICE after checking the complete candidate, joints, identity,
  departure time and stopping support.
- STOP_REPLAN at a reserved discrete brake anchor, or FAILED if assumptions or
  deadlines no longer support that reserve.
- Atomic activation of the exact checked immutable pending record. A replaced
  pending record, stale map, changed measured state, or late result cannot
  activate. State deviation also invalidates the old nominal brake certificate.

Repair composition keeps the old suffix's source field keys. It never labels
old splines as newly solved. Retiming applies only to static-map experiments.
The composed plan's field key identifies its current validation request.

The runner supplies conservative motion bounds and the solver limit checks.
R2 attempts a two-ended repair. It uses a stopped full solve when no clear
suffix remains. The coordinator also supports caller-supplied SPLICE records.
Automatic moving replacement of the entire tail, state error propagation,
independent workers and live ROS activation remain outside R2.

## Corrected baseline

Geometry now uses floor for cell lookup and cell centres for interpolation.
The outer half-cell band is clamped; the physical map extent is half-open.
Invalid-cell preparation is shared across direct and packed paths. Float64 and
packed float32 remain different, explicit precision choices. Existing plans
made with corner-based sampling must be regenerated for corrected comparisons.

Typed fields carry map, goal, geometry, policy, recipe and numerical identity.
The legacy packed ROS array remains unidentified. Each rollout freezes one
field; queued worker updates apply to a later request. A failed solve cannot
commit a cached successful solution from an earlier invocation.

Shared profile loading is available to core code and tools. Live launch profile
wiring and canonical map-publisher adaptation are still pending. These Python
checks do not establish live ROS or Gazebo behavior.
