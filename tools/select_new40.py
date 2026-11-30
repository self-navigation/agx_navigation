#!/usr/bin/env python3
"""Select 40 new floor-6 plans for the high-speed replication (review item 11).

Offline (laptop, .venv, no VM). Reads the plan-set-v3 pool, the lists already used,
and detects door passages with the paper's machinery (tools/effect_sizes.py `doors`,
verbatim what jobs 267/268 read). Writes:
  tools/jobs/v3f6_new40.txt        the 40 chosen plans (slow v3 twins, v3f6_test.txt format)
  tools/jobs/v3f6_new40_spares.txt 24 ranked spares (replace any plan that fails to solve at v_max 0.9)
  (tools/jobs/v090_new40.txt, the final v090 list after swaps, was written by hand for job 271)
  tools/jobs/new40_selection.json  full record: rule, door counts, endpoints, distances

Selection rule (exactly, see report.md):
  P1 pool      f6_* .npz solved in plan-set-v3/plans, band in {short,medium,long,corridor},
               id not in any used list (v3f6_test/dev, v090_test/dev, smoke_v3, smoke_250/251,
               amcl_worst10 - the union is the 83 evaluation plans), descriptors non-trivial,
               min_hull_clear >= 0.10 m (the v3 `tight` filter).
  P2 doors     len(doors(plan)) >= 1, doors() = effect_sizes.py's door-passage detector
               (DOOR_CLEAR 0.60), the measure the paper's tab:highspeed uses.
  P3 no dups   a candidate is dropped if any USED-83 plan or already-CHOSEN plan has
               start within 1.5 m AND goal within 1.5 m of its own (Euclidean, xy).
  P4 quotas    10 per band (the 83 evaluation plans are 20 per band; 40 = 10 x 4 mirrors that
               design). A band short of eligible plans contributes fewer and its deficit is
               reassigned to the other bands, largest eligible pool first (ties: band name
               ascending). Checked at runtime: all four pools were large enough, no reassignment.
  P5 spread    per band, greedy farthest-point sampling on d(a,b) = hypot(|start_a-start_b|,
               |goal_a-goal_b|) [m]. Seed = the band plan maximising its distance to the
               nearest USED-83 plan under the same d (anchors the new set away from the
               registered routes). Then repeatedly add the plan maximising its distance to
               the nearest already-chosen plan of the same band; ties -> lowest id.
  P6 spares    continue P5 for 6 more plans per band (each also passing P3 against all 40).

    .venv/bin/python tools/select_new40.py
"""
import json
import os
import sys

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(R, "tools"))
import effect_sizes as ES  # noqa: E402  (door machinery, loads the floor-6 map)

SETDIR = "run_data/2026-10-10_nojob_plan-set-v3"
V090DIR = "run_data/2026-10-12_nojob_plan-set-v3-fast/v090/plans"
LISTS = ["v3f6_test.txt", "v3f6_dev.txt", "v090_test.txt", "v090_dev.txt",
         "smoke_v3.txt", "smoke_250_plan.txt", "smoke_251_plan.txt", "amcl_worst10.txt"]
QUOTA, N_SPARE = 10, 6
DUP = 1.5  # m, P3 threshold (start AND goal)
BANDS = ["corridor", "long", "medium", "short"]  # v3f6_test.txt's order


def list_ids(name):
    out = []
    for l in open(os.path.join(R, "tools/jobs", name)):
        l = l.strip()
        if l and not l.startswith("#"):
            out.append(os.path.basename(l).replace(".npz", ""))
    return out


def main():
    used = sorted({i for f in LISTS for i in list_ids(f)})
    assert len(used) == 83, f"expected the 83 evaluation plans as the union, got {len(used)}"

    cand = json.load(open(os.path.join(R, SETDIR, "candidates.json")))["candidates"]
    endpoints = {c["id"]: (np.array(c["start"][:2]), np.array(c["goal"][:2]), c["band"])
                 for c in cand if c["id"].startswith("f6_")}

    desc = {}
    for l in open(os.path.join(R, SETDIR, "descriptors.jsonl")):
        r = json.loads(l)
        if r["id"].startswith("f6_"):
            desc[r["id"]] = r

    solved = {f.replace(".npz", "") for f in os.listdir(os.path.join(R, SETDIR, "plans"))
              if f.startswith("f6_")}

    # P1 pool
    pool = []
    for pid in sorted(solved):
        if pid in used or desc[pid]["trivial"] or desc[pid]["min_hull_clear"] < 0.10:
            continue
        pool.append(pid)
    print(f"pool after P1 (unused, non-trivial, not tight): {len(pool)}")

    # P2 doors, with the paper's machinery. len(doors(plan)) is the count the report gives.
    door_n, n_pass = {}, 0
    for k, pid in enumerate(pool):
        d = ES.doors(os.path.join(SETDIR, "plans", pid + ".npz"))
        door_n[pid] = len(d)
        n_pass += door_n[pid] >= 1
        if (k + 1) % 200 == 0:
            print(f"  doors {k + 1}/{len(pool)} ({n_pass} with >=1 so far)", flush=True)
    eligible = [p for p in pool if door_n[p] >= 1]
    print(f"eligible after P2 (>=1 door passage): {len(eligible)}")

    # P3 vs the used-83
    def dup_of(pid, others):
        s, g, _ = endpoints[pid]
        for o in others:
            os_, og, _ = endpoints[o]
            if np.hypot(*(s - os_)) <= DUP and np.hypot(*(g - og)) <= DUP:
                return o
        return None

    blocked = {p: dup_of(p, used) for p in eligible}
    elig = [p for p in eligible if blocked[p] is None]
    print(f"eligible after P3 (not a near-duplicate of a used plan): {len(elig)}")

    by_band = {b: sorted(p for p in elig if endpoints[p][2] == b) for b in BANDS}
    print("per band:", {b: len(v) for b, v in by_band.items()})

    # P4 quotas
    quotas = {b: min(QUOTA, len(by_band[b])) for b in BANDS}
    deficit = QUOTA * len(BANDS) - sum(quotas.values())
    for b in sorted(BANDS, key=lambda b: (-len(by_band[b]), b)):
        if deficit <= 0:
            break
        add = min(deficit, len(by_band[b]) - quotas[b])
        quotas[b] += add
        deficit -= add
    assert deficit <= 0, "not enough eligible plans for 40"
    print("quotas:", quotas)

    # P5/P6 farthest-point per band
    def d4(a, b):
        (sa, ga, _), (sb, gb, _) = endpoints[a], endpoints[b]
        return float(np.hypot(np.hypot(*(sa - sb)), np.hypot(*(ga - gb))))

    chosen, spare = {}, {}
    for b in BANDS:
        avail = list(by_band[b])
        # seed: the band plan farthest from the used-83 under d (ties -> lowest id)
        seed = max(avail, key=lambda p: (min(d4(p, u) for u in used), -int(p.split("_")[-1])))
        chosen[b] = [seed]
        avail.remove(seed)
        while len(chosen[b]) + len(spare.get(b, [])) < quotas[b] + N_SPARE and avail:
            taken = [x for v in chosen.values() for x in v] + [x for v in spare.values() for x in v]
            cands = [p for p in avail if dup_of(p, taken) is None]
            if not cands:
                break
            best = max(cands, key=lambda p: (min(d4(p, c) for c in chosen[b]), -int(p.split("_")[-1])))
            if len(chosen[b]) < quotas[b]:
                chosen[b].append(best)
            else:
                spare.setdefault(b, []).append(best)
            avail.remove(best)
        if len(chosen[b]) < quotas[b]:
            raise SystemExit(f"band {b}: only {len(chosen[b])} of quota {quotas[b]}")

    sel = [p for b in BANDS for p in sorted(chosen[b])]
    spares = [p for b in BANDS for p in sorted(spare[b])]
    assert len(sel) == 40 and len(spares) == 4 * N_SPARE

    # checks
    pre_existing = [p for p in sel if v090_exists(p)]
    if pre_existing:
        print(f"NOTE: {len(pre_existing)} chosen plans already have a v090 variant: {pre_existing}")
    mind = []
    for i, a in enumerate(sel):
        for b2 in sel[i + 1:]:
            sa, ga, _ = endpoints[a]
            sb, gb, _ = endpoints[b2]
            mind.append((float(np.hypot(*(sa - sb))), float(np.hypot(*(ga - gb))), a, b2))
    both_close = [m for m in mind if m[0] <= DUP and m[1] <= DUP]
    print(f"within-40 near-duplicates (both <= {DUP} m): {len(both_close)}")
    print(f"min start-dist {min(m[0] for m in mind):.2f} m, min goal-dist {min(m[1] for m in mind):.2f} m")
    vs_used = [(dup_of(p, used), p) for p in sel]
    assert all(x[0] is None for x in vs_used)

    rec = {
        "rule": "P1 unused non-trivial non-tight f6 plans; P2 >=1 door passage (effect_sizes.doors); "
                "P3 start AND goal both within 1.5 m of a used-83 or chosen plan rejected; "
                "P4 quota 10/band; P5 per-band farthest-point on d=hypot(d_start,d_goal), "
                "seeded farthest from the used-83, ties -> lowest id; P6 6 spares/band by the same rule",
        "lists_used": LISTS, "dup_m": DUP, "quota": QUOTA, "spares_per_band": N_SPARE,
        "pool_p1": len(pool), "door_passing_p2": len(eligible), "after_p3": len(elig),
        "per_band_eligible": {b: len(by_band[b]) for b in BANDS}, "quotas": quotas,
        "chosen": {b: chosen[b] for b in BANDS}, "spares": {b: spare[b] for b in BANDS},
        "doors": {p: door_n[p] for p in sel + spares},
        "desc_doors_crosscheck": {p: desc[p]["doors"] for p in sel + spares},
        "v090_exists": {p: v090_exists(p) for p in sel + spares},
        "endpoints": {p: {"start": endpoints[p][0].tolist(), "goal": endpoints[p][1].tolist(),
                          "band": endpoints[p][2]} for p in sel + spares},
        "door_points": {p: [d[0].tolist() for d in
                            ES.doors(os.path.join(SETDIR, "plans", p + ".npz"))] for p in sel},
    }
    with open(os.path.join(R, "tools/jobs/new40_selection.json"), "w") as f:
        json.dump(rec, f, indent=1)

    write_list("tools/jobs/v3f6_new40.txt", sel, SETDIR + "/plans")
    write_list("tools/jobs/v3f6_new40_spares.txt", spares, SETDIR + "/plans")
    # v090_new40.txt is not rewritten: 7 plans failed the 0.9 solve and were swapped for spares (job 271 README).
    print("wrote tools/jobs/v3f6_new40.txt, v3f6_new40_spares.txt, new40_selection.json")


def v090_exists(pid):
    return os.path.exists(os.path.join(R, V090DIR, pid + ".npz"))


def write_list(name, ids, reldir):
    with open(os.path.join(R, name), "w") as f:
        for p in ids:
            f.write(f"__HOME__/{reldir}/{p}.npz\n")


if __name__ == "__main__":
    main()
