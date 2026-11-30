"""Job 272 add-on, POST HOC (not in the registered read): total variation of the commanded wheel-speed offset,
sum ||diff(w_cmd - w_plan[k])||, the commanded counterpart of int ||u_bar|| dt in the paper's Remark (units). Per-plan
mean over seeds, median over plans, paired Wilcoxon. usage: tv272.py > tv272.txt"""
import os, glob, json, collections
import numpy as np
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.abspath(os.path.join(HERE, "../../.."))
D = os.path.join(R, "run_data/2026-11-30_job272_catalogue-k/runs")
tv = {}
for c in ["TR", "KT", "FT", "CT", "FQ", "CQ"]:
    e = collections.defaultdict(list)
    for f in glob.glob(f"{D}/{c}/rows.s*.jsonl"):
        for l in open(f):
            if not l.strip(): continue
            r = json.loads(l); tp = f"{D}/{c}/s{r['seed']}/{os.path.basename(r.get('track_path') or 'x')}"
            if r.get("drive_t0") is None or not os.path.isfile(tp): continue
            z = np.load(tp)
            if not len(z["wheel_t"]): continue
            pc = np.load(r["plan_path"].replace("/home/programmer/", R + "/"))["wheel_cmds"]
            k = np.clip(np.round((z["wheel_t"] - r["drive_t0"]) / 0.1).astype(int), 0, len(pc) - 1)
            u = z["wheel_cmd"][:, [0, 2]] - pc[k]
            e[os.path.basename(r["plan"])].append(float(np.hypot(*np.diff(u, axis=0).T).sum() + np.hypot(*u[0])))
    tv[c] = {p: np.mean(v) for p, v in e.items()}
    print(f"{c}: plans {len(tv[c])} median TV {np.median(list(tv[c].values())):.2f} rad/s")
for a, b in [("CT", "FT"), ("CQ", "FQ"), ("KT", "TR"), ("KT", "FT")]:
    ks = sorted(set(tv[a]) & set(tv[b])); d = np.array([tv[a][k] - tv[b][k] for k in ks])
    print(f"TV {b} -> {a}: paired median {np.median(d):+.2f} lower on {(d < 0).sum()}/{len(d)} p {wilcoxon(d).pvalue:.3g}")
