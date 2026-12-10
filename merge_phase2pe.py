"""
Merge the two Phase 2PE shard row files and run the notebook's own analysis cell
on the merge (no re-implementation, so the analysis is exactly the pre-stated one).

Usage:  python merge_phase2pe.py shardA/phase2pe_rows.csv shardB/phase2pe_rows.csv [outdir]
"""
import json, sys, os, shutil
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

a, b = sys.argv[1], sys.argv[2]
outdir = sys.argv[3] if len(sys.argv) > 3 else "phase2pe_merged"
os.makedirs(outdir, exist_ok=True)
rows = pd.concat([pd.read_csv(a), pd.read_csv(b)], ignore_index=True)
assert not rows.duplicated(["fold", "rep", "condition"]).any(), "duplicate runs"
rows.to_csv(f"{outdir}/phase2pe_rows.csv", index=False)

here = os.path.dirname(os.path.abspath(__file__))
nb = json.load(open(os.path.join(here, "FYP_Phase2PE_shardA.ipynb"), encoding="utf-8"))
cell = next("".join(c["source"]) for c in nb["cells"]
            if c["cell_type"] == "code" and "def holm" in "".join(c["source"]))
J, FOLDS_ALL = 30, [0, 1, 2, 3, 4]
CONDS = ["test-dedup", "test-random", "ref-dedup", "ref-random"]
done = {(int(r["fold"]), int(r["rep"]), r["condition"]): r for r in rows.to_dict("records")}
FULL = [(k, j, c) for k in FOLDS_ALL for j in range(J) for c in CONDS]
RESULTS = {"complete": all(p in done for p in FULL),
           "runs_present": sum(p in done for p in FULL)}
print("runs present:", RESULTS["runs_present"], "of", len(FULL))
ns = dict(np=np, pd=pd, plt=plt, shutil=shutil, json=json, J=J, MARGIN=0.03,
          P_RESNET=0.0047, SMOKE=False, RESULTS=RESULTS, done=done, CONDS=CONDS,
          ROWS_CSV=f"{outdir}/phase2pe_rows.csv", RESULTS_DIR=outdir,
          save_json=lambda: json.dump(RESULTS, open(f"{outdir}/results.json", "w"),
                                      indent=2, default=float))
exec(cell, ns)
