# Class-matched control restricted to random-cm draws from the dedup runs' session.
# Same nb_interval and rho (dedup n_test/n_train, unrounded) as build_phase2nc_notebook.py.
import pandas as pd, numpy as np
from scipy import stats
r = pd.read_csv("../../colab_e2/dl/phase2nc_rows.csv")
S = "39dc0cbe8ce3-1796502165"
ps = []
for thr in [0.98, 0.94]:
    s = r[r.threshold == thr]; dd = s[s.arm == "dedup"]
    rho = float((dd.n_test / dd.n_train).mean())
    e = np.array([s[(s.arm == "random-cm") & (s.fold == f) & (s.session == S)].balanced_accuracy.mean()
                  - dd[dd.fold == f].balanced_accuracy.mean() for f in range(5)])
    se = np.sqrt((1/5 + rho) * e.var(ddof=1)); c = stats.t.ppf(.975, 4)
    p = 2 * stats.t.sf(abs(e.mean() / se), 4); ps.append(p)
    print(f"thr {thr}: rho {rho:.6f} effect {e.mean():.6f} CI ({e.mean()-c*se:.6f}, {e.mean()+c*se:.6f}) p {p:.6f}")
o = np.argsort(ps); adj = [0, 0]; run = 0
for i, j in enumerate(o): run = max(run, (2 - i) * ps[j]); adj[j] = min(1, run)
print("Holm-adjusted:", [round(a, 4) for a in adj])
