import json, numpy as np
from scipy import stats
def holm(p):
    p=np.array(p,float); idx=np.where(~np.isnan(p))[0]; m=len(idx)
    o=idx[np.argsort(p[idx])]; out=np.full_like(p,np.nan); run=0
    for i,j in enumerate(o):
        run=max(run,min(1,(m-i)*p[j])); out[j]=run
    return out
for f in ["phase2x.json","phase2x_stratgroup.json","phase2x_vit_frozen.json"]:
    d=json.load(open("../../results_archive/"+f)); rows=d["per_fold"]
    archs=sorted({r["architecture"] for r in rows}); res=[]
    for a in archs:
        for m in ["accuracy","balanced_accuracy","macro_f1"]:
            x=np.array([r[m] for r in rows if r["architecture"]==a and r["protocol"]=="image-level"])
            y=np.array([r[m] for r in rows if r["architecture"]==a and r["protocol"]=="grouped"])
            ar=[r for r in rows if r["architecture"]==a]
            rho=np.mean([r["n_test"] for r in ar])/np.mean([r["n_train"] for r in ar])
            vx,vy=x.var(ddof=1)/len(x),y.var(ddof=1)/len(y)
            se=np.sqrt((1+len(x)*rho)*(vx+vy)); dd=x.mean()-y.mean()
            if vx+vy==0: res.append((a,m,dd,np.nan,np.nan)); continue
            dfw=(vx+vy)**2/(vx**2/(len(x)-1)+vy**2/(len(y)-1))
            res.append((a,m,dd,2*stats.t.sf(abs(dd/se),dfw),2*stats.t.sf(abs(dd/se),4)))
    hw=holm([r[3] for r in res]); h4=holm([r[4] for r in res])
    print("==",f)
    for r,a,b in zip(res,hw,h4):
        print(f"{r[0][:22]:22s} {r[1][:6]} d={r[2]:+.3f} pW={r[3]:.4f} pW_holm={a:.3f} p4={r[4]:.4f} p4_holm={b:.3f}")
