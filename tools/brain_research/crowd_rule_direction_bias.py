import sys; sys.path.insert(0,'tools')
import numpy as np
from pathlib import Path
from nova_brain_train import load, stats
from nova_brain_diary import ALL_FEATURES, TFS, SYMS
SP=sys.argv[1]
D=load(Path(SP+'/diary2')); keep=D['bar_ts']>=1673000000; D={k:v[keep] for k,v in D.items()}
X,r,ts,ex=D['X'],D['net_r'],D['bar_ts'],D['exit_ts']
F=lambda n: ALL_FEATURES.index(n)
tf=X[:,F('tf')].astype(int); sy=X[:,F('sym')].astype(int); dr=X[:,F('dir')]
TFS_SEC=[300,600,900,1800,3600,14400]
mid=int(np.median(ts)); te=ts>=mid; trm=ex<mid; d2=(ts.max()-mid)/86400
def merged(mask):
    idx=np.flatnonzero(mask); key=(sy[idx].astype(np.int64)*10+tf[idx])*10**11+ts[idx]*2+(dr[idx]>0)
    _,f=np.unique(key,return_index=True); return idx[f]
# 1. direction bias
for nm,m in (('BUY all',dr>0),('SELL all',dr<0)):
    print('test half',nm,stats(r[merged(te&m)],d2))
a=np.nanpercentile(X[trm,F('glob_ls_al')],20); b=np.nanpercentile(X[trm,F('top_acc_al')],20)
R=(X[:,F('glob_ls_al')]<=a)&(X[:,F('top_acc_al')]<=b)
print('raw rule share SELL in test: %.2f'%((dr[R&te]<0).mean()))
for nm,m in (('BUY',dr>0),('SELL',dr<0)): print('  raw rule',nm,stats(r[merged(R&te&m)],d2))
# 2. de-meaned ratio: log ratio minus its own 7-day mean (per symbol), aligned by direction
z_g=np.full(len(r),np.nan); z_t=np.full(len(r),np.nan)
for si,s in enumerate(SYMS):
    m=np.load(f"{SP}/futures/{s.replace('/','')}_metrics.npz")['a']; mt=m[:,0]
    for col,out in ((5,z_g),(3,z_t)):
        lg=np.log(np.maximum(np.nan_to_num(m[:,col],nan=1.0),1e-6)); cs=np.concatenate([[0],np.cumsum(lg)]); cs2=np.concatenate([[0],np.cumsum(lg*lg)])
        rows=np.flatnonzero(sy==si); close=ts[rows]+np.array(TFS_SEC)[tf[rows]]
        k=np.searchsorted(mt,close,side='right'); k0=np.searchsorted(mt,close-7*86400,side='right'); n=np.maximum(k-k0,1)
        mu=(cs[k]-cs[k0])/n; sd=np.sqrt(np.maximum((cs2[k]-cs2[k0])/n-mu**2,1e-8))
        out[rows]=dr[rows]*(lg[np.clip(k-1,0,None)]-mu)/sd
for q in (10,20,30):
    ag=np.nanpercentile(z_g[trm],q); at=np.nanpercentile(z_t[trm],q)
    Z=(z_g<=ag)&(z_t<=at)
    sel=merged(Z&te)
    print(f'DEMEANED rule p{q}: share SELL {(dr[sel]<0).mean():.2f} all {stats(r[sel],d2)}')
    for nm,m in (('BUY',dr>0),('SELL',dr<0)): print('     ',nm,stats(r[merged(Z&te&m)],d2))
    if q==20:
        for i,t in enumerate(TFS): print('     ',t,stats(r[sel[tf[sel]==i]],d2))
        # reverse direction of fit
        ag2=np.nanpercentile(z_g[te],q); at2=np.nanpercentile(z_t[te],q); sel2=merged((z_g<=ag2)&(z_t<=at2)&trm&(ts<mid))
        print('   reverse (fit 2nd, test 1st):',stats(r[sel2],(mid-ts.min())/86400))
        for nm,m in (('BUY',dr>0),('SELL',dr<0)): print('     ',nm,stats(r[merged((z_g<=ag2)&(z_t<=at2)&(ts<mid)&m)],(mid-ts.min())/86400))
np.savez_compressed(SP+'/crowd_z.npz', z_g=z_g, z_t=z_t)
