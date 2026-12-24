import sys; sys.path.insert(0,'tools')
import numpy as np
from pathlib import Path
from nova_brain_train import load, stats
from nova_brain_diary import ALL_FEATURES, TFS, SYMS
SP=sys.argv[1]
D=load(Path(SP+'/diary2')); keep=D['bar_ts']>=1672704000; D={k:v[keep] for k,v in D.items()}
X,r,ts,ex=D['X'],D['net_r'],D['bar_ts'],D['exit_ts']
F=lambda n: ALL_FEATURES.index(n)
tf=X[:,F('tf')]; sy=X[:,F('sym')]; dr=X[:,F('dir')]
mid=int(np.median(ts))
def rule(trmask, q=20):
    a=np.nanpercentile(X[trmask,F('glob_ls_al')],q); b=np.nanpercentile(X[trmask,F('top_acc_al')],q)
    return (X[:,F('glob_ls_al')]<=a)&(X[:,F('top_acc_al')]<=b), (a,b)
def merged(mask):
    idx=np.flatnonzero(mask); key=(sy[idx].astype(np.int64)*10+tf[idx].astype(np.int64))*10**11+ts[idx]*2+(dr[idx]>0)
    _,f=np.unique(key,return_index=True); return idx[f]
for name,trm,tem in (('fit 1st half -> test 2nd',ex<mid,ts>=mid),('fit 2nd half -> test 1st',ts>=mid+86400*3,ex<mid)):
    R,th=rule(trm); d=(ts[tem].max()-ts[tem].min())/86400
    sel=merged(R&tem)
    print(f'== {name}  thresholds={np.round(th,3)}  days={d:.0f}')
    print('  merged (1 per bar) :',stats(r[sel],d))
    for i,t in enumerate(TFS): print('    ',t,stats(r[sel[tf[sel]==i]],d))
    print('  per symbol:')
    for i,s in enumerate(SYMS): print('    ',s,stats(r[sel[sy[sel]==i]],d))
    q=(ts[sel]-ts[sel].min())//(91*86400)
    print('  per quarter:',[ (int(k), stats(r[sel[q==k]],91)['wr'], stats(r[sel[q==k]],91)['exp_r'], stats(r[sel[q==k]],91)['n']) for k in np.unique(q)])
# pure positioning (any pattern, direction against crowd) vs pattern-specific: per-family under rule, test 2nd half
R,_=rule(ex<mid); s2=R&(ts>=mid)
fam=X[:,0]
from nova_brain_diary import FAMILIES
res=sorted([(stats(r[s2&(fam==i)],254), f) for i,f in enumerate(FAMILIES) if (s2&(fam==i)).sum()>300], key=lambda z:-z[0]['exp_r'])
print('per family under rule (2nd half):')
for st,f in res: print(f'   {f:26} n={st["n"]:6} wr={st["wr"]} exp={st["exp_r"]:+.3f} pf={st["pf"]}')
