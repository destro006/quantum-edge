import sys; sys.path.insert(0,'tools')
import numpy as np
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from nova_brain_train import load, stats
from nova_brain_diary import ALL_FEATURES, TFS
SP=sys.argv[1]
D=load(Path(SP+'/diary2')); keep=D['bar_ts']>=1672704000; D={k:v[keep] for k,v in D.items()}
X,r,ts,ex=D['X'],D['net_r'],D['bar_ts'],D['exit_ts']; y=(r>0).astype(int)
F=lambda n: ALL_FEATURES.index(n)
tf=X[:,F('tf')]
mid=int(np.median(ts)); tr=ex<mid; te=ts>=mid; days=(ts.max()-mid)/86400
print('test days %.0f rows %d base %s'%(days,te.sum(),stats(r[te],days)))
# 1) rule: crowd contrarian, thresholds from first half
for name in ('glob_ls_al','top_acc_al','top_pos_al'):
    q=np.nanpercentile(X[tr,F(name)],[10,20,30])
    for qi,qq in zip((10,20,30),q):
        s=te&(X[:,F(name)]<=qq); print(f'RULE {name}<=p{qi}: all {stats(r[s],days)}')
both=te&(X[:,F('glob_ls_al')]<=np.nanpercentile(X[tr,F('glob_ls_al')],20))&(X[:,F('top_acc_al')]<=np.nanpercentile(X[tr,F('top_acc_al')],20))
print('RULE both p20:',stats(r[both],days))
for i,t in enumerate(TFS): print('   ',t,stats(r[both&(tf==i)],days))
# 2) constrained model, few robust features
feats=['tf','dir','glob_ls_al','top_acc_al','top_pos_al','taker_ls_1h_al','funding_al','funding_z','oi_chg_24h','oi_z7d','cvd20_al','cvd_px_div','tbr5_al','adx','er20','rng_pos','ext50','rsi_al','atr_ratio','cost_r','slope50']
cols=[F(f) for f in feats]
m=HistGradientBoostingClassifier(max_iter=120,learning_rate=0.05,max_depth=3,min_samples_leaf=3000,l2_regularization=5.0,categorical_features=[0],random_state=7).fit(X[tr][:,cols],y[tr])
p=m.predict_proba(X[te][:,cols])[:,1]
print('AUC test %.3f'%roc_auc_score(y[te],p))
rt=r[te]; tft=tf[te]
for th in (0.5,0.52,0.54,0.56,0.58,0.6,0.62,0.65):
    s=p>=th; print(f'MODEL p>={th}: {stats(rt[s],days)}')
for i,t in enumerate(TFS):
    s=(p>=0.56)&(tft==i); print('   p>=.56',t,stats(rt[s],days))
