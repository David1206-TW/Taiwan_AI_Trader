"""Pure OHLCV. Every signal is a separate hypothetical trade, no capital simulation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from research import history, signals, stats, passed, LGBMClassifier

# Stop takes priority on ambiguous bars, but an opening gap is observed first.
def barriers(o,h,l,c,t,code):
    n=len(t); exitday=np.full(n,-1); pnl=np.full(n,np.nan)
    mark=np.full(n,np.nan); ix=np.arange(n-1)
    ix=ix[(code[:-1]==code[1:])&(t[1:]==t[:-1]+1)]
    buy=np.full(n,np.nan); buy[ix]=o[ix+1]
    for k in range(1,int(t.max())+1):
        if not len(ix): break
        j=ix+k; b=buy[ix]; up=b*1.10; dn=b*.95
        mark[ix]=c[j]/b-1-.005
        gap=(o[j]>=up-1e-9)|(o[j]<=dn+1e-9)
        stop=l[j]<=dn+1e-9; hit=gap|stop|(h[j]>=up-1e-9)
        px=np.where(gap,o[j],np.where(stop,dn,up))
        exitday[ix[hit]]=t[j[hit]]; pnl[ix[hit]]=px[hit]/b[hit]-1-.005
        ix=ix[~hit]; ix=ix[ix+k+1<n]; j=ix+k+1
        ix=ix[(code[ix]==code[j])&(t[j]==t[ix]+k+1)]
    return exitday,pnl,mark,buy

def check():
    def trial(op,hi,lo):
        return barriers(*map(np.array,([100,100,op],[100,101,hi],[100,99,lo],[100,100,op],[0,1,2],[1,1,1])))
    assert np.isclose(trial(100,110,95)[1][0],-.055)
    assert np.isclose(trial(112,115,90)[1][0],.115)
    assert np.isclose(trial(100,110,99)[1][0],.095)
    assert trial(100,105,96)[0][0]==-1
    assert np.isclose(trial(90,99,88)[1][0],-.105)

def design(df,days,compute_labels=True):
    old=np.zeros(len(df),bool)
    if compute_labels:
        _,masks,_=signals(df,days)
        old[np.concatenate(masks)]=True
    else:
        df['t']=pd.Index(days).get_indexer(df.date)
    t=df.t.to_numpy(); g=df.code
    c,o,h,l,v=[df[k].astype(float) for k in ('close','open','high','low','volume')]
    lag=lambda x,n=1:x.groupby(g,sort=False).shift(n)
    def roll(x,n,fn='mean'):
        return getattr(x.groupby(g,sort=False).rolling(n),fn)().droplevel(0)
    ok=(df.t-lag(df.t,60)==60)&(roll(v,5)>=1000000)
    idx=np.flatnonzero(ok); features={}
    def add(k,x): features[k]=x.to_numpy()[idx].astype('float32')
    r=c/lag(c)-1; amp=(h-l)/c
    add('跳空',o/lag(c)-1); add('實體',c/o-1); add('振幅',amp)
    add('上影',(h-np.maximum(o,c))/c); add('下影',(np.minimum(o,c)-l)/c)
    add('全市場上漲比例',(r>0).groupby(t).transform('mean'))
    add('全市場報酬中位數',r.groupby(t).transform('median'))
    for n in (2,3,5,8,10,15,20,30,40,60):
        a=roll(c,n); hi=roll(h,n,'max'); lo=roll(l,n,'min'); ret=c/lag(c,n)-1
        for key,x in [('漲幅',ret),('相對強度',ret.groupby(t).rank(pct=True)),('均線乖離',c/a-1),('均線斜率',a/lag(a)-1),('距高點',c/hi-1),('距低點',c/lo-1),('量比',v/roll(v,n)),('波動',roll(r,n,'std')),('平均振幅',roll(amp,n)),('上漲比例',roll((r>0).astype(float),n))]: add(str(n)+'日'+key,x)
    X=np.column_stack(list(features.values())); assert np.isfinite(X).all()
    print('Feature matrix',X.shape,flush=True)
    if not compute_labels:
        return X,list(features),t[idx],g.to_numpy()[idx],idx
    ex,pnl,mark,buy=barriers(o.values,h.values,l.values,c.values,t,g.to_numpy())
    return X,list(features),*[x[idx] for x in (t,g.to_numpy(),old,ex,pnl,mark,buy,c.values)]

def run():
    check(); df,days=history(); n=len(days); cut=int(n*.8); val=int(n*.65)
    X,features,t,code,old,ex,pnl,mark,buy,close=design(df,days); del df
    report=dict(start=days[0],date=days[-1],test=days[cut],sessions=n,features=len(features),rows=len(t),models={})
    def metric(ids,end):
        entered=ids[np.isfinite(buy[ids])]; done=entered[(ex[entered]>=0)&(ex[entered]<end)]
        z=stats(t[done],pnl[done]); z.update(signals=len(ids),missing=len(ids)-len(entered),pending=len(entered)-len(done),median=float(np.median(ex[done]-t[done])) if len(done) else None)
        if end==n:
            opened=entered[ex[entered]<0]
            z['floating']=float(mark[opened].mean()) if len(opened) else None
        return z
    def top(ix,s,k=5):
        order=np.lexsort((code[ix],-s,t[ix])); d=t[ix[order]]
        return ix[order[np.arange(len(d))-np.searchsorted(d,d)<k]]
    def fit(kind,bound):
        ids=np.flatnonzero((ex>=0)&(ex<bound)); assert np.all(t[ids]<bound)
        if kind=='CatBoost': m=CatBoostClassifier(iterations=90,depth=5,learning_rate=.065,verbose=False,thread_count=2,random_seed=42,allow_writing_files=False)
        elif kind=='XGBoost': m=xgb.XGBClassifier(n_estimators=90,max_depth=5,learning_rate=.065,n_jobs=2,random_state=42,tree_method='hist')
        else: m=LGBMClassifier(n_estimators=90,max_depth=5,num_leaves=24,learning_rate=.065,n_jobs=2,random_state=42,verbosity=-1)
        m.fit(X[ids],(pnl[ids]>0).astype(int)); return m
    vi=np.flatnonzero((t>=val)&(t<cut-1)); ti=np.flatnonzero((t>=cut)&(t<n-1)); today=np.flatnonzero(t==n-1)
    assert len(today)>0 and len(ti)>0
    kinds=['LightGBM','XGBoost','CatBoost']
    for kind in kinds:
        m=fit(kind,val); z=metric(top(vi,m.predict_proba(X[vi])[:,1]),cut)
        report['models'][kind]={'validation':z}; print('Validation',kind,z,flush=True)
    winner=max(kinds,key=lambda k:report['models'][k]['validation']['avg']); report['winner']=winner
    report['all']=metric(ti,n); report['rules']=metric(ti[old[ti]],n)
    for kind in kinds:
        m=fit(kind,cut); scores=m.predict_proba(X[ti])[:,1]; z=metric(top(ti,scores),n)
        print('Test',kind,z,flush=True); item=report['models'][kind]; item['test']=z
        item['byTop']={k:metric(top(ti,scores,k),n) for k in (1,3,10)}
        m=fit(kind,n); scores=m.predict_proba(X[today])[:,1]; ix=top(today,scores)
        if kind=='LightGBM': shap=m.predict(X[ix],pred_contrib=True)
        elif kind=='CatBoost': shap=m.get_feature_importance(Pool(X[ix]),type='ShapValues')
        else: shap=m.get_booster().predict(xgb.DMatrix(X[ix]),pred_contribs=True)
        item['picks']=[]
        for j,values in zip(ix,shap):
            why=[[features[k],float(values[k])] for k in np.argsort(-np.abs(values[:-1]))[:3]]
            item['picks'].append(dict(code=str(code[j]),close=float(close[j]),score=float(scores[np.searchsorted(today,j)]),why=why))
    report['qualified']=passed(report['models'][winner]['test'])
    Path('ledger/discovery.json').write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,default=float))
    print('Selected',winner,'qualified',report['qualified'],flush=True)

if __name__=='__main__': run()

