"""P13: resumable pure OHLCV search. No brokerage or LLM calls."""
import json, os, time, functools
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import optuna as op
from discovery import design, history, check, xgb, LGBMClassifier, CatBoostClassifier
from research import stats
op.logging.set_verbosity(op.logging.WARNING)
root=Path('ledger'); archive=root/'trials.jsonl'; report=root/'progress.json'
kinds=['LightGBM','XGBoost','CatBoost']
entries=['次日開盤','前收','前收減1%','前收減2%','五日均線','十日均線']
D=op.distributions
space=dict(trees=D.IntDistribution(50,1000,step=50),depth=D.IntDistribution(2,12),lr=D.FloatDistribution(.005,.3,log=True),fraction=D.FloatDistribution(.3,1.,step=.1),years=D.IntDistribution(1,5),entry=D.IntDistribution(0,5),top=D.IntDistribution(1,10),threshold=D.FloatDistribution(.25,.60,step=.025),subset=D.IntDistribution(0,9999))

def eligible(z):
    return z['n']>=200 and z['win']>=.50 and z['avg']>=.01 and z['pf']>=1.5 and z['dd']<=.15

def outcome(t,code,bars,ids,limit):
    o,h,l,c=bars.T; ix=np.flatnonzero(ids+1<len(t)); j=ids[ix]+1
    ix=ix[(t[j]==t[j-1]+1)&(code[j]==code[j-1])]; j=ids[ix]+1
    buy=np.full(len(ids),np.nan); end=np.full(len(ids),-1); net=buy.copy()
    if limit is not None:
        ix=ix[l[j]<=limit[ix]]; j=ids[ix]+1
        buy[ix]=np.minimum(o[j],limit[ix])
    else: buy[ix]=o[j]
    k=0
    while len(ix):
        k+=1; j=ids[ix]+k; b=buy[ix]; up=b*1.10; dn=b*.95
        gap=(o[j]>=up-1e-9)|(o[j]<=dn+1e-9); loss=l[j]<=dn+1e-9
        can_take=(k>1)|(o[j]<=b)
        hit=gap|loss|((h[j]>=up-1e-9)&can_take)
        price=np.where(gap,o[j],np.where(loss,dn,up))
        end[ix[hit]]=t[j[hit]]; net[ix[hit]]=price[hit]/b[hit]-1-.005
        ix=ix[~hit]; ix=ix[ids[ix]+k+1<len(t)]; j=ids[ix]+k+1
        ix=ix[(code[j]==code[j-1])&(t[j]==t[j-1]+1)]
    return end,net,np.isfinite(buy)

def test():
    check(); a=np.array([[100,100,100,100],[101,120,97,101],[104,110,100,105]],float)
    e,r,f=outcome(np.arange(3),np.ones(3),a,np.array([0,1]),np.array([98,96]))
    assert e[0]==2 and np.isclose(r[0],.095) and not f[1]
    assert not eligible(dict(n=199))

def run():
    test(); start=time.monotonic(); state=json.loads(report.read_text()) if report.exists() else {}
    rows=[json.loads(x) for x in archive.read_text().splitlines()] if archive.exists() else []
    assert len(rows)==state.get('count',0)
    print('Resume',len(rows),'trials',flush=True)
    df,days=history(); n=len(days); today=days[-1]
    if state.get('date',today)>today: raise ValueError('Stale data')
    X,names,t,code,_,_,_,_,_,close=design(df,days)
    ok=(df.t-df.groupby('code').t.shift(60)==60)&(df.groupby('code').volume.rolling(5).mean().droplevel(0)>=1e6)
    ids=np.flatnonzero(ok); tt=df.t.to_numpy(); cc=df.code.to_numpy(); bars=df[['open','high','low','close']].to_numpy()
    assert np.array_equal(t,tt[ids]) and np.array_equal(cc[ids],code)
    limits=[None,close,close*.99,close*.98]+[df.groupby('code').close.rolling(w).mean().droplevel(0).to_numpy()[ids] for w in (5,10)]
    @functools.lru_cache(maxsize=6)
    def labels(e): return outcome(tt,cc,bars,ids,limits[e])
    # Use one common holdout boundary for a calendar year, never tune on it.
    vintage=today[:4]; cut=int(np.searchsorted(days,vintage+'-01-01'))
    if n-cut<180: cut=int(np.searchsorted(days,str(int(vintage)-1)+'-01-01'))
    cohort=days[cut]; folds=[(cut-360,cut-180),(cut-180,cut)]
    assert cut>=580
    def evaluate(kind,p,windows):
        end,net,filled=labels(p['entry']); chosen=[]; closed=[]; sizes=[]
        cols=np.sort(np.random.default_rng(p['subset']).choice(X.shape[1],round(X.shape[1]*p['fraction']),replace=False))
        for a,b in windows:
            train=np.flatnonzero((t>=a-242*p['years'])&(end>=0)&(end<a))
            sizes.append(len(train)); target=np.flatnonzero((t>=a)&(t<b-1))
            opts=dict(n_estimators=p['trees'],learning_rate=p['lr'],max_depth=p['depth'],random_state=42,n_jobs=2)
            if kind=='CatBoost': m=CatBoostClassifier(iterations=p['trees'],depth=p['depth'],learning_rate=p['lr'],random_seed=42,verbose=False,allow_writing_files=False,thread_count=2)
            elif kind=='LightGBM': m=LGBMClassifier(**opts,num_leaves=min(63,2**p['depth']),verbosity=-1)
            else: m=xgb.XGBClassifier(**opts,tree_method='hist',max_leaves=64)
            m.fit(X[np.ix_(train,cols)],(net[train]>0).astype(int))
            s=m.predict_proba(X[np.ix_(target,cols)])[:,1]; order=np.lexsort((code[target],-s,t[target])); d=t[target[order]]
            sel=target[order[(np.arange(len(d))-np.searchsorted(d,d)<p['top'])&(s[order]>=p['threshold'])]]
            chosen.extend(sel); closed.extend(sel[(end[sel]>=0)&(end[sel]<b)])
        ix=np.asarray(closed,dtype=int); z=stats(t[ix],net[ix]); fills=int(filled[chosen].sum()) if chosen else 0
        z.update(signals=len(chosen),pending=fills-len(ix),unfilled=len(chosen)-fills,training=sizes)
        return z
    def study(kind):
        past=[x for x in rows if x['kind']==kind and x['cohort']==cohort]
        st=op.create_study(direction='maximize',sampler=op.samplers.TPESampler(seed=100+len(rows),n_startup_trials=5))
        for x in past[-500:]: st.add_trial(op.trial.create_trial(params=x['params'],distributions=space,value=x['value']))
        if len(past)<2: st.enqueue_trial(dict(trees=100,depth=5,lr=.06,fraction=.8,years=2,entry=len(past),top=5,threshold=.25,subset=42))
        return st
    def leaders():
        pool=[x for x in rows if x['cohort']==cohort and x['z']['n']>=200]
        return [max(group,key=lambda r:r['value']) for k in kinds if (group:=[x for x in pool if x['kind']==k])]
    lock=state.get('lock'); curve=state.get('curve',[]); initial=len(rows)
    for _ in range(int(os.getenv('BATCH','9'))):
        if time.monotonic()-start>3000: break
        kind=kinds[len(rows)%3]; st=study(kind); trial=st.ask(fixed_distributions=space); p=trial.params
        print('Training',len(rows)+1,kind,p,flush=True); z=evaluate(kind,p,folds)
        value=z['avg']+.05*(z['win']-.5)-.02*z['dd'] if z['n']>=200 else -1+z['n']/1000
        st.tell(trial,value)
        row=dict(id=len(rows)+1,kind=kind,params=p,z=z,value=value,cohort=cohort,date=today)
        rows.append(row); print('Validation',row['id'],kind,z,flush=True)
        if not lock and eligible(z):
            hold=evaluate(kind,p,[(cut,n)])
            lock=dict(candidate=row,holdout=hold,passed=eligible(hold),asof=today)
        with archive.open('a') as f: f.write(json.dumps(row,default=float,allow_nan=False)+'\n')
        best=sorted(leaders(),key=lambda x:-x['value']); now=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
        pool=[x for x in rows if x['cohort']==cohort and x['z']['n']>=200]
        peak=max((x['z']['win'] for x in pool),default=None)
        curve.append([len(rows),peak]); result=dict(date=today,time=now,count=len(rows),batch=len(rows)-initial,leaders=best,lock=lock,curve=curve[-100:],peak=peak,avg=max((x['z']['avg'] for x in pool),default=None),rejected=sum(not eligible(x['z']) for x in rows),start=days[cut-360],cut=cohort,entries=entries)
        report.write_text(json.dumps(result,ensure_ascii=False,default=float,allow_nan=False))
        if len(rows)==initial+1:
            assert len(study(kind).trials)>=1 and json.loads(report.read_text())['count']==len(archive.read_text().splitlines())
            print('Checkpoint reload OK',len(rows),flush=True)
    assert len(rows)>initial

if __name__=='__main__': run()
