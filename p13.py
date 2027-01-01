"""P13 v2: resumable OHLCV strategy search, offline, no orders or LLM."""
import json, os, time, functools
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd

VERSION=2
root=Path('ledger'); archive=root/'trials.jsonl'; report=root/'progress.json'
kinds=['LightGBM','XGBoost','CatBoost']
entries=['次日開盤','前收','前收減1%','前收減2%','五日均線','十日均線','二十日均線','六十日均線','突破訊號日高點']
setups=['不限','多頭量縮黑K回測','整理突破','底部轉強','動能轉強']
regimes=['不限','市場偏多','市場偏空','市場盤整']
rules=dict(n=200,win=.55,avg=.01,pf=1.5,dd=.15,max_missing=.05)
COST=.005

def eligible(z):
    return (z['n']>=rules['n'] and z['win']>=rules['win'] and z['avg']>=rules['avg']
            and z['pf']>=rules['pf'] and z['dd']<=rules['dd']
            and z.get('missing_rate',0)<=rules['max_missing'])

def outcome(t,code,bars,ids,limit,entry,horizon,tp,sl):
    """One next-session order. Intrabar ambiguity => stop first; no pre-entry TP.
    Missing data => no fabricated trade. Last session closes at horizon.
    Only information present on signal day used to set the entry threshold.
    """
    o,h,l,c=bars.T
    ix=np.flatnonzero(ids+1<len(t)); j=ids[ix]+1
    ix=ix[(t[j]==t[j-1]+1)&(code[j]==code[j-1])]; j=ids[ix]+1
    buy=np.full(len(ids),np.nan); end=np.full(len(ids),-1); net=buy.copy()
    entry_open=np.zeros(len(ids),bool)
    if entry==0:
        buy[ix]=o[j]; entry_open[ix]=True
    else:
        lev=limit[ix]
        keep=(h[j]>=lev) if entry==8 else (l[j]<=lev)
        ix=ix[keep]; j=ids[ix]+1; lev=limit[ix]
        if entry==8:
            buy[ix]=np.maximum(o[j],lev); entry_open[ix]=o[j]>=lev
        else:
            buy[ix]=np.minimum(o[j],lev); entry_open[ix]=o[j]<=lev
    for k in range(1,horizon+1):
        if not len(ix): break
        j=ids[ix]+k; b=buy[ix]; up=b*(1+tp); dn=b*(1-sl)
        gap=(k>1)&((o[j]>=up-1e-9)|(o[j]<=dn+1e-9))
        loss=l[j]<=dn+1e-9
        gain=(h[j]>=up-1e-9)&((k>1)|entry_open[ix])
        # On same-day breakout, low could precede entry: pessimistically stop.
        hit=gap|loss|gain|(k==horizon)
        px=np.select([gap,loss,gain],[o[j],dn,up],default=c[j])
        end[ix[hit]]=t[j[hit]]; net[ix[hit]]=px[hit]/b[hit]-1-COST
        ix=ix[~hit]; ix=ix[ids[ix]+k+1<len(t)]; j=ids[ix]+k+1
        ix=ix[(code[j]==code[j-1])&(t[j]==t[j-1]+1)]
    return end,net,np.isfinite(buy)

def test():
    a=np.array([[100,100,100,100],[100,111,94,102],[92,96,90,95]],float)
    t=np.arange(3); codes=np.ones(3); ids=np.array([0])
    f=lambda bars,limit=None,entry=0,h=2,tp=.1,sl=.05,tt=t,cc=codes: outcome(tt,cc,bars,ids,limit,entry,h,tp,sl)
    e,r,_=f(a); assert e[0]==1 and np.isclose(r[0],-.055)
    b=a.copy(); b[1]=[100,104,98,102]
    e,r,_=f(b); assert e[0]==2 and np.isclose(r[0],-.085)
    e,r,_=f(b,h=1); assert e[0]==1 and np.isclose(r[0],.015)
    e,r,filled=f(b,np.array([96.]),1); assert not filled[0] and e[0]==-1
    b[1]=[101,120,97,101]; b[2]=[104,110,100,105]
    e,r,_=f(b,np.array([98.]),1); assert e[0]==2 and np.isclose(r[0],.095)
    e,r,_=f(b,np.array([110.]),8,h=1); assert e[0]==1 and np.isclose(r[0],-.055)
    e,r,_=f(b,np.array([98.]),1,tt=np.array([0,1,3])); assert e[0]==-1
    assert not eligible(dict(n=200,win=.54,avg=.02,pf=2,dd=.1))
    assert eligible(dict(n=200,win=.55,avg=.01,pf=1.5,dd=.15))
    assert not eligible(dict(n=200,win=.55,avg=.01,pf=1.5,dd=.15,missing_rate=.06))

def objective(z):
    if z['n']<rules['n']: return -2+z['n']/1000
    # Explicit reward for meeting all targets, not just high win rate.
    deficit=sum(max(0,v) for v in ((.55-z['win'])/.55,(.01-z['avg'])/.01,
                (1.5-z['pf'])/1.5,(z['dd']-.15)/.15,(z['missing_rate']-.05)/.05))
    return (2 if eligible(z) else 0)-min(deficit,20)+z['avg']+.15*z['win']-.1*z['dd']

def atomic_json(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,default=float,allow_nan=False))
    temp.replace(path)

def run():
    import optuna as op
    from discovery import design, history, xgb, LGBMClassifier, CatBoostClassifier
    from research import stats
    op.logging.set_verbosity(op.logging.WARNING)
    test(); start=time.monotonic(); root.mkdir(exist_ok=True)
    state=json.loads(report.read_text()) if report.exists() else {}
    rows=[json.loads(x) for x in archive.read_text().splitlines()] if archive.exists() else []
    assert len(rows)==state.get('count',0)
    initial=len(rows)
    print('Resume',initial,'total trials; P13 v2',flush=True)
    df,days=history(); n=len(days); today=days[-1]
    if state.get('date',today)>today: raise ValueError('Stale data')
    X,names,t,code,ids=design(df,days,compute_labels=False)
    tt=df.t.to_numpy(); cc=df.code.to_numpy(); bars=df[['open','high','low','close']].to_numpy()
    assert np.array_equal(t,tt[ids]) and np.array_equal(cc[ids],code)
    close=bars[ids,3]
    limits=[None,close,close*.99,close*.98]+[df.groupby('code').close.rolling(w).mean().droplevel(0).to_numpy()[ids] for w in (5,10,20,60)]+[bars[ids,1]]
    del df
    @functools.lru_cache(maxsize=3)
    def labels(e,h,tp,sl): return outcome(tt,cc,bars,ids,limits[e],e,h,tp/100,sl/100)
    def col(name): return X[:,names.index(name)]
    # Pure OHLCV proxy for market regime, not a separate index feed.
    broad=col('全市場上漲比例')
    # Exact previous OHLC from the consecutive 61-day history.
    pc=bars[ids-1,3]; po=bars[ids-1,0]; opn=bars[ids,0]
    market=(broad>=.58,broad<=.42,(broad>.42)&(broad<.58))
    def gate(p):
        a=col(str(p['ma'])+'日均線乖離'); slope=col(str(p['ma'])+'日均線斜率')
        vol=col('5日量比'); k=p['setup']; tol=p['pull']/100
        mask=np.ones(len(t),bool)
        if k==1: mask=(slope>0)&(col('5日均線乖離')<col('20日均線乖離'))&(close<opn)&(vol<=p['vol'])&(np.abs(a)<=tol)
        if k==2: mask=(col('20日距高點')>=-tol)&(col('20日波動')<=.06)&(close>pc)&(vol>=1/p['vol'])
        if k==3: mask=(pc<po)&(opn<=pc)&(close>=po)&(col('20日距低點')<=.15)
        if k==4: mask=(col('5日漲幅')>0)&(col('20日漲幅')<0)&(close>pc)
        if p['regime']: mask=mask&market[p['regime']-1]
        return mask
    vintage=today[:4]; cut=int(np.searchsorted(days,vintage+'-01-01'))
    if n-cut<180: cut=int(np.searchsorted(days,str(int(vintage)-1)+'-01-01'))
    cohort=days[cut]; folds=[(cut-360,cut-180),(cut-180,cut)]
    assert cut>=580
    D=op.distributions
    space=dict(trees=D.IntDistribution(50,250,step=50),depth=D.IntDistribution(2,7),
        lr=D.FloatDistribution(.02,.2,log=True),fraction=D.FloatDistribution(.25,1.,step=.25),
        years=D.IntDistribution(1,5),entry=D.IntDistribution(0,8),top=D.IntDistribution(1,10),
        threshold=D.FloatDistribution(.20,.75,step=.05),subset=D.IntDistribution(0,9999),
        horizon=D.CategoricalDistribution([1,2,3,5,8,10,15,20]),
        tp=D.IntDistribution(2,15),sl=D.IntDistribution(1,8),setup=D.IntDistribution(0,4),
        ma=D.CategoricalDistribution([5,10,20,60]),pull=D.IntDistribution(1,5),
        vol=D.FloatDistribution(.4,1.,step=.1),regime=D.IntDistribution(0,3))
    maxtrain=int(os.getenv('MAX_TRAIN_ROWS','120000'))
    def columns(p):
        return np.sort(np.random.default_rng(p['subset']).choice(X.shape[1],round(X.shape[1]*p['fraction']),replace=False))
    def evaluate(kind,p,windows,capture=None):
        end,net,filled=labels(p['entry'],p['horizon'],p['tp'],p['sl'])
        mask=gate(p); cols=columns(p); chosen=[]; closed=[]; sizes=[]; fold_results=[]
        for a,b in windows:
            train=np.flatnonzero(mask&(t>=a-242*p['years'])&(end>=0)&(end<a))
            if len(train)>maxtrain:
                # Fixed seed sample, no randomness dependent on holdout.
                train=np.sort(np.random.default_rng(42).choice(train,maxtrain,replace=False))
            sizes.append(len(train))
            # Use only signals with scheduled max holding period before the fold ends.
            target=np.flatnonzero(mask&(t>=a)&(t+p['horizon']<b))
            if len(train)<100 or len(np.unique(net[train]>0))<2 or not len(target):
                fold_results.append(dict(n=0,win=0,avg=0)); continue
            opts=dict(n_estimators=p['trees'],learning_rate=p['lr'],max_depth=p['depth'],random_state=42,n_jobs=2)
            if kind=='CatBoost': m=CatBoostClassifier(iterations=p['trees'],depth=p['depth'],learning_rate=p['lr'],random_seed=42,verbose=False,allow_writing_files=False,thread_count=2)
            elif kind=='LightGBM': m=LGBMClassifier(**opts,num_leaves=min(63,2**p['depth']),verbosity=-1)
            else: m=xgb.XGBClassifier(**opts,tree_method='hist')
            m.fit(X[np.ix_(train,cols)],(net[train]>0).astype(int))
            if capture is not None: capture.append((m,cols,a))
            s=m.predict_proba(X[np.ix_(target,cols)])[:,1]; order=np.lexsort((code[target],-s,t[target])); d=t[target[order]]
            sel=target[order[(np.arange(len(d))-np.searchsorted(d,d)<p['top'])&(s[order]>=p['threshold'])]]
            done=sel[(end[sel]>=0)&(end[sel]<b)]
            chosen.extend(sel); closed.extend(done)
            fold_results.append(stats(t[done],net[done]))
        ix=np.asarray(closed,dtype=int); z=stats(t[ix],net[ix]); fills=int(filled[chosen].sum()) if chosen else 0
        z.update(signals=len(chosen),pending=fills-len(ix),unfilled=len(chosen)-fills,
            missing_rate=(fills-len(ix))/max(fills,1),training=sizes,folds=fold_results)
        return z
    def current(): return [x for x in rows if x.get('version')==VERSION and x['cohort']==cohort]
    def study(kind):
        past=[x for x in current() if x['kind']==kind]
        st=op.create_study(direction='maximize',sampler=op.samplers.TPESampler(seed=100+len(rows),n_startup_trials=12))
        for x in past[-500:]: st.add_trial(op.trial.create_trial(params=x['params'],distributions=space,value=x['value']))
        # Broad starting strategies, then adaptive search over all parameters.
        seeds=[dict(entry=0,horizon=5,tp=5,sl=3,setup=0),dict(entry=1,horizon=3,tp=3,sl=2,setup=1),
               dict(entry=8,horizon=10,tp=8,sl=4,setup=2)]
        if len(past)<len(seeds):
            st.enqueue_trial(dict(trees=100,depth=4,lr=.06,fraction=.5,years=2,top=5,
                threshold=.35,subset=42,ma=5,pull=2,vol=.8,regime=0,**seeds[len(past)]))
        return st
    lock=next((x['lock'] for x in current() if 'lock' in x),None)
    curve=state.get('curve',[]) if state.get('version')==VERSION and state.get('cut')==cohort else []
    def publish():
        pool=[x for x in current() if x['z']['n']>=200]
        best=[max(group,key=lambda r:r['value']) for k in kinds if (group:=[x for x in pool if x['kind']==k])]
        peak=max((x['z']['win'] for x in pool),default=None)
        curve.append([len(rows),peak])
        result=dict(version=VERSION,date=today,time=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M'),
            count=len(rows),version_count=len([x for x in rows if x.get('version')==VERSION]),
            cohort_count=len(current()),legacy_count=len([x for x in rows if x.get('version')!=VERSION]),
            batch=len(rows)-initial,leaders=sorted(best,key=lambda r:-r['value']),lock=lock,curve=curve[-100:],
            peak=peak,avg=max((x['z']['avg'] for x in pool),default=None),
            rejected=sum(not eligible(x['z']) for x in current()),start=days[cut-360],cut=cohort,
            data_start=days[0],sessions=n,entries=entries,setups=setups,regimes=regimes,
            gates=rules,train_cap=maxtrain,feature_names=names)
        atomic_json(report,result)
    for _ in range(int(os.getenv('BATCH','24'))):
        if time.monotonic()-start>int(os.getenv('SEARCH_SECONDS','2400')): break
        kind=kinds[len(current())%3]; st=study(kind); trial=st.ask(fixed_distributions=space); p=trial.params
        print('Training',len(rows)+1,kind,p,flush=True); z=evaluate(kind,p,folds); value=objective(z)
        st.tell(trial,value)
        row=dict(version=VERSION,id=len(rows)+1,kind=kind,params=p,z=z,value=value,cohort=cohort,date=today,
                 features=[names[i] for i in columns(p)])
        # Freeze a single candidate BEFORE inspecting the reserved later period.
        if not lock and eligible(z):
            captured=[]
            hold=evaluate(kind,p,[(cut,n)],capture=captured)
            lock=dict(candidate=dict(row),holdout=hold,passed=eligible(hold),asof=today)
            if lock['passed']:
                import joblib
                model,cols,bound=captured[0]
                dest=root/'champions'/f'v{VERSION}-{cohort}-{row["id"]}.joblib'
                dest.parent.mkdir(exist_ok=True)
                joblib.dump(dict(model=model,features=[names[i] for i in cols],params=p,
                    trained_before=days[bound],holdout=hold,version=VERSION),dest,compress=3)
                lock['artifact']=str(dest.relative_to(root))
            row['lock']=lock
        rows.append(row)
        with archive.open('a') as f: f.write(json.dumps(row,default=float,allow_nan=False,ensure_ascii=False)+'\n')
        publish(); print('Validation',row['id'],kind,z,flush=True)
        assert json.loads(report.read_text())['count']==len(rows)
    if len(rows)==initial: print('Time budget exhausted before trial; prior checkpoint retained',flush=True)

if __name__=='__main__':
    if os.getenv('P13_SELF_TEST')=='1': test(); print('P13 v2 tests passed')
    else: run()
