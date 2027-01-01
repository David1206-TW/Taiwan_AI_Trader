"""Daily-bar research only. No orders, credentials or LLM calls."""
import json, textwrap, os, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import optuna
from engine import LGBMClassifier, XGBClassifier
optuna.logging.set_verbosity(optuna.logging.WARNING)
output=Path('ledger/research.json')
strategies=['量縮黑K回測','低檔陽包陰','整理突破','強勢回測十日線','突破季線後首次回測','低檔動能回升']
entries=['隔日開盤','前收','前收減1%','前收減2%','五日線','十日線','隔日收紅再隔日開盤']

def history():
    # Reuse the same audited daily ingestion prefix, with a wider lookback.
    src=Path('.github/workflows/daily.yml').read_text()
    body=textwrap.dedent(src.split("python - <<'PY'\n",1)[1].split('\n          d=prepare(raw)',1)[0])
    assert body.count('years=1')==2 and 'raw=raw[raw.date<=last]' in body
    env={}
    exec(compile(body.replace('years=1','years=5'),'daily-ingestion','exec'),env)
    raw=env['raw']; cov=env['coverage']; last=env['last']
    days=sorted(cov.index)
    assert len(days)>=675 and (pd.Timestamp(last)-pd.Timestamp(days[0])).days>=1050, '歷史資料不足三年'
    assert (cov.TWSE_OK & cov.TPEX_OK).mean()>=.98 and max(np.diff(pd.to_datetime(days).values)/np.timedelta64(1,"D"))<=16, '行情覆蓋異常'
    print('History',days[0],last,len(days),flush=True)
    return raw[raw.date.isin(days)].reset_index(drop=True),days

def signals(df,days):
    df['t']=pd.Index(days).get_indexer(df.date)
    g=df.groupby('code',sort=False)
    def roll(col,n,op='mean'):
        return getattr(g[col].rolling(n),op)().droplevel(0)
    c=df.close; o=df.open; v=df.volume
    a,b,m,q=[roll('close',n) for n in (5,10,20,60)]
    def lag(x,n=1): return x.groupby(df.code).shift(n)
    pc=lag(c); vr=v/lag(roll('volume',5)); hi=lag(roll('high',20,'max')); lo=lag(roll('low',20,'min'))
    trend=(a>b)&(b>m)&(m>lag(m)); pull=(df.low<=q*1.01)&(c>=q)
    cross=(pc<=lag(q))&(c>q)
    lastcross=df.t.where(cross).groupby(df.code).ffill()
    lastpull=lag(df.t.where(pull).groupby(df.code).ffill()).fillna(-1)
    mom=c/lag(c,5)-1
    masks=[trend&(a>lag(a))&(b>lag(b))&(c<o)&(vr<1)&((c/a-1).abs()<=.02),
           (pc<lag(o))&(o<=pc)&(c>lag(o))&(pc<=lo*1.08)&(lag(pc)>lag(o,2)),
           (hi/lo<1.22)&(c>hi)&(vr>1.2),
           trend&(b>lag(b))&(df.low<=b*1.015)&(c>=b)&(c/b<1.04),
           pull&(df.t>lastcross)&(df.t-lastcross<=15)&(lastpull<=lastcross),
           (pc<=lo*1.08)&(lag(mom)<0)&(mom>lag(mom))&(c>pc)&(c<m)]
    ok=(roll('volume',5)>=5000000)&(df.t-lag(df.t,60)==60)
    masks=[np.flatnonzero(ok & mask) for mask in masks]
    X=np.column_stack([c/a-1,c/b-1,a/m-1,m/q-1,c/pc-1,mom,vr,(df.high-df.low)/c,c/hi-1,c/lo-1,a/lag(a)-1,b/lag(b)-1]).astype('float32')
    return X,masks,np.column_stack([c,c,c*.99,c*.98,a,b,c])

def simulate(bars,ids,limit,h,e):
    # Input contains consecutive, complete trading sessions only.
    start=1+(e==6); o,hi,lo,c=bars[ids+start].T
    buy=o.copy(); fill=np.ones(len(ids),bool)
    if 1<=e<=5:
        price=limit[ids,e]; fill=lo<=price; buy=np.minimum(o,price)
    if e==6: fill=bars[ids+1,3]>bars[ids+1,0]
    stop=buy*.95; take=buy*1.10; result=np.full(len(ids),np.nan)
    active=fill.copy()
    for k in range(h):
        op,high,low,close=bars[ids+start+k].T
        # A pre-fill high cannot establish a take-profit on a limit entry.
        hit=(high>=take)&((k>0)|(o<=buy))
        exitprice=np.select([(k>0)&((op<=stop)|(op>=take)),low<=stop,hit], [op,stop,take],default=close)
        done=active&((low<=stop)|hit|(k==h-1))
        result[done]=exitprice[done]/buy[done]-1-.005
        active[done]=False
    return result

def model(kind,p):
    opts=dict(n_estimators=p['trees'],max_depth=p['depth'],learning_rate=p['lr'],random_state=42,n_jobs=2)
    if kind=='LightGBM': return LGBMClassifier(**opts,num_leaves=min(31,2**p['depth']),verbosity=-1)
    return XGBClassifier(**opts,tree_method='hist',verbosity=0)

def stats(t,r):
    valid=np.isfinite(r); x=r[valid]; n=len(x)
    if not n: return dict(n=0,orders=len(r),win=0,avg=0,pf=0,dd=1)
    losses=-x[x<0].sum(); pf=x[x>0].sum()/losses if losses else (999 if x.sum()>0 else 0)
    # Equal daily cohorts ordered by signal date. This is not account drawdown.
    daily=pd.Series(x).groupby(t[valid]).mean().to_numpy()
    equity=np.r_[1.,np.cumprod(1+daily)]
    return dict(n=n,orders=len(r),win=float((x>0).mean()),avg=float(x.mean()),pf=float(pf),dd=float(1-(equity/np.maximum.accumulate(equity)).min()))

def choose(t,s,p):
    order=np.lexsort((-s,t)); dates=t[order]
    ranks=np.arange(len(order))-np.searchsorted(dates,dates)
    return order[(ranks<p['top'])&(s[order]>=p['threshold'])]

def passed(z):
    return z['n']>=200 and z['win']>=.55 and z['avg']>=.01 and z['pf']>=1.5 and z['dd']<=.15

def run():
    df,days=history(); n=len(days); cut=int(n*.8)
    X,masks,L=signals(df,days); bars=df[['open','high','low','close']].to_numpy()
    t=df.t.to_numpy(); codes=df.code.to_numpy(); del df
    previous=json.loads(output.read_text()) if output.exists() else {}
    tune=not previous or os.getenv('RETRAIN')=='yes' or previous.get('version')!=1
    report=dict(version=1,date=days[-1],begin=days[0],sessions=n,trained=days[-1],testStart=days[cut],leaderboard=[],picks=[],qualified=False)
    def sample(i,h):
        ids=masks[i]; ids=ids[ids+h+1<len(t)]
        return ids[(codes[ids]==codes[ids+h+1])&(t[ids+h+1]==t[ids]+h+1)]
    def score(ids,r,split,target,p,kind):
        train=(t[ids]+p['h']+1<split)&np.isfinite(r)
        y=(r[train]>0).astype(int)
        if len(y)<100 or len(np.unique(y))<2 or not len(target): return None
        clf=model(kind,p); clf.fit(X[ids[train]],y)
        return clf.predict_proba(X[target])[:,1]
    if tune:
        for i,h in itertools.product(range(6),(5,10,20)):
            ids=sample(i,h); dates=t[ids]
            returns=[simulate(bars,ids,L,h,e) for e in range(7)]
            for kind in ('LightGBM','XGBoost'):
                def objective(trial):
                    p=dict(i=i,h=h,kind=kind,e=trial.suggest_int('e',0,6),trees=trial.suggest_int('trees',50,180,step=10),depth=trial.suggest_int('depth',2,7),lr=trial.suggest_float('lr',.025,.18,log=True),top=trial.suggest_categorical('top',[1,3,5,10]),threshold=trial.suggest_categorical('threshold',[0.,.35,.45,.5]))
                    r=returns[p['e']]; parts=[]
                    for left,right in [(int(.5*n),int(.65*n)),(int(.65*n),cut)]:
                        val=np.flatnonzero((dates>=left)&(dates+h+1<right))
                        s=score(ids,r,left,ids[val],p,kind)
                        if s is None: return -100
                        parts.extend(val[choose(dates[val],s,p)])
                    z=stats(dates[parts],r[parts]); trial.set_user_attr('record',dict(params=p,validation=z))
                    if z['n']<100: return -100
                    return z['avg']+.04*(z['win']-.55)-.02*z['dd']
                study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=42,n_startup_trials=7))
                for e in range(7): study.enqueue_trial({'e':e,'top':5,'threshold':0.})
                study.optimize(objective,n_trials=int(os.getenv('TRIALS','14')))
                print(i,h,kind,study.best_value,flush=True)
                if study.best_value>-100: report['leaderboard'].append(dict(**study.best_trial.user_attrs['record'],value=study.best_value))
        report['leaderboard'].sort(key=lambda x:-x['value'])
        if report['leaderboard']:
            # Select one challenger before opening the final 20%.
            p=report['leaderboard'][0]['params']; ids=sample(p['i'],p['h']); dates=t[ids]
            r=simulate(bars,ids,L,p['h'],p['e']); test=np.flatnonzero(dates>=cut)
            s=score(ids,r,cut,ids[test],p,p['kind'])
            if s is not None:
                selected=test[choose(dates[test],s,p)]
                z=stats(dates[selected],r[selected]); report['test']=z; report['qualified']=passed(z)
                report['byTop']={}
                for k in (1,3,5,10):
                    sel=test[choose(dates[test],s,dict(p,top=k,threshold=0))]
                    report['byTop'][k]=stats(dates[sel],r[sel])
    else:
        report=previous; report.update(date=days[-1],picks=[])
    if report['leaderboard']:
        p=report['leaderboard'][0]['params']; i,h,e=p['i'],p['h'],p['e']; ids=sample(i,h)
        r=simulate(bars,ids,L,h,e); today=masks[i][t[masks[i]]==n-1]
        s=score(ids,r,n-1,today,p,p['kind'])
        if s is not None:
            for j in choose(t[today],s,p):
                k=today[j]; report['picks'].append(dict(code=str(codes[k]),score=float(s[j]),price=round(float(L[k,e]),3) if e in range(1,6) else None))
    report.update(strategies=strategies,entries=entries)
    output.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,default=float))
    print('Qualified',report['qualified'],report.get('test'),flush=True)

if __name__=='__main__': run()
