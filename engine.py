import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

features=['距五日線','量比','五日斜率','均線差','當日漲幅','振幅']
cols=['date','code','open','high','low','close','volume']

def demo():
    rng=np.random.default_rng(172)
    dates=pd.bdate_range(end='2025-12-31',periods=420)
    frames=[]
    for i in range(36):
        n=len(dates)
        c=50*np.exp(np.cumsum(rng.normal(.002,.018,n)))
        o=c*(1+rng.normal(0,.012,n))
        v=rng.integers(500,4000,n)
        if i<12:
            c[-25:]=np.arange(76,101)
            c[-1]=98.5
            o[-1]=100
            v[-1]=100
        frames.append(pd.DataFrame(dict(date=dates,code=f'D{i+1:02}',open=o,high=np.maximum(o,c)*1.01,
            low=np.minimum(o,c)*.99,close=c,volume=v)))
    return pd.concat(frames,ignore_index=True).round(4)

def prepare(df,tol=.02,vr=1.):
    if not set(cols)<=set(df): raise ValueError('缺少欄位，請依範例格式匯入。')
    d=df[cols].copy()
    d.date=pd.to_datetime(d.date,format='%Y-%m-%d').dt.normalize()
    d.code=d.code.astype('string').str.strip()
    nums=cols[2:]
    d[nums]=d[nums].apply(pd.to_numeric).astype(float)
    if (d.empty or d.isna().any().any() or d.code.eq('').any() or d.duplicated(['date','code']).any()
        or not np.isfinite(d[nums]).all().all() or (d[nums]<=0).any().any()
        or (d.high<d[['open','close','low']].max(axis=1)).any() or (d.low>d[['open','close']].min(axis=1)).any()):
        raise ValueError('請檢查重複日期與代號、空值、價格高低或非正數。')
    d=d.sort_values(['code','date']).reset_index(drop=True)
    g=d.groupby('code',sort=False)
    for n in (5,10,20):
        k=f'MA{n}'
        d[k]=g.close.rolling(n).mean().droplevel(0)
        d[k+'升']=d[k]>g[k].shift()
    d['距五日線']=d.close/d.MA5-1
    d['量比']=d.volume/g.volume.transform(lambda x:x.shift().rolling(5).mean())
    d['五日斜率']=d.MA5/g.MA5.shift()-1
    d['均線差']=d.MA5/d.MA20-1
    d['當日漲幅']=d.close/g.close.shift()-1
    d['振幅']=(d.high-d.low)/d.close
    d['多頭排列']=(d.MA5>d.MA10)&(d.MA10>d.MA20)
    d['均線上揚']=d[['MA5升','MA10升','MA20升']].all(axis=1)
    d['黑K']=d.close<d.open
    d['量縮']=d['量比']<vr
    d['回測']=d['距五日線'].abs()<=tol
    d['符合']=d[rules].all(axis=1)
    return d

rules=['多頭排列','均線上揚','黑K','量縮','回測']

def trades(d,h,tp,sl,cost):
    # Only past signals with observable exits can be labeled.
    rows=[]
    for _,a in d.groupby('code'):
        bars=a[['open','high','low','close']].to_numpy()
        for i in np.flatnonzero(a['符合'].to_numpy()):
            if i+1>=len(a): continue
            buy=bars[i+1,0]
            up,down=buy*(1+tp),buy*(1-sl)
            for j in range(i+1,min(i+h+1,len(a))):
                o,hi,lo,c=bars[j]
                if o<=down or o>=up: price,why=o,'跳空'
                elif lo<=down: price,why=down,'停損'
                elif hi>=up: price,why=up,'停利'
                elif j==i+h: price,why=c,'到期'
                else: continue
                rows.append((a.index[i],a.date.iloc[i+1],a.date.iloc[j],buy,price,why,price/buy-1-cost))
                break
    labels=pd.DataFrame(rows,columns=['id','進場日','出場日','進場價','出場價','原因','淨報酬']).set_index('id')
    return d.loc[labels.index].join(labels).sort_values('date')

def predict(train,target):
    out=target.copy()
    out[['LightGBM','XGBoost','模型分數']]=np.nan
    if target.empty or len(train)<60 or train['淨報酬'].gt(0).nunique()<2: return out
    for name,model in [('LightGBM',LGBMClassifier(n_estimators=50,num_leaves=7,verbosity=-1,n_jobs=1,random_state=2)),
                       ('XGBoost',XGBClassifier(n_estimators=50,max_depth=3,learning_rate=.07,n_jobs=1,random_state=2))]:
        model.fit(train[features].values,train['淨報酬'].gt(0).astype(int).values)
        out[name]=model.predict_proba(target[features].values)[:,1]
    out['模型分數']=out[['LightGBM','XGBoost']].mean(axis=1)
    return out.sort_values('模型分數',ascending=False)

def evaluate(d,h=5,tp=.1,sl=.05,cost=.005):
    t=trades(d,h,tp,sl,cost)
    days=np.sort(d.date.unique())
    split=pd.Timestamp(days[int(.7*len(days))])
    train=t[t['出場日']<split]
    test=predict(train,t[t.date>=split])
    latest=d.date.max()
    today=predict(t[t['出場日']<latest],d[(d.date==latest)&d['符合']])
    return today,t,test,split,len(train)
