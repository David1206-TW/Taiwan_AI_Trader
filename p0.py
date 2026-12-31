"""Private daily records for Model A. Only invoked by GitHub Actions."""
import json, os, re
from pathlib import Path
import pandas as pd
import numpy as np

store=Path('ledger')
run=os.environ['GITHUB_SERVER_URL']+'/'+os.environ['GITHUB_REPOSITORY']+'/actions/runs/'+os.environ['GITHUB_RUN_ID']
clock=pd.Timestamp.now(tz='Asia/Taipei')
for folder in ('signals','quotes','outcomes','daily'):
    (store/folder).mkdir(exist_ok=True)

def supplement(raw,fetch,clean_frame,minimum,limit):
    endpoints={
        'twse': ('https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL','Code OpeningPrice HighestPrice LowestPrice ClosingPrice TradeVolume'),
        'tpex': ('https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes','SecuritiesCompanyCode Open High Low Close TradingShares')}
    batches=[]
    for file in sorted((store/'quotes').glob('*.csv')):
        if minimum<=file.stem<=limit:
            batches.append(pd.read_csv(file,dtype={'code':str,'date':str}))
    for market,(url,fields) in endpoints.items():
        try:
            rows=[]
            for item in json.loads(fetch(url)):
                key=re.sub('[^0-9]','',str(item['Date']))
                if len(key)==7: key=str(int(key[:3])+1911)+key[3:]
                date=pd.to_datetime(key,format='%Y%m%d').strftime('%Y-%m-%d')
                if not minimum<=date<=limit: continue
                code,*vals=[str(item.get(k,'')).strip().replace(',','') for k in fields.split()]
                if re.fullmatch('[1-9][0-9]{3}',code) and not code.startswith('91'):
                    rows.append([date,code,*vals,market])
            f=clean_frame(rows)
            if f.date.nunique()!=1 or len(f)<(900 if market=='twse' else 700): raise ValueError('insufficient coverage')
            print('Official',market,f.date.iloc[0],len(f))
            batches.append(f)
        except Exception as e:
            print('::warning::Official source unavailable',market,type(e).__name__)
    return pd.concat([raw,*batches],ignore_index=True).drop_duplicates(['date','code'],keep='last')

def save(frame,path):
    frame.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.9g')

def volume5(raw, last):
    # Both exchanges supply shares. Use the same five sessions for all codes.
    dates=sorted(raw.loc[raw.date<=last,'date'].unique())[-5:]
    if len(dates)!=5:
        raise ValueError('不足五個交易日')
    v=raw[raw.date.isin(dates)].pivot(index='code',columns='date',values='volume')
    shares=v.apply(pd.to_numeric,errors='coerce')
    return shares.where(np.isfinite(shares) & (shares>=0)).sum(axis=1,min_count=5)/5000


def liquid(frame, lots):
    frame=frame.copy()
    frame['五日均量張']=frame.code.map(lots)
    return frame.loc[frame['五日均量張'].ge(1000)].copy()


def audit(d,window,coverage,last,raw,results,out,report,source):
    day=pd.Timestamp(last)
    valid=window.MA20.notna() & window.groupby('code').cumcount().ge(0) & d.groupby('code').cumcount().reindex(window.index).ge(20)
    scan=window.assign(ready=valid).groupby('date').agg(有行情=('code','size'),可計算=('ready','sum'),符合=('符合','sum'))
    scan['不足21筆']=scan.有行情-scan.可計算
    scan.to_csv(out/'daily_scan.csv',encoding='utf-8-sig')
    stats=window.groupby('code').agg(有行情日數=('date','size'),策略訊號=('符合','sum'))
    for h,t in results.items():
        agg=t.groupby('code').淨報酬.agg(['size','mean',lambda x:(x>0).mean()])
        agg.columns=[str(h)+'日完成數',str(h)+'日均報酬',str(h)+'日勝率']
        stats=stats.join(agg)
    stats.to_csv(out/'all_stocks.csv',encoding='utf-8-sig')
    prior=sorted((store/'signals').glob('*.csv'))
    if prior and prior[-1].stem>last: raise ValueError('行情日期倒退，保留先前結果')
    if raw.date.max()>last or coverage.index.max()>last: raise ValueError('當日兩市場未齊')
    if (clock.date()-day.date()).days>5: raise ValueError('行情過舊，未發布')
    for market in ['twse','tpex']:
        if coverage.loc[last,market]<.93*coverage[market].tail(21).median(): raise ValueError('市場覆蓋異常 '+market)
    quote=store/'quotes'/(last+'.csv')
    if not quote.exists(): save(raw[raw.date==last],quote)
    lots=volume5(raw,last)
    target=store/'signals'/(last+'.csv')
    if not target.exists():
        picks=None
        for h in (5,10,20):
            a=pd.read_csv(out/f'candidates_{h}d.csv',dtype={'code':str}).set_index('code')
            if picks is None: picks=a[['date','market','close','MA5','MA10','MA20','量比']].copy()
            assert set(a.index)==set(picks.index)
            for col in ['LightGBM','XGBoost','模型分數']: picks[col+str(h)]=a[col]
        picks=liquid(picks.reset_index(),lots).set_index('code')
        assert picks.index.is_unique and len(picks)<=scan.loc[day,'符合']
        picks['created']=clock.isoformat()
        picks['version']=os.environ['GITHUB_SHA']
        picks['run']=run
        save(picks.reset_index(),target)
        target.with_suffix('.json').write_text(json.dumps(dict(asof=last,count=len(picks),created=clock.isoformat(),source=source,run=run,version=os.environ['GITHUB_SHA'])))
        (store/'daily'/(last+'.md')).write_text(report)
    frozen=pd.read_csv(target,dtype={'code':str})
    assert frozen.code.is_unique
    frozen=liquid(frozen,lots).sort_values('模型分數5',ascending=False,kind='stable')
    save(frozen,store/'daily'/'latest_filtered.csv')
    # A result becomes eligible only when its frozen timestamp predates the next open.
    bars=d.set_index(['date','code']).sort_index()
    dates=pd.DatetimeIndex(sorted(d.date.unique()))
    charts=[]
    periods=[1,3,5,10,20]
    for path in sorted((store/'signals').glob('*.csv')):
        date=pd.Timestamp(path.stem)
        record=store/'outcomes'/path.name
        if date not in dates:
            if record.exists(): charts.append(pd.read_csv(record,dtype={'code':str}))
            continue
        orig=pd.read_csv(path,dtype={'code':str})
        if orig.empty: continue
        follow=dates[dates>date][:20]
        res=orig[['date','code','created','模型分數5']].copy()
        res['status']='待進場'
        for n in periods: res[f'D{n}']=np.nan
        if len(follow):
            timely=pd.Timestamp(orig.created.iloc[0])<follow[0].tz_localize('Asia/Taipei')+pd.Timedelta(hours=9)
            prices=bars.loc[(slice(follow[0],follow[-1]),slice(None)),['open','close']].reset_index()
            o=prices[prices.date==follow[0]].set_index('code').open
            res['entry']=res.code.map(o)
            res['status']=np.where(res.entry.isna(),'次日無開盤','有效' if timely else '事後補登')
            for n in periods:
                if len(follow)<n: continue
                close=prices[prices.date==follow[n-1]].set_index('code').close
                res[f'D{n}']=(res.code.map(close)/res.entry-1-.005).where(res.status=='有效')
        if record.exists():
            prev=pd.read_csv(record,dtype={'code':str}).set_index('code')
            for c in ['D'+str(n) for n in periods]:
                res[c]=res.code.map(prev[c]).combine_first(res[c])
        save(res,record)
        charts.append(res)
    all_rows=pd.concat(charts,ignore_index=True) if charts else pd.DataFrame(columns=['D'+str(n) for n in periods])
    save(all_rows,out/'forward.csv')
    lastscan=scan.loc[day]
    missed=[x.strftime('%Y-%m-%d') for x in dates if prior and x>=pd.Timestamp(prior[0].stem) and not (store/'signals'/(x.strftime('%Y-%m-%d')+'.csv')).exists()]
    text=['# 台股研究室',f'**行情 {last}**　｜　台北時間 {clock:%Y-%m-%d %H:%M} 檢查',
          f'上市 {coverage.loc[last,"twse"]}、上櫃 {coverage.loc[last,"tpex"]} · 有行情 {lastscan.有行情} 檔 · 可計算 {lastscan.可計算} 檔 · 五日均量 ≥ 1,000 張 **{len(frozen)} 檔**',
          f'一年內有行情 {len(stats)} 檔，曾出現訊號 {int((stats.策略訊號>0).sum())} 檔。代號篩選不等同完整掛牌名冊。',
          f'[手動補跑及狀態](https://github.com/{os.environ["GITHUB_REPOSITORY"]}/actions/workflows/daily.yml) · [本次執行]({run}) · [篩選後 CSV](daily/latest_filtered.csv) · [原始快照](signals/{last}.csv) · [歷史結果](outcomes/) · [一年回測](daily/{last}.md)',
          '### 前瞻追蹤',f'已記錄 {len(charts)} 個有訊號的交易日，共 {len(all_rows)} 筆。缺少當時預測的日期 '+('、'.join(missed) or '無')+'。',
          '次日開盤至指定交易日收盤，扣 0.5% 成本，不設停損停利。未到期、缺價、事後補登不列入。未調整除權息。',
          '|期間|有效筆數|勝率|平均淨報酬|\n|---|---:|---:|---:|']
    # Only show a same-day research summary for a completed Taiwan session.
    if day.date() != clock.date() or clock.hour*60+clock.minute < 810:
        brief=[f'> **尚無本次執行日的收盤排名**。下方為 {last} 歷史快照。請於交易日 15:35 或 19:15 排程後確認行情日期。']
    else:
        brief=[f'### {last} ｜ 5 日模型分數前五名']
        ranked=frozen.copy()
        ranked['模型分數5']=pd.to_numeric(ranked['模型分數5'],errors='coerce')
        ranked=ranked[ranked['模型分數5'].between(0,1)].sort_values(['模型分數5','code'],ascending=[False,True]).head(5)
        if ranked.empty:
            brief.append('沒有符合策略的股票。' if frozen.empty else '候選股目前沒有有效的模型分數。')
        else:
            brief.extend(['僅比較符合策略的股票，依未校準分數排序。分數不是實際勝率。','|排名|代號|收盤|五日均量(張)|模型分數 (0–1)|\n|---:|---|---:|---:|---:|'])
            for pos,(_,row) in enumerate(ranked.iterrows(),1):
                brief.append(f'|{pos}|{row.code}|{row.close:.2f}|{row.五日均量張:,.1f}|{row.模型分數5:.4f}|')
    text[2:2]=brief
    for n in periods:
        r=all_rows[f'D{n}'].dropna()
        line=f'{(r>0).mean():.1%}|{r.mean():+.2%}' if len(r) else '—|—'
        text.append(f'|D+{n}|{len(r)}|{line}|')
    text+=['### 候選股（五日均量至少 1,000 張）','5 日模型使用策略出場條件，與上方固定持有 D+5 的統計不同。百分比為未校準分數。','|代號|收盤|五日均量(張)|5 日|10 日|20 日|\n|---|---:|---:|---:|---:|---:|']
    for _,r in frozen.iterrows():
        sc=['—' if pd.isna(r['模型分數'+h]) else format(r['模型分數'+h],'.1%') for h in ('5','10','20')]
        text.append(f'|{r.code}|{r.close:.2f}|{r.五日均量張:,.1f}|'+ '|'.join(sc)+'|')
    text+=['資料來自臺灣證券交易所、櫃買中心與歷史存檔。此頁保留最近一次成功更新，實際日期以頁首為準。']
    dashboard='\n\n'.join(text).replace('|\n\n|','|\n|')
    (store/'README.md').write_text(dashboard)
    (store/'scan.csv').write_bytes((out/'daily_scan.csv').read_bytes())
    (store/'stocks.csv').write_bytes((out/'all_stocks.csv').read_bytes())
    print('P0',last,len(frozen),'first snapshot preserved',len(prior),'prior dates')
    return dashboard
