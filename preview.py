from engine import *
from pathlib import Path
d=prepare(demo())
a,t,v,s,n=evaluate(d)
b=d.groupby('code').tail(1).copy().join(a[['模型分數']]).sort_values('模型分數',ascending=False)
b['series']=d.groupby('code').close.apply(lambda x:list(x.tail(45))).reindex(b.code).values
def pack(x):
    x=x.copy()
    x.date=x.date.dt.strftime('%Y-%m-%d')
    return x.to_json(orient='records',force_ascii=False)
html=Path('mobile.template').read_text()
Path('index.html').write_text(html.replace('__DATA__',pack(b)).replace('__TRADES__',pack(t[['date','code','淨報酬','原因']])).replace('__TEST__',pack(v[['date','code','淨報酬','模型分數','LightGBM','XGBoost']])))
