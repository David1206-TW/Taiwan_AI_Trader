from engine import *
from streamlit.testing.v1 import AppTest
d=prepare(demo())
a,t,v,s,n=evaluate(d)
assert len(a)==12 and a[['LightGBM','XGBoost']].notna().all().all()
assert set(v.index)==set(t.index[t.date>=s]) and len(v)==222
assert n==sum(t.出場日<s)
assert (t.date<t.進場日).all()
assert evaluate(prepare(demo().head(15)))[0].empty
app=AppTest.from_file('app.py',default_timeout=30).run()
for page in ['策略選股','個股診斷','策略回測','模型績效驗證']:
    assert not app.exception
    app.radio[0].set_value(page).run()
    assert not app.exception
    print(page,app.subheader[0].value)
    if page=='策略選股':
        assert len(app.button)==12
        app.button[-1].click().run()
        assert not app.exception and app.radio[0].value=='個股診斷'
