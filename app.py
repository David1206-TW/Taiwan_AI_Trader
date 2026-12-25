import streamlit as st
from io import BytesIO
from engine import demo,prepare,evaluate,rules,pd,np
st.set_page_config(page_title='台股研究室',page_icon='📈',layout='centered')
st.markdown("""<style>
.block-container{max-width:740px;padding:3.6rem 1rem 4rem}
h1{font-size:1.65rem!important}
[data-testid="stRadio"] [role="radiogroup"]{display:grid;grid-template-columns:1fr 1fr;gap:6px}
[data-testid="stRadio"] label{border:1px solid #809caa60;border-radius:12px;padding:10px;margin:0}
[data-testid="stRadio"] label:has(input:checked){background:#139e901a;border-color:#139e90}
</style>""",unsafe_allow_html=True)
st.title('台股研究室')
st.caption('MODEL A　／　強勢股量縮黑 K 回測五日線')
pages=['策略選股','個股診斷','策略回測','模型績效驗證']
if 'go' in st.session_state:
    st.session_state.page=pages[1]
    st.session_state.stock=st.session_state.pop('go')
page=st.radio('功能',pages,horizontal=True,key='page',label_visibility='collapsed')
with st.expander('行情資料與策略設定'):
    file=st.file_uploader('上傳日線 CSV（UTF-8）',type='csv')
    st.caption('date, code, open, high, low, close, volume　｜　日期 YYYY-MM-DD，請用一致的還原價格及成交量單位。')
    st.download_button('下載模擬 CSV 範例',demo().to_csv(index=False).encode('utf-8-sig'),'demo.csv')
    st.write('MA5 > MA10 > MA20，三線上揚且收黑')
    tol=st.slider('收盤距 MA5 上下限 (%)',.0,5.,2.,.1)
    vr=st.slider('當日量低於前五日均量的倍數',.1,1.,1.,.05)
    h=st.selectbox('最長持有交易日',[5,10,20])
    tp=st.selectbox('停利 (%)',[5,10,20],index=1)
    sl=st.selectbox('停損 (%)',[3,5,7],index=1)
    fee=st.number_input('每筆來回成本 (%)',0.,5.,.5,.05)
@st.cache_data(max_entries=4,ttl=1800,scope='session')
def run(raw,tol,vr,h,tp,sl,fee):
    df=demo() if raw is None else pd.read_csv(BytesIO(raw),dtype={'code':str})
    d=prepare(df,tol/100,vr)
    return d,*evaluate(d,h,tp/100,sl/100,fee/100)
try:
    d,today,t,test,split,n=run(None if file is None else file.getvalue(),tol,vr,h,tp,sl,fee)
except (ValueError,TypeError,OverflowError) as e:
    st.error(f'資料無法讀取，請核對範例格式。{e}')
    st.stop()
last=d.date.max()
universe=d[d.date==last]
if file is None: st.warning('模擬資料練習模式 · 非真實行情或實績')
st.caption(f'{last:%Y/%m/%d}　當日有資料 {len(universe)} / {d.code.nunique()} 檔　｜　持有上限 {h} 日 · 停利 {tp}% · 停損 {sl}%')
def pct(x):
    return '—' if pd.isna(x) else f'{x:.2%}'
def export(a,name):
    st.download_button('下載完整明細 CSV',a.to_csv(index=False).encode('utf-8-sig'),name+'.csv','text/csv')
def stats(a):
    if a.empty: st.info('尚無已出場樣本。');return
    r=a['淨報酬']
    with st.container(border=True):
        st.markdown(f'**{len(a):,} 筆**　｜　勝率 **{pct((r>0).mean())}**')
        st.write(f'每筆平均 {pct(r.mean())}　·　中位數 {pct(r.median())}')
        st.caption(f'最差單筆 {pct(r.min())}　／　最佳單筆 {pct(r.max())}')
def cards(a):
    if a.empty: st.info('當日無符合條件的股票。每檔至少需 21 筆日線。');return
    if a['模型分數'].isna().any(): st.info('訓練需至少 60 筆已出場訊號且同時有獲利與未獲利樣本，未評分者仍保留。')
    export(a,'candidates')
    q=st.text_input('搜尋代號',placeholder='輸入代號，留空顯示全部')
    a=a[a.code.str.contains(q,regex=False,case=False)]
    if a.empty: st.info('找不到代號');return
    i=st.selectbox('瀏覽頁次',range((len(a)+19)//20),format_func=lambda i:f'{20*i+1} – {min(20*i+20,len(a))} / {len(a)}') if len(a)>20 else 0
    for _,r in a.iloc[i*20:i*20+20].iterrows():
        with st.container(border=True):
            st.markdown(f"**{r.code}**　收盤 {r.close:.2f}　｜　分數 {pct(r.模型分數)}")
            st.caption(f'距 MA5 {pct(r.距五日線)}　·　量比 {r.量比:.2f} 倍')
            if st.button('查看診斷',key='view'+r.code,width='stretch'):
                st.session_state.go=r.code
                st.rerun()
if page==pages[0]:
    st.subheader(f'符合策略 {len(today)} 檔')
    st.caption(f'已評分 {today.模型分數.count()} 檔 · 依兩模型平均分數排序，無門檻，分數未經機率校準。')
    cards(today)
elif page==pages[1]:
    opts=sorted(d.code.unique())
    if st.session_state.get('stock') not in opts: st.session_state.stock=opts[0]
    code=st.selectbox('輸入或選擇代號',opts,key='stock')
    a=d[d.code==code]
    r=a.iloc[-1]
    if r.date!=last: st.warning(f'最新資料僅至 {r.date:%Y/%m/%d}，未列入當日選股。')
    st.subheader(f"{code}　{r.close:.2f}　"+('符合策略' if r.符合 else '未符合'))
    if len(a)<21: st.warning('未滿 21 筆日線，無法完整判定。')
    st.line_chart(a.tail(60).set_index('date')[['close','MA5','MA10','MA20']],height=220)
    for k,v in zip(rules,[f'{r.MA5:.2f} / {r.MA10:.2f} / {r.MA20:.2f}','三條均線皆高於前一日',f'開 {r.open:.2f} → 收 {r.close:.2f}',f'{r.量比:.2f} 倍 < {vr:g} 倍',f'距 MA5 {pct(r.距五日線)}，容許 ±{tol:g}%']):
        st.write(('✅ ' if r[k] else '▫️ ')+k+' · '+v.replace('nan','—').replace(' < ','，門檻低於 '))
    if code in today.code.values:
        z=today[today.code==code].iloc[0]
        st.write(f'LightGBM {pct(z.LightGBM)}　XGBoost {pct(z.XGBoost)}')
    st.markdown('**歷史訊號表現**')
    stats(t[t.code==code])
elif page==pages[2]:
    st.subheader('策略回測')
    st.caption(f'訊號日次一筆日線開盤進場，以開盤價判斷跳空。同日觸及兩價先計停損，到期收盤出場，來回扣 {fee:g}%。')
    period=st.date_input('訊號日區間',(d.date.min().date(),last.date()),min_value=d.date.min().date(),max_value=last.date())
    if len(period)!=2: st.stop()
    a=t[t.date.dt.date.between(*period)].sort_values('date',ascending=False)
    total=int(d.loc[d.date.dt.date.between(*period),'符合'].sum())
    st.write(f'訊號 {total} 筆　·　待出場或待進場 {total-len(a)} 筆')
    stats(a)
    st.caption('各筆獨立計算，可重疊持有。區間只限制訊號日期，出場可晚於區間終點。')
    if len(a):
        st.bar_chart(a.groupby(a.date.dt.strftime('%Y-%m'))['淨報酬'].mean().mul(100).rename('平均報酬 %'))
        st.dataframe(a[['code','date','原因','淨報酬','進場日','出場日','進場價','出場價']],hide_index=True)
        export(a,'backtest')
else:
    st.subheader('模型績效驗證')
    st.caption(f'按日期切分 70% / 30% · 僅使用 {split:%Y/%m/%d} 前已出場的 {n} 筆訓練。目標為扣成本後獲利。')
    pending=int(d.loc[d.date>=split,'符合'].sum())-len(test)
    st.write(f'樣本外已出場 {len(test)} 筆　·　待結果 {pending} 筆')
    stats(test)
    if test.模型分數.count():
        cut=st.slider('分類門檻 (%)',0,100,50,5)/100
        y=test.淨報酬>0
        for key in ['模型分數','LightGBM','XGBoost']:
            pred=test[key]>=cut
            with st.container(border=True):
                st.markdown('**'+('雙模型平均' if key=='模型分數' else key)+'**')
                st.write(f'全樣本準確率 {pct((pred==y).mean())}　·　Brier {((test[key]-y.astype(float))**2).mean():.3f}')
                st.caption(f'達門檻 {pred.sum()} 筆　勝率 {pct(y[pred].mean())}　均報酬 {pct(test.loc[pred,"淨報酬"].mean())}')
        st.caption('Brier 為分數與實際 0/1 結果的均方誤差，越低越好。門檻僅供比較，不影響選股。反覆調參會高估樣本外表現。')
    else: st.info('樣本外資料不足，或訓練未滿 60 筆及兩種結果。')
    if len(test): export(test,'validation')
