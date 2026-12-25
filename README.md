# 台股研究室
在 Linux x86-64、Python 3.12 測試。需有 libgomp。Windows 或 macOS 請將 requirements.txt 中的 xgboost-cpu 改為 xgboost。
解壓後在本目錄執行

    python -m pip install -r requirements.txt
    python check.py
    python -m streamlit run app.py

手機與電腦在同一可信任網路時，可透過 Streamlit 提供的 Network URL 開啟。不要向公網直接開放未做登入驗證的服務。
index.html 是獨立互動預覽，使用固定合成資料。python preview.py 可重新產生預覽，僅適用內建示例。

## 匯入
展開「行情資料與策略設定」下載 CSV 範例，替換成自己的日線後上傳。日期為 YYYY-MM-DD，code 為字串，open/high/low/close/volume 為正數。每檔每日一筆，需自行處理除權息與缺漏。未串接即時行情。當日範圍為檔案最新日期有資料的所有代號。停牌或缺漏會使持有日按個股實際資料列順延。

## 解讀
預設以收盤距 MA5 正負 2% 定義回測。訓練目標是隔日開盤進場後，依設定出場並扣成本的淨報酬是否大於零。特徵見 engine.py。最新評分以當日前已出場歷史重新訓練。驗證另按全體日期切分，前 70% 內出場才可訓練，後 30% 的所有策略訊號皆納入追蹤，未出場不計勝負。跨界未結清的訓練期訊號排除。模型至少需 60 筆且有兩種標籤。未保存每日預測快照，更新 CSV 會重算。歷史回測未模擬部位上限、無法成交或流動性，非帳戶報酬。若用現存股票建構歷史會有倖存者偏差。
