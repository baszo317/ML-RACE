# ML-competition：M2～M5 的特徵程式

Machine Learning, Fall 2026 期末專題（Financial Prediction），青黏球王隊。

這個 repo 只放期末報告 M2～M5 的特徵程式和說明。題目是每個交易日 09:00 前，預測 50 檔台股當天收盤會不會高於開盤。

- 模型訓練和評估的程式，以及 B1～B3、M1 的特徵程式，在 [Quantitative-Finance-ML-Intraday-Prediction](https://github.com/appppple0701/Quantitative-Finance-ML-Intraday-Prediction)。
- `main` 和 `V19` 兩個分支的內容一樣，報告 §8.1 連到的是 `V19`。
- 競賽資料受保密協定限制，沒有放上來，所以不能直接執行，見下面的「沒有放上來的」。

## 每個方法用哪些特徵

| 方法 | 模型 | 特徵集合 |
|---|---|---|
| M2 | LightGBM | `v5re_169` |
| M3 | LightGBM | `sel_59` |
| M4 | LightGBM + GRU | `sel_59` |
| M5 | LightGBM × 2、GRU × 2 | 兩種模型都是一個用 `sel_59`，一個用 `sel_69` |
| M5 | Kernel ridge | `sel_69`，訓練時另外加上 287 檔股票，以及 2015～2019 年的資料 |

特徵進模型以前的處理：

- **LightGBM**：直接用原始值。
- **GRU**：看每檔股票最近 20 個交易日。先把每個特徵換成標準化的分數，缺值補 0，產業組 `group` 拆成 4 個「是或否」的欄位。
- **Kernel ridge**：同樣換成標準化的分數；訓練時每天減掉當天所有股票的平均。

## 什麼時候知道

每一列是某一天（D）的一檔股票，只放 D 日 09:00 前已經公布的資料。

| 資料 | 用到哪一天 |
|---|---|
| 個股的價量、技術指標、三大法人、融資融券、借券、當沖、本益比、收盤委託、個股期貨 | D 的前一個交易日 |
| 台指期夜盤 | D 當天 05:00 收盤的那一盤 |
| 美國的 ADR、費半、產業 ETF、匯率、美債 | D 以前最後一個收盤，通常是昨晚 |
| 競賽檔案裡的美股指數 | 67 個基本特徵用昨晚的收盤（名稱有 `_lag1` 的是前兩晚）；`v5re_169` 裡的往後移一列，是前兩晚的收盤 |
| 日經、KOSPI 和日韓個股 | D 當天 08:00（台北）的開盤，以及前一天的收盤 |
| 除權息日、交易日曆 | 事先公告 |

`v22` 的 `build(cut)` 可以檢查有沒有偷看未來：把 `cut` 那天以後的資料刪掉重算，那一天的特徵要和原本一樣。

## 特徵怎麼來的

**第一步：581 個候選**（`v17/build_features.py`）

| 來源 | 個數 | 內容 |
|---|---|---|
| 競賽資料的基本特徵 | 67 | 盤中報酬和開盤跳空、量價、技術指標、三大法人、外資持股、美股和台股指數、台指期未平倉 |
| 盤前資訊 | 25 | 台指期夜盤、台股 ADR 的漲跌和溢價、費半、美國產業 ETF、匯率、美債、美元、日經和韓股的開盤 |
| 籌碼 | 17 | 融資融券、借券賣出、當沖 |
| 量化交易常用的特徵 | 303 | Alpha158 的 158 個，以及動能、波動、均線乖離、52 週高點、法人連續買賣、日曆 |
| 排名和組合 | 169 | 換成當天在 100 檔裡的排名，或把相關的特徵加減乘除 |
| **合計** | **581** | |

**第二步：選出 59 個，就是 `sel_59`**。只用 2024 年底以前的資料。

1. Random Forest 初篩，581 → 425（`v17/step2_rf_screen.py`）：把每個特徵複製一份並打亂。打亂的版本和答案無關，它的重要性只是運氣，真的特徵要贏過它才留下。
2. 去掉重複的，425 → 316（同一個檔案）：兩個特徵的相關超過 0.95 時，只留比較重要的那個。
3. Permutation test，316 → 59（`v17/step3_permutation.py`）：在模型沒看過的 2024 年把一個特徵打亂，預測明顯變差才留下。很像的特徵會整群一起打亂再測一次，留一個代表。

**第三步：再加 10 個新特徵，就是 `sel_69`**（`v22/`）。新的候選剛好也是 59 個，都是前面 581 個沒有的資訊。逐一檢查時 19 個通過，再比較幾種組合在 2022～2024 年的表現，留下 10 個。

## `v5re_169`（M2）

129 個來自競賽資料、台指期夜盤和日曆，40 個來自外部公開資料。

| 類別 | 個數 | 內容 |
|---|---|---|
| 價量與技術 | 50 | K 棒形狀、動能、波動、成交量、技術指標、過去的盤中報酬和跳空 |
| 籌碼 | 36 | 三大法人、外資持股、融資融券、借券、當沖 |
| 市場與盤前 | 54 | 美股、台股和韓股指數、VIX、台指期未平倉、夜盤、ADR、費半、產業 ETF、匯率、美債、日韓開盤 |
| 排名與產業 | 19 | 13 個動能特徵在 100 檔裡的排名；前 50 檔的平均漲跌、上漲比例和外資買賣超，以及個股和平均的差 |
| 日曆 | 10 | 星期、月份、日期、距上個交易日幾天、台指期結算日、月初、月底和季底 |

名單在 `race ver/race_std/cache/features.json`，每個特徵的意思在[報告 repo 的特徵說明](https://github.com/appppple0701/Quantitative-Finance-ML-Intraday-Prediction/blob/main/docs/%E7%89%B9%E5%BE%B5.md)。

## `sel_59`（M3、M4、M5）

名稱的讀法：`xr_` 開頭是當天在 100 檔裡的排名；`cx_`、`kx_` 是把兩個相關的特徵組合起來；`C__` 開頭來自 `v5re_169`；`a158_` 來自 Microsoft Qlib 的 Alpha158。

**開盤跳空和盤中走勢（12 個）**

| 特徵 | 意思 |
|---|---|
| `gap` | 昨天開盤比前一天收盤高或低多少 |
| `C__gap_mean_5` | 過去 5 天開盤跳空的平均 |
| `xr_intra_bias_60` | 過去 60 天平均盤中漲跌（收盤比開盤）的排名 |
| `C__intra_sharpe_20` | 過去 20 天盤中漲跌的平均，除以它的起伏大小 |
| `cx_gb20_m_gb60` | 最近 20 天的平均跳空減 60 天的，跳空在變強還是變弱 |
| `cx_ib20_m_gb20` | 最近 20 天，盤中漲跌比開盤跳空多多少 |
| `xr_cx_ib20_m_gb20` | 上一個的排名 |
| `xr_cx_ib60_m_gb60` | 同上，看 60 天，排名 |
| `xr_cx_ib250_m_gb250` | 同上，看 250 天，排名 |
| `xr_cx_gb60_d_absr` | 60 天平均跳空，除以這檔股票平常的波動，排名 |
| `cx_ib60_d_absr` | 60 天平均盤中漲跌，除以平常的波動 |
| `xr_cx_ib250_d_absr` | 250 天平均盤中漲跌，除以平常的波動，排名 |

**法人買賣超（10 個）**

| 特徵 | 意思 |
|---|---|
| `trust_net` | 投信昨天的買賣超，除以 20 天平均成交量 |
| `xr_trust_net` | 上一個的排名 |
| `xr_trust_net_5d` | 投信 5 天平均買賣超的排名 |
| `cx_trust_m_foreign` | 投信減外資的買賣超，兩邊看法不同的地方 |
| `xr_cx_trust_m_foreign` | 上一個的排名 |
| `cx_foreign_acc` | 外資昨天的買賣超減 5 天平均，是不是在加速買或賣 |
| `xr_cx_foreign_acc` | 上一個的排名 |
| `xr_dealer_self_net` | 自營商（自行買賣）買賣超的排名 |
| `C__dself_net` | 自營商（自行買賣）買賣超占當天成交量多少 |
| `C__dself_net_20` | 同上，看 20 天 |

**融資融券和借券（9 個）**

| 特徵 | 意思 |
|---|---|
| `C__margin_util` | 融資餘額用掉融資上限的多少 |
| `C__margin_chg_vol` | 融資餘額的變化占成交量多少 |
| `C__short_chg5` | 融券餘額 5 天的變化占 5 天成交量多少 |
| `C__sbl_chg_vol` | 借券賣出餘額的變化占成交量多少 |
| `C__rank_sbl_sell_vol` | 借券賣出量占成交量多少，排名 |
| `kx_sbl_sell_p_short` | 借券賣出加融券增加，合起來的放空壓力 |
| `kx_inst_m_margin` | 三大法人買賣超減融資變化，法人和散戶是不是反方向 |
| `kx_margin_m_short` | 融資變化減融券變化 |
| `xr_kx_short_all_chg` | 融券和借券合起來的放空變化，排名 |

**價格位置，Alpha158（7 個）**

| 特徵 | 意思 |
|---|---|
| `a158_MIN5` | 過去 5 天最低價和最近收盤的比 |
| `a158_MAX10` | 過去 10 天最高價和最近收盤的比 |
| `a158_QTLD5` | 過去 5 天偏低的價位（20% 分位數）和最近收盤的比 |
| `a158_RESI10` | 過去 10 天的收盤價畫一條趨勢線，最近收盤偏離這條線多少 |
| `a158_RESI20` | 同上，20 天 |
| `a158_RESI30` | 同上，30 天 |
| `a158_CORD10` | 過去 10 天價格的變化和成交量的變化是不是同方向 |

**盤前資訊（7 個）**

| 特徵 | 意思 |
|---|---|
| `C__K_adr_prem_chg_1` | 台積電 ADR 比台股貴多少，昨晚變了多少 |
| `kx_adr_prem_chg_x_beta` | 上一個，乘上這檔股票跟美股連動的程度 |
| `xr_kx_adr_prem_chg_x_beta` | 上一個的排名 |
| `C__sector_ret_1` | 這檔股票對應的美國產業 ETF（例如半導體、金融）昨晚的漲跌 |
| `kx_sector_x_beta` | 上一個，乘上這檔股票跟美股連動的程度 |
| `us_gspc_ret1_lag1` | S&P 500 前兩晚的漲跌 |
| `xr_cx_rv_x_night` | 台指期夜盤的漲跌，乘上這檔股票自己的波動，排名 |

**波動（5 個）**

| 特徵 | 意思 |
|---|---|
| `absr_60` | 過去 60 天每天盤中漲跌幅的平均大小，不分漲跌 |
| `range` | 昨天的振幅：最高價和最低價差多少 |
| `xr_range` | 上一個的排名 |
| `a158_STD30` | 過去 30 天收盤價的起伏 |
| `C__std_5` | 過去 5 天每天漲跌的起伏 |

**當沖（4 個）**

| 特徵 | 意思 |
|---|---|
| `C__daytrade_imb` | 昨天當沖買進和賣出的金額差多少 |
| `xr_kx_dt_imb_x_intra` | 上一個，乘上昨天盤中的漲跌，排名 |
| `kx_dt_rel_x_ret1` | 當沖比平常（20 天）多多少，乘上昨天的漲跌 |
| `xr_kx_dt_rel_x_ret1` | 上一個的排名 |

**大盤、產業、星期（5 個）**

| 特徵 | 意思 |
|---|---|
| `mkt_intra_5` | 100 檔股票過去 5 天平均的盤中漲跌 |
| `sector_intra_prev` | 同產業的股票昨天平均的盤中漲跌 |
| `group` | 產業組：金融、半導體、電子、傳產和其他 |
| `is_fin` | 是不是金融股 |
| `xr_dow_bias_e` | 這檔股票過去在同一個星期幾，盤中平均比其他股票多漲多少，排名 |

## `sel_69` 多的 10 個（M5）

| 類別 | 特徵 | 意思 |
|---|---|---|
| 個股期貨 | `basis` | 昨天 13:45 的個股期貨比 13:30 的現貨收盤價高多少，等於現貨收盤後 15 分鐘的新消息 |
| 個股期貨 | `basis_rel` | 上一個減自己過去 20 天的平均 |
| 收盤的委託 | `cl_side` | 昨天的收盤價等於買價還是賣價，收盤時哪一邊比較急 |
| 收盤的委託 | `cl_left` | 昨天收盤時還掛在收盤價、沒有成交的買單或賣單，占成交量多少 |
| 法人 | `inst_part` | 三大法人的成交占這檔股票成交量多少 |
| 公司評價 | `ep` | 本益比的倒數：每 1 元股價賺多少 |
| 公司評價 | `dy` | 殖利率 |
| 相似的日子 | `sim` | 把今天早上的市場狀態和過去 1000 個交易日比相似度，用相似度加權，平均這檔股票在那些日子盤中比其他股票多漲多少 |
| 相似的日子 | `sim_us` | 同上，只用美股和日韓開盤比相似度 |
| 相似的日子 | `sim_tw` | 同上，只用昨天台股的盤中走勢和外資比相似度 |

Kernel ridge 的 287 檔額外股票沒有 `basis`、`basis_rel`，留缺值。它們的排名是放進當天 100 檔裡比的位置。

## 檔案

| 檔案 | 做什麼 |
|---|---|
| `transformer/comp_features.py` | 67 個基本特徵 |
| `v5/ens_lib.py`、`v5/features_extra.py` | 當天排名、日曆、除權息旗標 |
| `v9/features_v3.py`、`v9/rolling9.py` | 長天期的跳空和波動、台指期夜盤 |
| `v10/alpha158.py` | Alpha158 |
| `race ver/race_std/research/build_panel.py` | `v5re_169` |
| `v17/step6_combo_features.py`、`v17/step8_ext_features.py` | 組合特徵 |
| `v17/build_features.py` | 把上面全部接起來，產生 581 個候選 |
| `v17/step2_rf_screen.py`、`v17/step3_permutation.py` | 581 → 59；名單在 `v17/results/ext/` |
| `v17/common17.py` | 共用設定：路徑、選特徵用的期間 |
| `v18/data18.py` | GRU 和 kernel ridge 的輸入轉換 |
| `v22/raw22.py`、`v22/feat22.py`、`v22/feat22b.py`、`v22/feat22c.py`、`v22/v22sim.py` | 新特徵的候選 |
| `v22/build_sel69.py` | 59 + 10 個；10 個的名單在 `v22/sets.json` |
| `v7/ext_data.py`、`v7/panel_ext.py`、`v23/wide23.py`、`v23/hist23.py`、`v23/ext10.py` | Kernel ridge 的額外股票和 2015～2019 年；287 檔的代號在 `v23/ext_ids.csv` |
| `v5/fetch_exdiv.py`、`v7/fetch/`、`race ver/race_std/research/fetch_ext.py`、`v22/map22.py`、`v22/fetch22.py`、`v22/us22.py`、`v22/asia22.py`、`v22/exch22.py`、`v23/fetchx23.py`、`v23/fetchh23.py` | 下載公開資料 |

資料夾名稱是開發時的版本編號，和報告的 M2～M5 不是同一套。

## 執行順序

需要 Python 3.10 以上，以及 `numpy`、`pandas`、`pyarrow`、`scipy`、`scikit-learn`。從 FinMind 下載要先設環境變數 `FINMIND_TOKEN`（免費帳號）。

```
# 1. 夜盤、除權息、外部資料
python v7/fetch/fetch_night_session.py
python v5/fetch_exdiv.py --history 2026-08-01
python "race ver/race_std/research/fetch_ext.py"

# 2. 581 個候選，M2 用其中 C__ 開頭的 169 個
python v17/build_features.py

# 3. 選出 59 個（名單已經放好，可以跳過）
python v17/step2_rf_screen.py
python v17/step3_permutation.py

# 4. 10 個新特徵和 sel_69
python v22/map22.py
python v22/fetch22.py price inst per hold rev lend susp ssf
python v22/us22.py
python v22/asia22.py
python v22/exch22.py 2015-01-01 2026-12-24 mi otc
python v22/feat22.py
python v22/feat22c.py
python v22/build_sel69.py

# 5. Kernel ridge 的額外資料
python v23/fetchx23.py
python v23/fetchh23.py
python -B v23/wide23.py build
python -B v23/hist23.py build
python -B v23/ext10.py new
```

要自己準備的檔案：

| 位置 | 內容 |
|---|---|
| `data/market/`、`data/global/`、`data/info.json` | 競賽資料 |
| `data/ref/calendar.parquet` | 交易日，欄位 `date` |
| `data/ref/corporate_actions.parquet` | 除權息、減資、分割，從 FinMind 整理：`stock_id`、`date`、`f`（還原係數）、`ref_price`（參考價）、`source` |
| `data/ref/closures_manual.csv` | 臨時休市日（例如颱風），欄位 `date`、`reason` |
| `data/extra/finmind/` | 額外股票的 FinMind 資料，每檔一個 parquet：股價、外資持股、三大法人、融資融券、本益比、股票清單 |
| `data/extra/pit/price.parquet` | 額外股票的還原價：`stock_id`、`date`、`adj_open`、`adj_high`、`adj_low`、`adj_close` |
| `v23/ext/yh/`、`v23/ext/tx_night.parquet` | 2013 年起的 Yahoo 日線，和 2017 年 5 月起的台指期夜盤 |

## 沒有放上來的

競賽資料受保密協定限制，所以沒有放原始資料，也沒有放任何由它算出來的東西：特徵表、訓練好的模型、每檔股票的預測和成績。外部資料可以用上面的程式自己下載，也沒有放。

## 資料來源

- 台股籌碼、期貨、本益比：[FinMind](https://finmindtrade.com/)
- 收盤委託和除權息：[臺灣證券交易所](https://www.twse.com.tw/)、[證券櫃檯買賣中心](https://www.tpex.org.tw/)
- 美股、ADR、匯率、日韓股：[Yahoo Finance](https://finance.yahoo.com/)
- Alpha158 的定義：[Microsoft Qlib](https://github.com/microsoft/qlib)
