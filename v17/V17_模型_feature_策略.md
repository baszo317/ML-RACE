# v17 使用說明：模型、feature 表、0/1 策略

這份文件說明每天上傳用的 v17：用了哪些模型、哪 59 個 feature、怎麼決定 0/1。研究過程的細節（Stage 1 / Stage 2、各種變體的結果）在 `README_v17.md`。

## 1. 一句話

用 59 個 feature（比賽資料、以前版本的 feature、race ver 爬的外部資料，以及它們的概念組合），訓練一個 LightGBM（LGB_DEEP），預測每支股票今天「收盤 > 開盤」的幅度會不會贏過 100 支的平均。每天在 Top50 裡挑分數最高的 25 支猜 1，碰到除權息前後的改成 0，其他猜 0。

## 2. 模型

### 2.1 每天用的模型（預設：LGB_DEEP）

| 項目 | 設定 |
|---|---|
| 演算法 | LightGBM binary classification |
| 參數 | `learning_rate 0.02`、`num_leaves 63`、`min_data_in_leaf 200`、`feature_fraction 0.8`、`bagging_fraction 0.8`、`bagging_freq 1`、`lambda_l2 1.0`、`seed 17` |
| 樹的數目 | 用訓練資料最後 120 天做 early stopping（最多 1000、patience 100），再用全部資料以這個數目重訓 |
| label | `y_resid` = 今天的盤中報酬（close / open − 1）有沒有贏過當天 100 支的平均 |
| 樣本權重 | min(\|e\|, 5%)，e = 個股盤中報酬 − 當天 100 支平均（報酬越大的 row，猜對、猜錯影響 AR 越多）|
| 訓練資料 | 2020-03-02 到最後一個有答案的交易日（擴張窗），100 支股票 |
| 重訓 | 最後一次訓練之後又多了 20 個有答案的交易日（約一個月）就自動重訓；`daily_v17.bat retrain` 可以馬上重訓 |
| 分數 | 預測機率在當天 100 支裡的排名 |

### 2.2 備用模型（`daily_v17.bat g`：ext G）

- 分數 G = 0.235 × 排名(LR) + 0.765 × 排名(LGB)。
- LR：logistic regression，L2、C = 1；feature 先截在訓練期的 1% / 99%，再標準化。
- LGB：和 LGB_DEEP 相同，但 `num_leaves 15`、`min_data_in_leaf 500`。
- 權重：用 2022–2025 的樣本外預測做 NNLS stacking（權重 ≥ 0）學出來，事先固定。RF 和 L2-Boosting 也試過，權重是 0。

### 2.3 為什麼是 LGB_DEEP

race ver 的驗證標準：Top25 + 除權息，不對沖，Newey-West t（5 個 lag），單位 bp/日。

| 方法 | D（2022–2024）| V（2025-01-02..2026-11-09，447 天）| V − race C.LU（t）| V − ext G（t）|
|---|---|---|---|---|
| **LGB_DEEP（每天用）** | 16.01 | **19.61** | +3.45（2.14）| +1.60（1.73）|
| ext G（備用）| 15.46（2023–24）| 18.01 | +1.85（1.25）| |
| NNLS 7 個 base model | 15.33（2023–24）| 18.36 | +2.20（1.37）| +0.35（0.50）|
| race C.LU（race ver）| 15.10 | 16.16 | | |

注意：LGB_DEEP 是看過 V 期結果之後才選的。V 期已經比過很多個方法，所以它的 t 會高估（selection bias，見 `README_v17.md` 4.11）。要確認它真的比較好，只能看 2026-11-10 以後的新資料。

## 3. Feature（59 個）

### 3.1 怎麼選出來的

1. **候選 581 個**，分成五類：
   - 以前版本的 feature（v1 B 組、v5 XR / CAL / MKT_EXTRA、v9 NEW / XRN / NIGHT / SIG、v10 Alpha158）共 278 個；
   - 概念組合 45 個，加上它們的排名；
   - race ver 的 C 組 169 個，其中 40 個是爬來的外部資料；
   - 外部資料組合 23 個，加上排名；
   - 排除 `mkt_r`，因為它是當天的答案。
2. **Stage 1**：Random Forest importance 要贏過打亂的 shadow feature（第 95 百分位），3 輪裡至少 2 輪通過，然後去掉 |Spearman| > 0.95 的重複 feature，剩 316 個。
3. **Stage 2**：在 2024 年做 permutation importance，用「天」當 cluster 算 t，t > 2 才留。|rho| > 0.7 的一群用 grouped permutation，每群留一個代表。最後剩 59 個。

### 3.2 時間規則（不偷看未來）

row D（預測 D 日）只用 D 日 09:00 前拿得到的資料：

- 比賽資料：到 D−1 收盤。
- 美股、ADR、美國產業 ETF：D 以前最後一個美國收盤（台北 05:00）。
- 台指期夜盤：D−1 15:00 到 D 05:00。
- FinMind 融資融券、借券、當沖：D−1 收盤後約 21:30 公布。
- 59 個裡沒有日經、KOSPI 開盤。

### 3.3 Feature 表

t 和「正的天數比例」是 Stage 2 在 2024 年的 permutation 結果：把這個 feature 打亂後，每天 loss 增加多少的 t 值，以及增加的天數比例。

前綴：
- `xr_`：當天 100 支裡的百分位排名 − 0.5；
- `cx_`：比賽資料 feature 的概念組合；
- `kx_`：外部資料的組合；
- `C__`：race ver 的 C 組；
- `a158_`：Qlib Alpha158。

| # | feature | 組別 | 意義 | t | 正的天數比例 |
|---|---|---|---|---|---|
| 1 | `xr_cx_gb60_d_absr` | COMBO（概念組合） | 60 日平均跳空 / 60 日平均 |報酬|，當天排名 | 1.49 | 0.51 |
| 2 | `xr_cx_ib250_m_gb250` | COMBO（概念組合） | 250 日平均盤中報酬 − 250 日平均跳空，當天排名 | 1.87 | 0.52 |
| 3 | `C__K_adr_prem_chg_1` | C（race ver 爬取） | 台積電 ADR 溢價（相對台股收盤，換成台幣）的一日變化，美國收盤後 | 2.88 | 0.56 |
| 4 | `C__sector_ret_1` | C（race ver 爬取） | 個股對應的美國產業 ETF（XLK、SOXX、XLF…）前一日報酬 | 2.15 | 0.53 |
| 5 | `xr_cx_ib60_m_gb60` | COMBO（概念組合） | 60 日平均盤中報酬 − 60 日平均跳空，當天排名 | 2.18 | 0.54 |
| 6 | `C__margin_util` | C（race ver 爬取） | 融資餘額 / 融資限額（融資使用率），D−1 收盤後公布 | 2.22 | 0.57 |
| 7 | `absr_60` | SIG | 過去 60 天 |報酬| 的平均（截 5%），個股波動度 | 1.56 | 0.50 |
| 8 | `kx_adr_prem_chg_x_beta` | EXT_COMBO（外部資料組合） | 台積電 ADR 溢價變化 × 個股對美股的 beta | 3.05 | 0.55 |
| 9 | `kx_sector_x_beta` | EXT_COMBO（外部資料組合） | 美國產業 ETF 報酬 × 個股對美股的 beta | 2.49 | 0.56 |
| 10 | `trust_net` | B（比賽資料基本） | 投信買賣超股數（前一天） | 3.37 | 0.59 |
| 11 | `xr_trust_net` | XR（當天排名） | 投信買賣超的當天排名 | 2.33 | 0.57 |
| 12 | `cx_ib20_m_gb20` | COMBO（概念組合） | 20 日平均盤中報酬 − 20 日平均跳空（盤中比隔夜多多少） | 2.61 | 0.54 |
| 13 | `us_gspc_ret1_lag1` | B（比賽資料基本） | S&P 500 前一個美國交易日的報酬（台北 05:00 前收盤） | 2.07 | 0.51 |
| 14 | `xr_cx_ib20_m_gb20` | COMBO（概念組合） | 上一個的當天排名 | 2.86 | 0.56 |
| 15 | `xr_cx_rv_x_night` | COMBO（概念組合） | 殘差波動度 × 台指期夜盤報酬，當天排名 | 2.25 | 0.52 |
| 16 | `C__gap_mean_5` | C（race ver 計算） | 過去 5 天平均開盤跳空 | 2.20 | 0.55 |
| 17 | `cx_trust_m_foreign` | COMBO（概念組合） | 投信買賣超 − 外資買賣超 | 1.61 | 0.55 |
| 18 | `xr_cx_trust_m_foreign` | COMBO（概念組合） | 上一個的當天排名 | 2.10 | 0.55 |
| 19 | `a158_QTLD5` | Alpha158 | Alpha158：過去 5 天收盤價 20% 分位數 / 今天收盤 | 1.28 | 0.56 |
| 20 | `xr_kx_adr_prem_chg_x_beta` | EXT_COMBO（外部資料組合） | 上一個的當天排名 | 3.67 | 0.54 |
| 21 | `xr_cx_ib250_d_absr` | COMBO（概念組合） | 250 日平均盤中報酬 / 60 日平均 |報酬|，當天排名 | 2.19 | 0.61 |
| 22 | `gap` | B（比賽資料基本） | 前一天的開盤跳空 log(open / 前前天 close) | 3.21 | 0.59 |
| 23 | `xr_kx_dt_rel_x_ret1` | EXT_COMBO（外部資料組合） | 上一個的當天排名 | 0.28 | 0.52 |
| 24 | `range` | B（比賽資料基本） | 前一天的振幅 (high − low) / close | 2.13 | 0.52 |
| 25 | `xr_range` | XR（當天排名） | 前一天振幅的當天排名 | 2.05 | 0.50 |
| 26 | `a158_STD30` | Alpha158 | Alpha158：過去 30 天收盤價標準差 / 收盤 | 3.26 | 0.57 |
| 27 | `mkt_intra_5` | B（比賽資料基本） | 100 支平均盤中報酬的過去 5 日平均（大盤盤中動能） | 1.81 | 0.54 |
| 28 | `a158_MIN5` | Alpha158 | Alpha158：過去 5 天最低價 / 收盤 | 2.06 | 0.56 |
| 29 | `cx_ib60_d_absr` | COMBO（概念組合） | 60 日平均盤中報酬 / 60 日平均 |報酬|（風險調整） | 2.34 | 0.60 |
| 30 | `xr_intra_bias_60` | XR（當天排名） | 過去 60 天平均盤中報酬（close/open − 1）的當天排名 | 2.48 | 0.58 |
| 31 | `C__dself_net` | C（race ver 計算） | 自營商（自行買賣）買賣超 / 成交量 | 3.80 | 0.61 |
| 32 | `sector_intra_prev` | B（比賽資料基本） | 同產業組前一天的平均盤中報酬 | 2.09 | 0.58 |
| 33 | `xr_dealer_self_net` | XR（當天排名） | 自營商（自行買賣）買賣超的當天排名 | 2.69 | 0.61 |
| 34 | `kx_dt_rel_x_ret1` | EXT_COMBO（外部資料組合） | 當沖比率（相對 20 日平均）× 前一天報酬 | 2.29 | 0.55 |
| 35 | `a158_RESI10` | Alpha158 | Alpha158：過去 10 天收盤價對時間做線性回歸的殘差 / 收盤 | 2.06 | 0.51 |
| 36 | `C__intra_sharpe_20` | C（race ver 計算） | 過去 20 天盤中報酬平均 / 標準差 | 3.95 | 0.60 |
| 37 | `C__rank_sbl_sell_vol` | C（race ver 爬取） | 借券賣出量 / 成交量 的當天排名（D−1） | 4.68 | 0.63 |
| 38 | `group` | B（比賽資料基本） | 產業組代碼（金融、半導體、電子、傳產…） | 2.33 | 0.52 |
| 39 | `xr_dow_bias_e` | XRN | 同一個星期幾的過去平均殘差盤中報酬（dow_bias_e）的當天排名 | 2.08 | 0.54 |
| 40 | `kx_sbl_sell_p_short` | EXT_COMBO（外部資料組合） | 借券賣出量 / 成交量 + 融券餘額變化 / 成交量（放空壓力合計） | 4.48 | 0.61 |
| 41 | `C__std_5` | C（race ver 計算） | 過去 5 天收盤報酬的標準差 | 3.09 | 0.59 |
| 42 | `is_fin` | B（比賽資料基本） | 是否為金融股 | 2.21 | 0.50 |
| 43 | `a158_RESI20` | Alpha158 | Alpha158：同上，20 天 | 2.32 | 0.58 |
| 44 | `xr_kx_dt_imb_x_intra` | EXT_COMBO（外部資料組合） | 當沖買賣不平衡 × 前一天盤中報酬，當天排名 | 2.22 | 0.55 |
| 45 | `cx_gb20_m_gb60` | COMBO（概念組合） | 20 日平均跳空 − 60 日平均跳空（跳空偏向在變強或變弱） | 2.27 | 0.57 |
| 46 | `xr_cx_foreign_acc` | COMBO（概念組合） | 上一個的當天排名 | 1.66 | 0.55 |
| 47 | `a158_RESI30` | Alpha158 | Alpha158：同上，30 天 | 2.38 | 0.59 |
| 48 | `cx_foreign_acc` | COMBO（概念組合） | 外資買賣超 − 外資 5 日買賣超（外資加速） | 2.73 | 0.57 |
| 49 | `C__sbl_chg_vol` | C（race ver 爬取） | 借券賣出餘額變化 / 成交量（D−1） | 1.78 | 0.57 |
| 50 | `xr_trust_net_5d` | XR（當天排名） | 投信 5 日買賣超的當天排名 | 2.42 | 0.54 |
| 51 | `a158_MAX10` | Alpha158 | Alpha158：過去 10 天最高價 / 收盤 | 2.46 | 0.54 |
| 52 | `kx_inst_m_margin` | EXT_COMBO（外部資料組合） | 三大法人買賣超 − 融資變化（法人 vs 散戶） | 3.23 | 0.61 |
| 53 | `xr_kx_short_all_chg` | EXT_COMBO（外部資料組合） | 融券 + 借券餘額變化（總放空變化）的當天排名 | 2.64 | 0.57 |
| 54 | `a158_CORD10` | Alpha158 | Alpha158：過去 10 天價格變化率和成交量變化率的相關係數 | 2.39 | 0.57 |
| 55 | `C__dself_net_20` | C（race ver 計算） | 自營商 20 日買賣超合計 / 20 日成交量 | 3.02 | 0.57 |
| 56 | `C__daytrade_imb` | C（race ver 爬取） | 當沖買進金額與賣出金額的差 / 總和（D−1） | 2.97 | 0.57 |
| 57 | `C__margin_chg_vol` | C（race ver 爬取） | 融資餘額變化 / 成交量（D−1） | 1.82 | 0.56 |
| 58 | `C__short_chg5` | C（race ver 爬取） | 融券餘額 5 日變化 / 5 日成交量（D−1） | 2.34 | 0.57 |
| 59 | `kx_margin_m_short` | EXT_COMBO（外部資料組合） | 融資變化 − 融券變化 | 2.32 | 0.58 |

各組數目：COMBO 13、EXT_COMBO 10、C（爬取）8、B 8、Alpha158 8、XR 5、C（計算）5、SIG 1、XRN 1。

## 4. 0/1 策略

每天（要預測的那天 = 比賽資料最後一天的 -1 placeholder）：

1. 用模型算 100 支的分數。
2. **只看 Top50**（`sample_submission.csv` 的 50 支），依分數由高到低排序；同分用股票代號由小到大。
3. **前 25 名猜 1**，其餘 25 支猜 0。
4. **除權息規則**：除權息當天、前一天、後一天、後兩天的股票，一律改成 0（跳空和填息會讓盤中報酬失真）。除權息日期來自 `v5\fetch_exdiv.py` 的表；隔天除權息的股票用官方行事曆找下一個交易日。
5. 不做 beta 對沖，也不看大盤方向。每天固定猜 25 支（扣掉除權息），等於賭「選股」而不是賭「大盤漲跌」。

為什麼是這個規則（`README_v17.md` 4.10）：
- 29 個規則（Top-K、K = 15..35、score > 0、beta 對沖 λ、夜盤調整、月初多猜、除權息天數）在 D 期選、在 V 期確認。
- Top25 + 4 天除權息在 D 期和最好的規則差距不顯著，而且和 race ver 相同。
- K 離 25 越遠越差；對沖（λ < 1）會降低平均 AR。

檢查（不通過就不寫上傳檔）：
- 沒有 placeholder 日；
- 要預測的日子不是下一個交易日；
- Top50 的 feature 缺值超過 20%；
- 不是 50 支；
- 1 的數目不在 15–25。

外部資料沒更新、某個 feature 今天整欄缺值，只會出 WARN。

## 5. 每天怎麼用

1. 早上 08:01 以後，從課程網站下載當天的 zip。
2. 雙擊 `v17\daily_v17.bat`。它會依序跑：
   - `transformer\update_data.py`；
   - 除權息表、台指期夜盤；
   - `race ver\race_live\fetch_live.py --yahoo` 和 `--finmind --stale`；
   - `daily_v17.py predict`。
3. 上傳 `v17\out\submission_v17_deep_MMDD.csv`。`report_v17_deep_MMDD.txt` 有 Top50 排名和檢查結果。

選項（可以一次給兩個）：

| 選項 | 作用 |
|---|---|
| `nofetch` | 早上已經跑過 race ver 的 `race_daily.bat`：不更新資料，只預測 |
| `g` | 改用 ext G，輸出 `submission_v17_g_MMDD.csv` |
| `accept` | `update_data.py` 的 CHECK THESE 確認是誤報時用 |
| `force` | FATAL 確認是誤報時，仍然寫出上傳檔 |
| `retrain` | 馬上重訓 |

前置條件：
- Python 套件：numpy、pandas、scipy、scikit-learn、lightgbm、pyarrow（bat 缺了會自動裝）。
- 環境變數 `FINMIND_TOKEN`：和 race ver 用同一個，不要寫進程式或 repo。
- `race ver\race_live\ext`：race ver 至少跑過一次。

## 6. 和 backtest 一致嗎

`python daily_v17.py check`，結果在 `results\ext\live_check_deep.txt`：

- 每天的程式算出的 59 個 feature，在 2026-01..11-09 和研究用的表完全相同。
- 用相同的訓練資料時，LGB_DEEP 的機率和 walk-forward 的樣本外預測相同（差 < 2e-8）。204 天的 0/1 決策 100% 相同，AR 都是 27.24 bp/日。
- 2026-11-10 以後，研究用的表沒有 C 組資料，每天的程式有，所以兩者不同。

## 7. 檔案

| 檔案 | 內容 |
|---|---|
| `daily_v17.bat`、`daily_v17.py` | 每天上傳 |
| `results/ext/selected_features.json` | 59 個 feature |
| `results/ext/stack_weights.csv` | ext G 的權重 |
| `results/ext/stage2_perm.csv` | Stage 2 的 permutation 結果（上表的 t）|
| `results/ext/ext_more_eval.txt` | LGB_DEEP 和其他模型的比較 |
| `step1`..`step10`、`run_v17.bat` | 研究流程（`README_v17.md`）|
| `out/test_1203/` | 2026-12-03 的測試輸出（deep 和 g）|

repo 裡沒有比賽資料、爬下來的資料、cache 和模型檔。第一次在新電腦上跑時，模型會自動訓練，約 10 秒。
