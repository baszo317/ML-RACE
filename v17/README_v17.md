# v17：從零開始的 feature selection 實驗版本

建立日期：2026-12-06。**只是研究，沒有改到 v9、v11、W0 每天跑的任何程式。**

## 0. 一句話結論

把以前所有版本做過的 278 個 feature 放在一起，先用 Random Forest 初篩（留 167 個），再用 2024 年的 permutation test 細篩（留 24 個），
用這 24 個 feature 建 4 個簡單模型，再用 stacking 合成。在完全沒看過的 2025-01 到 2026-10-22（437 天）測試期：

| 方法 | AR（bp/日） | 每日 sd | 和 W0 的差 | t |
|---|---|---|---|---|
| **v17 STACK**（stacking，對沖 λ 0.5） | **12.31** | 41.1 | −0.62 | −0.40 |
| v17 LGB（24 個 feature 的 LightGBM） | 12.04 | 39.7 | −0.89 | −0.59 |
| v17 LGB_ALL（全部 278 個，不篩選） | 11.34 | 38.7 | −1.59 | −1.13 |
| W0（目前上傳的 production） | 12.93 | 42.0 | | |
| v11 | 15.70 | 54.2 | | |

- 只用 24 個 feature、每年才重訓一次的簡單組合，就和 W0（約 50 個模型、111 個 feature、每天重訓）打平：差 −0.62 bp/日，t −0.40，統計上分不出來。
- feature selection 有一點幫助，但不顯著：同樣是 LightGBM，24 個比 278 個多 +0.70 bp/日（t 0.55）。
- stacking 比 4 個模型直接平均多 +0.91 bp/日（t 1.10），也不顯著。
- **v17 沒有贏過 production，所以不建議換掉 W0。** 它的價值是一套看得懂、每一步都能檢查的流程，還有一份「哪些 feature 真的有用」的清單（第 3 節）。

## 1. 要解決的問題

- 每天早上 9:00 前，預測 Top50 每支股票今天「收盤 > 開盤」（猜 1）或不是（猜 0）。
- 分數 AR = 50 支平均的 (2·pred − 1) × r，r = (收盤 − 開盤) / 開盤。猜 1 賺 r，猜 0 賺 −r。
- v17 和 W0 一樣只做「選股觀點」：label 是「這支股票今天的 r 贏過 100 支的平均嗎」（y_resid）。
  e = r − 當天 100 支 r 的平均。樣本權重 = min(|e|, 5%)，因為 |e| 越大，猜對猜錯對分數的影響越大。

## 2. 整個流程

```
step1  把以前所有 feature 放進同一張表（278 個）
         │
step2  Stage 1：Random Forest importance，和「影子 feature」比，至少 2/3 輪贏過才留下 → 202 個
         去掉彼此幾乎一樣的（|Spearman rho| > 0.95）→ 167 個
         │     只用 2020-03 .. 2023-12
         │
step3  Stage 2：permutation test，在 2024 年（模型沒看過）一次打亂一個 feature 或一群 feature，
         看預測有沒有變差，t > 2 才留下 → 24 個
         │     訓練 2020-03 .. 2023-12，驗證 2024
         │
step4  4 個簡單模型（LR、RF、LightGBM、L2-Boosting）→ stacking 合成
         walk-forward：預測 Y 年只用 Y 年以前的資料訓練
         2025-01 以後是真正的測試期（feature selection、stacking 權重都沒看過）
```

時間切分（全部寫在 `common17.py`，事先固定）：

| 期間 | 用途 |
|---|---|
| 2020-03-02 .. 2023-12-31 | feature selection 的訓練期（Stage 1、Stage 2 的模型） |
| 2024-01-01 .. 2024-12-31 | feature selection 的驗證期（Stage 2 的 permutation test、L2-Boosting 的步數） |
| 2022 .. 2024 | walk-forward 的樣本外預測，拿來學 stacking 權重。因為 feature 是用 2024 選的，這段不是完全乾淨，只供參考 |
| **2025-01-01 .. 2026-12-02** | **真正的測試期**。和 production 比的時候，只用到 W0 有紀錄的最後一天 2026-10-22 |

## 3. 每一步在做什麼

### 3.1 step1：把所有 feature 放在一起（278 個）

沿用以前版本的程式（只 import，不修改），所以 feature 的定義和時間規則都和 production 一樣：
row D 的 feature 只用 D 日 09:00 前拿得到的資料。

| 組 | 數量 | 內容 | 來源 |
|---|---|---|---|
| B | 67 | 價量、技術指標、三大法人、產業、昨天 100 支的狀況、台股韓股、外資台指期、美股 | `transformer\comp_features.py` |
| XR | 30 | B 組 30 個 feature 在當天 100 支裡的排名 | `v5\features_extra.py` |
| CAL | 7 | 星期一、星期五、長假前後、結算日、月初、月底 | 同上 |
| MKT_EXTRA | 2 | 100 支過去 20 天的平均盤中報酬、平均 \|r\| | 同上 |
| NEW / XRN | 5 / 5 | gap_bias_60、gap_bias_250、resid_vol_60、dow_bias_e、hi52 和它們的排名 | `v9\features_v3.py` |
| NIGHT | 2 | 台指期夜盤報酬、夜盤振幅 | `v9\rolling9.py` |
| SIG | 2 | 過去 60 天的 \|r\|、\|e\| 平均 | 同上 |
| Alpha158 | 158 | Qlib 的 Alpha158 | `v10\alpha158.py` |

- 不放的：`mkt_r`（當天 100 支的平均報酬，就是當天的答案，放進去等於作弊）、除權息旗標（是規則，不是 feature）。
- 不放 FinMind 的外部資料（融資融券等，在 10/22 的評估裡增益不顯著，而且只到 2026-05，不能每天更新）。

### 3.2 step2：Stage 1，Random Forest importance + 影子 feature

**Random Forest 是什麼**：很多棵決策樹，每棵樹只看一部分 row、每次切分只看一部分 feature，最後平均。
**impurity importance（MDI）**：一個 feature 在所有樹的所有切分裡，總共讓 label 變得多「純」。越常被拿來切、切得越好，importance 越高。

**問題**：importance 一定是正的，就算 feature 是純雜訊，也會拿到一點 importance（樹總是會在雜訊裡找到看起來有用的切法）。那多少才算「真的有用」？

**做法：影子 feature（shadow）**
1. 每個 feature 複製一份，把那一欄的 row 隨機打亂，叫影子。影子的分佈和原本一模一樣，但和 label 完全沒關係。
2. 278 個真 feature + 278 個影子一起訓練 Random Forest（300 棵、葉子至少 500 個樣本）。
3. 影子拿到的 importance = 純靠運氣能拿到多少。真 feature 要贏過影子 importance 的第 95 百分位，這一輪才及格。
4. 換不同的打亂重做 3 輪，至少 2 輪及格才留下。結果 278 → 202。
5. 去掉幾乎一樣的 feature：兩個 feature 的 Spearman 相關 |rho| > 0.95 就只留 importance 高的。202 → 167。

**為什麼這一步只是「初篩」**：MDI 是在**訓練資料**上算的，它量的是「模型有沒有用到」，不是「有沒有幫助預測未來」。
例如美股、台指期這些同一天 100 支都一樣的 feature（day-constant），樹可以用它們認出「這是哪一天」，再去記那一天的雜訊。
結果 32 個 day-constant feature 有 23 個通過 Stage 1，但下一步在 2024 年的驗證裡只剩 night_range 一個。

輸出：`results\stage1_rf.csv`、`results\stage1_selected.json`。

### 3.3 step3：Stage 2，permutation test（2024 驗證期）

**直觀**：如果一個 feature 真的有用，把它弄亂之後模型就會變笨。弄亂的方法是把驗證期那一欄的值隨機重排，其他欄不動，
模型也不重訓。比較打亂前後的預測誤差。

**做法**
1. 用 2020-03 .. 2023-12 和 Stage 1 的 167 個 feature 訓練一個 Random Forest。
2. 在 2024 年（模型沒看過）算每個 row 的加權 log-loss（權重 min(|e|, 5%)）。
3. 打亂一個 feature，重算 log-loss；重複 5 次取平均。得到每一天的「loss 增加量」d_t（當天 100 支的平均）。
4. 檢定：t = mean(d_t) / sd(d_t) × √(天數)，2024 年共 242 天。t > 2 才留下。
5. **群組打亂**：gap_bias_20 / 60 / 250 這種很像的 feature，只打亂其中一個時，模型還能從另外幾個拿到同樣的資訊，
   所以每一個單獨看都「沒用」，整組其實有用。因此先把 |rho| > 0.7 的 feature 分成同一群（hierarchical clustering，共 72 群），
   整群用同一個隨機排列一起打亂。群組 t > 2 的話，留下那一群裡 Stage 1 importance 最高的一個當代表。
6. 最後 = 單獨顯著的 22 個 ∪ 顯著群組的代表 → 24 個。

**為什麼把「一天」當一個觀測值，而不是每個 row**
- 直觀：同一天 100 支股票的誤差彼此相關（例如那天大盤大漲，很多股票一起猜錯），所以 24,196 個 row 的資訊量遠少於 24,196 個獨立樣本。
  把同一天的平均成一個數字，天和天之間就接近獨立，t 值才不會被灌水。
- 詳細：設 row (t, i) 的 loss 增加量為 x_{ti} = μ + a_t + ε_{ti}，a_t 是當天共同的部分（變異 σ_a²），ε 是個股部分（變異 σ_ε²），
  不同天之間獨立。全部 row 的平均 x̄ 的變異 = (σ_a² + σ_ε²/N) / T（N = 100 支、T = 天數）。
  如果把 NT 個 row 當獨立樣本，會用 (σ_a² + σ_ε²) / (NT) 當變異，當 σ_a² 不是 0 時，這個數字比真的小了約
  (σ_a² + σ_ε²/N) / ((σ_a² + σ_ε²)/N) 倍，t 值被放大。逐日平均 d_t = μ + a_t + ε̄_t，d_t 之間獨立同分佈，
  變異正好是 σ_a² + σ_ε²/N，所以 mean(d_t) / (sd(d_t)/√T) 在 H0（μ = 0）下近似標準常態，是正確的檢定。
- 注意：一次檢定 167 個 feature，就算全部沒用，單邊 t > 2 也大約會有 167 × 2.3% ≈ 4 個誤選。所以 24 個裡可能有幾個是運氣。

**選出來的 24 個**（照 Stage 1 importance 排序）

| feature | 組 | 意思 | 2024 t |
|---|---|---|---|
| xr_gap_bias_250 | XRN | 過去 250 天開盤跳空平均的排名（群組代表） | 群組 2.10 |
| resid_vol_60 | NEW | 過去 60 天殘差報酬的波動（群組代表） | 群組 2.20 |
| trust_net、xr_trust_net | B、XR | 投信前一天買賣超 | 2.47、2.09 |
| xr_intra_bias_250 | XR | 過去 250 天盤中報酬平均的排名 | 2.82 |
| a158_MA5 | Alpha158 | 5 日均價 / 收盤 | 2.02 |
| gap | B | 前一天的開盤跳空 | 3.41 |
| intra_bias_60、xr_intra_bias_60 | B、XR | 過去 60 天盤中報酬平均 | 3.36、2.84 |
| sector_intra_prev | B | 前一天同產業的平均盤中報酬 | 2.01 |
| intra_bias_20、xr_intra_bias_20 | B、XR | 過去 20 天盤中報酬平均 | 3.02、3.10 |
| dealer_self_net、xr_dealer_self_net、dealer_self_net_5d | B、XR | 自營商（自行買賣）買賣超 | 2.53、2.54、2.15 |
| ret1、xr_ret1 | B、XR | 前一天報酬 | 2.14、2.03 |
| a158_RESI10 | Alpha158 | 10 日收盤線性回歸的殘差 | 3.24 |
| hi52 | NEW | 離 52 週高點多遠 | 2.53 |
| night_range | NIGHT | 台指期夜盤振幅 | 2.32 |
| a158_MAX60、a158_RSV5、a158_RSV60 | Alpha158 | 60 日最高價、5 / 60 日 RSV | 2.15、2.29、2.87 |
| foreign_hold | B | 外資持股比率 | 2.33 |

組別：B 9、XR 6、Alpha158 5、NEW 2、NIGHT 1、XRN 1。日曆、SIG、美股、台股指數都沒進來。

輸出：`results\stage2_perm.csv`（每個 feature）、`results\stage2_clusters.csv`（每一群）、`results\selected_features.json`。

### 3.4 step4：簡單模型 + linear boosting / stacking

**4 個 base model**（都只用 24 個 feature）

| 名稱 | 模型 | 一句話 |
|---|---|---|
| LR | logistic regression（L2） | 最簡單的線性模型：機率 = sigmoid(加權總和) |
| RF | Random Forest | 很多棵大葉子的樹平均 |
| LGB | LightGBM | 和 production lgb_res 相同參數的 gradient boosting 樹 |
| L2B | componentwise linear L2-Boosting | linear boosting，見下面 |

**L2-Boosting（linear boosting）**
1. 每個 feature 先變成當天 100 支裡的排名（−0.5 .. 0.5），這就是一個「簡單的預測」：排名高的猜它會贏過平均。
2. 一開始預測全部是 0，殘差 = e（截在 ±5%）。
3. 每一步：24 個 feature 各自對目前的殘差做一次最小平方，挑讓殘差平方和下降最多的那**一個**，往那個方向走一小步（ν = 0.05 倍的斜率）。
4. 重複 M 步。最後的模型 = 每個 feature 的係數加總，係數可以直接讀（`results\l2boost_path.csv`）。
5. M 用 2020-2023 訓練、2024 驗證選一次：M = 200（驗證 IC 0.1085），之後固定。
6. 走小步、每次只動一個 feature，等於自動做 feature selection 和縮小（shrinkage）：沒用的 feature 一直沒被挑中，係數就是 0。
   2025 年的模型裡，係數最大的是 xr_gap_bias_250（負，跳空漲多的股票盤中偏弱）、trust_net（正）、a158_MA5（正）、resid_vol_60（負）。

**stacking**
1. walk-forward：預測 Y 年時，4 個 base model 只用 2020-03 到 Y−1 年底的資料訓練。這樣得到每個模型在 2022..2026 每一天的樣本外預測。
2. 每個模型的預測轉成當天排名 rank_k（−0.5 .. 0.5），讓不同模型的尺度一致。
3. 用 2022 到 Y−1 年的樣本外預測，找權重 w_k ≥ 0 讓 e ≈ Σ w_k · rank_k 的平方誤差最小（NNLS，non-negative least squares）。
   權重限制非負，避免「放空某個模型」這種不穩定的解。
4. 用這組權重合成 Y 年的預測。權重（正規化成總和 1）：

| 預測年 | 用哪幾年學 | LR | RF | LGB | L2B |
|---|---|---|---|---|---|
| 2023 | 2022 | 0.46 | 0.19 | 0.35 | 0 |
| 2024 | 2022-2023 | 0.47 | 0.24 | 0.29 | 0 |
| 2025 | 2022-2024 | 0.34 | 0.18 | 0.49 | 0 |
| 2026 | 2022-2025 | 0.31 | 0 | 0.69 | 0 |

L2B 一直是 0：它和 LR 都是線性模型，資訊重疊，NNLS 只留其中一個。

**決策規則（和 W0 一樣）**：score = 合成後當天置中的值，score > 0 猜 1；除權息當天、前一天、後一天、後兩天猜 0；
beta 對沖 λ = 0.5（λ = 1 是不對沖）。score 先縮放到和 LightGBM 機率差不多的大小，因為對沖是在 score 上加 c × beta，尺度不對的話對沖會失效。

## 4. 結果

### 4.1 IC（每天 score 和 e 的 Spearman 相關，再平均）

| | 2022 | 2023 | 2024 | 2025 | 2026 | 測試期 2025+ |
|---|---|---|---|---|---|---|
| LR | 0.104 | 0.102 | 0.114 | 0.089 | 0.100 | 0.094 |
| RF | 0.108 | 0.109 | 0.128 | 0.098 | 0.105 | 0.101 |
| LGB | 0.107 | 0.106 | 0.127 | 0.100 | 0.097 | 0.099 |
| L2B | 0.096 | 0.105 | 0.109 | 0.089 | 0.103 | 0.096 |
| LGB_ALL | 0.116 | 0.108 | 0.119 | 0.101 | 0.110 | 0.105 |
| EQ（直接平均） | 0.108 | 0.109 | 0.123 | 0.097 | 0.107 | 0.102 |
| STACK | | 0.108 | 0.125 | 0.100 | 0.102 | 0.101 |

2024 的 IC 特別高，因為 feature 就是用 2024 選的（selection bias），2025 以後就回到 0.10 左右。

### 4.2 AR（bp/日），測試期 2025-01-01 .. 2026-10-22（437 天，和 production 同一段）

| 方法 | λ 0.5 | 2025 | 2026 | λ 1（不對沖） | λ 0.5 − W0（t） |
|---|---|---|---|---|---|
| LR | 9.98 | 5.59 | 15.47 | 11.12 | −2.95（−1.75） |
| RF | 11.70 | 5.85 | 19.03 | 11.98 | −1.22（−0.77） |
| LGB | 12.04 | 6.05 | 19.54 | 12.83 | −0.89（−0.59） |
| L2B | 10.30 | 6.36 | 15.24 | 12.03 | −2.63（−1.44） |
| LGB_ALL | 11.34 | 6.70 | 17.14 | 13.12 | −1.59（−1.13） |
| EQ | 11.40 | 5.83 | 18.37 | 12.79 | −1.53（−0.91） |
| **STACK** | **12.31** | 7.30 | 18.58 | 13.50 | **−0.62（−0.40）** |
| W0 | 12.93 | 8.46 | 18.52 | | |
| v11 | 15.70 | 11.13 | 21.42 | | |
| v9 | 14.85 | 11.48 | 19.06 | | |

- 到最新一天（2026-12-02，464 天）：STACK λ 0.5 12.77、λ 1 14.03。
- STACK 和 W0 每天 AR 的相關 0.70，兩者大部分是同一種訊號（股票偏向、跳空、法人）。
- 2022-2024（不完全乾淨）：STACK λ 0.5 12.23、W0 11.79、v11 14.60。

### 4.3 z-score 標準化版本（2026-12-06 追加，`python step4_walkforward.py --norm z`）

原本的版本（`--norm raw`，預設）各模型的前處理：
- LR：用訓練期的 1% / 99% 分位數截尾，再用**訓練期**的平均、標準差做 z-score（只用訓練期統計量，不偷看）。
- RF、LGB：不標準化。樹只看「大於還是小於某個值」，對單一 feature 做任何遞增轉換（含整體 z-score）結果都一樣。
- L2B：每個 feature 用當天 100 支裡的排名（rank 本身就是一種標準化）。
- stacking：每個 base model 的預測也轉成當天排名。

`--norm z` 再加一層，在建模之前把**全部 feature** 換成：
- 個股 feature：當天 100 支的 cross-sectional z-score = (x − 當天平均) / 當天標準差，截在 [−3, 3]，缺值補 0。
  只用同一天、09:00 前已知的資料，沒有 leakage。這和整體 z-score 不同：它拿掉了「整個市場這段時間偏高 / 偏低」的部分，只留「這支和今天其他股票比」，
  所以對樹模型也會改變結果。
- 同一天 100 支都一樣的 feature（美股、夜盤、日曆等 32 個）：當天 z-score 會全部變 0，所以改用過去 250 天的時間序列 z-score（只用 D 和 D 以前）。

feature 清單沿用原本選出的 24 個。測試期 2025-01-01 .. 2026-10-22（437 天），λ 0.5：

| 方法 | raw | z | z − raw（t） |
|---|---|---|---|
| LR | 9.98 | 10.10 | +0.12（0.14） |
| RF | 11.70 | 11.33 | −0.37（−0.37） |
| LGB | 12.04 | 11.51 | −0.53（−0.45） |
| LGB_ALL | 11.34 | 10.92 | −0.41（−0.33） |
| EQ | 11.40 | 11.62 | +0.22（0.27） |
| STACK | 12.31 | 10.98 | −1.33（−1.23） |
| W0 | 12.93 | 12.93 | |

- z-score 沒有幫助：所有差距都在雜訊內，STACK 還少 1.33 bp/日（t −1.23）。原因：我們的 label 本來就是「贏過當天平均」，
  LR、L2B、stacking 原本就用當天排名或訓練期 z-score，等於已經標準化過；樹模型拿掉市場水準後，少了一點「市場狀態 × 個股」的交互資訊。
- 所以預設維持 raw。結果檔：`results\v17_summary_z.txt`、`results\v17_daily_z.csv`、`results\stack_weights_z.csv`、`results\l2boost_path_z.csv`。

### 4.4 最後的合成模型 G 是什麼

G = **stacking 的 NNLS 線性組合**：score = w_LR·rank_LR + w_RF·rank_RF + w_LGB·rank_LGB + w_L2B·rank_L2B，w ≥ 0、沒有截距，
w 用前幾年的樣本外預測對 e（截在 ±5%）做 non-negative least squares 學出來（第 3.4 節）。2026 年的權重：raw 版 LR 0.31、LGB 0.69（RF、L2B 0）。
EQ 是權重全部 1/4 的對照。

### 4.5 更多 base model + 允許負權重的 stacking（2026-12-06 追加，`step5_more_models.py`）

新增 8 個 base model（一樣 24 個 feature、walk-forward 每年重訓）：ExtraTrees、kNN（k 500）、Gaussian Naive Bayes、MLP（32-16）、linear SVM、
ridge regression（直接預測 e）、LightGBM 深（葉子 63）、LightGBM 淺（葉子 4）。
stacking 三種：NNLS（權重 ≥ 0，原本的 G）、OLS（不限正負，負 = 反向使用那個模型）、RIDGE_ST（不限正負 + L2 懲罰，懲罰用留一年交叉驗證選）。

測試期 2025-01-01 .. 2026-10-22（437 天），λ 0.5，bp/日：

| 方法 | AR | − W0（t） | − G（t） | 測試期 IC |
|---|---|---|---|---|
| G = NNLS，原本 4 個 | 12.31 | −0.62（−0.40） | | 0.101 |
| OLS，4 個（可負） | 11.45 | −1.48（−0.97） | −0.86（−1.31） | 0.099 |
| RIDGE_ST，4 個（可負） | 11.81 | −1.11（−0.74） | −0.50（−0.85） | 0.100 |
| **NNLS，12 個** | **12.86** | **−0.07（−0.05）** | **+0.55（0.57）** | 0.102 |
| OLS，12 個（可負） | 11.88 | −1.04（−0.72） | −0.43（−0.46） | 0.096 |
| RIDGE_ST，12 個（可負） | 12.31 | −0.62（−0.44） | 0.00（0.00） | 0.102 |
| 12 個直接平均 | 11.49 | −1.44（−0.87） | −0.82（−0.95） | 0.104 |
| 單一模型最好：LGB_SHALLOW | 12.60 | −0.33（−0.21） | +0.29（0.31） | 0.100 |
| 單一模型最差：KNN | 8.95 | −3.97（−2.37） | −3.35（−2.63） | 0.097 |
| W0 | 12.93 | | | |

- **允許負權重反而比較差**（4 個：−0.86 bp/日；12 個：−0.98）。
  - 直觀：「反向使用」只有在某個模型的預測和答案**負相關**時才有用。但這 12 個模型在 2022-2024 的 IC 全部是正的（0.103 .. 0.116），沒有一個是反指標。
  - OLS 給的負權重其實是在抵銷模型之間的重疊：例如 2025 年 LR +222、SVM −193（兩個都是線性模型，排名幾乎一樣），意思是「多用一點 LR、少用一點和它幾乎相同的 SVM」。
    這種權重是在擬合訓練年份的雜訊，換到下一年就不準。NNLS 的「≥ 0」限制等於一種很強的正則化，所以在這裡比較穩。
  - 詳細：設兩個 base model 的排名 a、b 相關係數 ρ 接近 1，最小平方解 w = (AᵀA)⁻¹Aᵀu。AᵀA 的最小特徵值約是 n(1 − ρ)，
    所以 w 在 (1, −1) 方向的變異約和 1/(1 − ρ) 成正比，ρ → 1 時會爆大，出現一正一負、絕對值很大的權重；
    NNLS 把 w 限制在第一象限，等於把這個變異很大的方向切掉，用一點偏誤換掉大量變異。
- **多加 base model 有一點幫助，但不顯著**：NNLS 12 個比 G 多 +0.55 bp/日（t 0.57），和 W0 幾乎相同（−0.07）。NNLS 主要用 LR、LGB、MLP、kNN、LGB_DEEP。
- 不建議為此換掉 W0。結果檔：`results\v17_more_summary.txt`、`results\v17_more_daily.csv`、`results\v17_more_weights.csv`。

### 4.6 概念相關 feature 的組合（加減乘除）（2026-12-06 追加，`step6_combo_features.py`）

事先依概念寫好 45 個組合（不是暴力試所有兩兩組合，否則候選上萬個、誤選會爆量），每個再加當天排名版本，共 90 個新 feature（`cx_*`、`xr_cx_*`）：

| 概念 | 例子 |
|---|---|
| 同一概念、不同天數：短 − 長 | intra_bias_20 − intra_bias_60、gap_bias_20 − gap_bias_60 |
| 盤中 vs 隔夜 | intra_bias_20 ± gap_bias_20（一整天的報酬、盤中比隔夜多多少） |
| 除以波動（像 Sharpe） | gap / ATR_pct、intra_bias_60 / absr_60、ret1 / ATR_pct |
| 三大法人 | 三者合計、投信 − 外資、今天 − 5 日平均（加速）、自營商自行 + 避險 |
| 價量確認 | vol_ratio × ret1、amt_ratio × intraday_ret |
| beta × 大盤訊號 | beta_us × night_ret、resid_vol_60 × night_ret |
| 位置 × 動能 | hi52 × ret20、(RSI − 50) × vol_ratio |

全部只用 row D 本來就有的 feature，所以沒有新增 leakage。加進原本 278 個後重跑（環境變數 `V17_VARIANT=combo`，結果在 `results\combo\`）：

- Stage 1：368 → 273 過影子門檻 → 去重複後 227（組合佔 65）。
- Stage 2：227 → 43 個（組合 13 個）。入選的組合：cx_gap_d_atr（跳空 / ATR，t 3.27）、xr_cx_trust_m_foreign（投信 − 外資，3.13）、
  xr_cx_ib20_m_gb20（盤中 − 隔夜偏向，2.75）、cx_foreign_acc（外資加速，2.65）、cx_gb20_m_gb60（2.63）、xr_cx_ib60_d_absr（2.52）、
  cx_ib20_m_ib60（2.40）、cx_dealer_all（2.30）、xr_cx_gap_d_atr（2.27）、cx_ib20_m_gb20（2.26）、xr_cx_ib250_d_absr（2.08）、
  xr_cx_beta_x_night（2.07）、xr_cx_rv_x_night（2.00）。
- **預期誤選數**：單邊 t > 2 在 H0 下的機率約 2.3%。Stage 2 做了 227 個單一檢定 + 61 個群組檢定，就算全部沒用，也預期約 227 × 0.023 + 61 × 0.023 ≈ 6.6 個過關；
  其中組合 feature 有 65 個候選，預期約 1.5 個是運氣。所以 43 個裡大約 6、7 個、13 個組合裡大約 1、2 個可能是誤選，但不知道是哪幾個。

測試期 2025-01-01 .. 2026-10-22（437 天），λ 0.5：

| 方法 | 原本 24 個 | 加組合後 43 個 | 差（t） | 和 W0 的差（t） |
|---|---|---|---|---|
| LR | 9.98 | 10.64 | +0.66（0.50） | −2.28（−1.56） |
| RF | 11.70 | 12.71 | +1.01（0.86） | −0.22（−0.14） |
| LGB | 12.04 | 12.90 | +0.86（0.63） | −0.03（−0.02） |
| L2B | 10.30 | 11.39 | +1.09（0.89） | −1.54（−0.91） |
| STACK（G） | 12.31 | 12.66 | +0.36（0.27） | −0.26（−0.18） |

- 每個模型都多一點（+0.4 到 +1.1 bp/日），但沒有一個顯著（t 都 < 1），STACK 和 W0 仍然打平。
- 2024 驗證期的 IC 變高（STACK 0.125 → 0.135），測試期反而變低（0.101 → 0.095）：候選越多，從 2024 挑出來的越容易是「剛好在 2024 有效」的，這就是多重檢定造成的 selection bias。
- 結論：組合 feature 有幾個有意義（跳空除以波動、投信 − 外資、盤中 − 隔夜），但整體沒有帶來可以確認的改善，不建議因此換掉 W0。

### 4.7 validation 改用 2026-07 到現在（2026-12-06 追加，`V17_VARIANT=recent`）

設定：訓練期 2020-03 .. 2026-06（Stage 1、Stage 2 的模型），驗證期 2026-07-01 .. 2026-12-02（105 天，Stage 2 permutation test、L2B 的步數）。
walk-forward 區塊改成 2022、2023、2024、2025、2026 上半年、2026 下半年，stacking 權重用之前區塊的樣本外預測學。結果在 `results\recent\`。

**取捨：這樣就沒有乾淨的測試期了。** 驗證期被拿來選 feature，那段的成績一定偏高；更早的 2025-01 .. 2026-06 雖然模型參數是樣本外，
但 feature 是用「之後」的資料選的。所以只能用下面兩種方式對照，兩種都不是乾淨的證據：

1. 驗證期本身（2026-07 .. 最新）：和原本 2024 驗證的 v17 比。**原本 v17 在這段是真正的樣本外**（feature 用 2024 選、模型只用之前的資料）。
2. 2025-01 .. 2026-06：看新選的 feature 放到別的期間還有沒有用（如果大部分是運氣選到的，這段會很差）。

**結果：Stage 2 只留下 4 個 feature**：ATR_pct、us_gspc_ret1、hi52、xr_gap（Stage 1 是 166 個，和原本差不多）。

| 期間（λ 0.5，bp/日） | 原本 v17 STACK（2024 驗證） | 新 STACK（2026-07 驗證） | 差（t） | W0 |
|---|---|---|---|---|
| 2026-07-01 .. 最新（105 天） | 20.13（樣本外） | 24.43（選 feature 用的期間） | +4.29（0.70） | |
| 2026-07-01 .. 10-22（78 天） | 20.07 | 19.11 | −0.97（−0.15） | 19.20 |
| 2025-01-01 .. 2026-06-30（359 天） | 10.62 | 5.49 | **−5.13（−2.41）** | 11.56 |

- 新版本在它自己的驗證期看起來不錯，但那是選 feature 的期間，不能算數；放到 2025-01 .. 2026-06 就明顯比較差（−5.13，t −2.41；比 W0 少 6.07，t −2.65）。
  也就是說，用最近 105 天選出來的 4 個 feature 很可能大多是「剛好在這幾個月有效」。

**為什麼 105 天不夠（檢定力）**
- 直觀：t 值和 √(天數) 成正比。同一個 feature 的真實效果不變，天數從 242 天（2024 全年）變成 105 天，t 值平均只剩 √(105/242) ≈ 0.66 倍。
  原本 t = 3 的 feature，在 105 天裡期望 t 只有約 2.0，大約一半機率過不了 t > 2 的門檻；原本 t = 2.5 的期望只剩 1.65，大多過不了。真的有用的 feature 大量漏掉。
- 誤選卻沒有變少：沒用的 feature 過關的機率一樣是約 2.3%（不管天數多少，H0 下 t 都近似標準常態）。這次做了 166 個單一 + 約 70 個群組檢定，預期約 5 個純靠運氣過關，
  而實際只選到 4 個。所以**不能排除選到的 4 個大部分是運氣**，這和它們在 2025-01 .. 2026-06 表現很差一致。
- 詳細：設 feature 真實的每日平均效果是 μ、每日 sd 是 σ，t ≈ μ√T / σ + Z（Z 是標準常態）。過關機率 = P(Z > 2 − μ√T/σ) = Φ(μ√T/σ − 2)。
  μ√242/σ = 3 時，μ√105/σ = 3 × 0.66 = 1.98，過關機率 Φ(−0.02) ≈ 0.49；μ√242/σ = 2.5 時是 Φ(1.65 − 2) = Φ(−0.35) ≈ 0.36。
  另外，選出來的 feature 裡真的有用的比例 = 真的有用且過關的數量 /（那個數量 + 誤選數），檢定力下降讓分子變小、分母裡的誤選不變，所以這個比例下降。

**建議**：維持原本的切分（2024 驗證、2025 以後測試）。如果目的是讓 feature 跟上最近的市場，比較好的做法是用比較長的最近一段當驗證（例如最近 12 個月），
而且接受沒有乾淨測試期這件事；不建議只用 105 天。

### 4.8 用 race ver 的驗證標準評估（2026-12-06 追加，`step7_race_std_eval.py`）

race ver（`race ver\race_std`）的標準：D = 2022-01-03 .. 2024-12-31（開發）、**V = 2025-01-02 .. 2026-11-09（447 天，race 版只用一次的驗證期）**；
決策 = 每天 Top50 依 score 排序、前 25 支猜 1、其餘猜 0，除權息當天 / 前一天 / 後一天 / 後兩天猜 0，沒有 beta 對沖；t 用 Newey-West（5 lag）。
這裡照抄 `rslib.decide_sd` 的邏輯，race 版的數字直接讀它封存的 `stage1_D_daily.csv`、`stage2_V_daily.csv`。

V（bp/日）：

| 方法 | V | NW t | 2025 | 2026 | − C.LU（t） |
|---|---|---|---|---|---|
| **race C.LU**（race 版） | **16.16** | 8.22 | 13.44 | 19.41 | |
| v17 combo LGB（43 個 feature 的 LightGBM） | 15.50 | 6.33 | 9.75 | 22.35 | −0.66（−0.34） |
| v17 NNLS 12 個 | 14.78 | 6.49 | 10.72 | 19.60 | −1.39（−0.71） |
| v17 LGB_ALL（278 個不篩選） | 14.63 | 6.45 | 10.14 | 19.98 | −1.53（−0.85） |
| race U-native（W0 的選股結構） | 14.17 | 6.69 | 10.91 | 18.06 | −1.99（−1.07） |
| v17 combo G | 13.96 | 6.09 | 8.71 | 20.23 | −2.20（−1.22） |
| **v17 G**（原本 STACK） | **13.95** | 6.10 | 9.12 | 19.69 | −2.22（−1.09） |
| v17 LGB | 13.84 | 6.26 | 9.39 | 19.15 | −2.32（−1.23） |
| v17 recent G（2026-07 起驗證） | 13.04 | 4.80 | 8.79 | 18.11 | −3.12（−1.33） |

D：C.LU 15.10、v17 G 11.64（2023-2024，因為 stacking 第一年沒有權重）、v17 combo G 14.24（2023-2024）、v17 LGB_ALL 12.72、U-native 11.05。

**有沒有 leakage（feature 有沒有在 V 被看過）**
- v17 原本、combo、more（12 個）、z：feature 用 2020-03 .. 2023-12 訓練、**2024 驗證**選出來，L2B 的步數也用 2024 選，stacking 權重只用之前年份的樣本外預測。
  **V 完全沒被看過**，對 v17 來說 V 是乾淨的樣本外。（但 v17 的候選 feature 來自 v9-v16，那些版本當初的研究看過 2025-2026 的部分資料，這點和 race_std README 第 4 節講的一樣，沒有任何一段資料對每個人都是新的。）
- v17 recent：feature 是用 2026-07 .. 2026-12-02 選的，**和 V 的後 4 個月重疊**，所以它在 V 的數字不是乾淨的。
- race C.LU：V 只用過一次（11/15 封存），是乾淨的。

**結論**：在 race 的標準下 v17 每一個版本都比 C.LU 低（−0.66 到 −3.12 bp/日），差距都不顯著（|t| < 1.4），但方向一致。
主要差別是 C.LU 的 169 個 feature 有約 39% 的重要性來自自己爬的資料（ADR、費半、融資融券、借券等），v17 只用競賽資料，資訊比較少。
v17 比較接近 U-native（W0 結構），和第 4.2 節「v17 ≈ W0」一致。

### 4.9 加入爬取的外部資料 + 外部資料的組合（2026-12-06 追加，`step8_ext_features.py`，`V17_VARIANT=ext`）

**資料**：直接用 race ver 已經爬好、建好的 feature 表（`race ver\race_std\cache\panel.pkl`，11/15 建，資料到 2026-11-09），沒有重新爬。
加入 race 版 C 組的全部 169 個 feature（`C__*`），其中 40 個是自己爬的：ADR 報酬 / 溢價、產業 ETF、費半、台積電 ADR、融資融券、借券、當沖、
日經 / KOSPI 開盤跳空、台幣、美債、美元。再加 23 個外部資料的概念組合（`kx_*`）和其中 21 個個股組合的當天排名，例如：

| 概念 | 組合 |
|---|---|
| 散戶 vs 放空 | 融資變化 − 融券變化、融券 + 借券（總放空壓力）、借券賣出 + 融券變化 |
| 法人 vs 散戶 | 三大法人買賣超合計 − 融資變化 |
| 當沖 | 當沖比例（相對 20 日）× 昨天報酬、當沖買賣不平衡 × 昨天盤中報酬 |
| ADR | ADR 報酬 − 台股昨天報酬、台積電 ADR 溢價變化 × beta |
| 產業 / 費半 / 亞洲 | 產業 ETF 報酬 × beta、費半 × beta、亞洲開盤跳空 × beta、亞洲開盤 − 夜盤 |

候選共 581 個（原本 278 + 4.6 節的組合 90 + C 組 169 + 外部組合 44）。

**時間規則和 leakage**（race_std 的 PREREG，已用 9 天截斷測試驗證，`race_std\results\leak_check_trunc.txt`：截斷資料後重算，C 組最大差 3.8e−6，只有 float32 捨入）：
- 美國的 ADR、費半、產業 ETF、美債、美元、台幣：D 以前最後一個收盤（台北時間 05:00 前），09:00 前已知。
- FinMind 融資融券、借券、當沖：D−1 收盤後公布，往後 shift 一天。
- 日經、KOSPI 開盤跳空：D 日 08:00（台北）的開盤，比台股 09:00 早，所以合法；但 live 要在 08:01 後才抓得到，抓不到那天就是缺值。
- 新加的 `kx_*` 只用上面這些 feature 和 v17 原本的 feature 相加減乘除，不會多出 leakage。
- feature selection 一樣只用 2020-03 .. 2023-12 訓練、2024 驗證，**V（2025-01 .. 2026-11-09）沒被看過**。

**篩選**：Stage 1 581 → 425 過影子門檻 → 去重複 316；Stage 2 316 → **59 個**。組別：組合（4.6 節）13、外部組合 10、爬取 8、B 8、Alpha158 8、C 5、XR 5、其他 2。
最強的幾個外部相關 feature（2024 t）：借券賣出排名 C__rank_sbl_sell_vol 4.68、借券賣出 + 融券 kx_sbl_sell_p_short 4.48、
台積電 ADR 溢價變化 × beta 的排名 3.67、法人 − 融資 kx_inst_m_margin 3.23、當沖買賣不平衡 2.97、台積電 ADR 溢價變化 2.88、融券 + 借券 2.64、產業 ETF × beta 2.49。

**預期誤選數**：Stage 2 做了 316 個單一檢定 + 64 個多於一個成員的群組檢定，就算全部沒用，也預期約 (316 + 64) × 2.3% ≈ 8.7 個過關。所以 59 個裡大約 9 個可能是運氣。

**結果（race_std 標準：Top25、除權息規則、不對沖；V = 2025-01-02 .. 2026-11-09，447 天）**

| 方法 | V | NW t | 2025 | 2026 | − C.LU（t） | D（2022-2024） |
|---|---|---|---|---|---|---|
| **v17 ext G**（STACK） | **18.01** | 7.48 | 12.37 | 24.73 | **+1.85（1.25）** | 15.46（2023-2024） |
| v17 ext LGB | 19.19 | 7.80 | 12.91 | 26.67 | +3.03（1.93） | 15.66 |
| race C.LU | 16.16 | 8.22 | 13.44 | 19.41 | | 15.10 |
| v17 G（只用競賽資料） | 13.95 | 6.10 | 9.12 | 19.69 | −2.22（−1.09） | 11.64 |

W0 標準（λ 0.5 對沖，2025-01 .. 2026-10-22，437 天）：ext STACK 14.31、ext LGB 14.10，W0 12.93（STACK − W0 +1.38，t 0.93）；比 v17 G 多 +2.00（t 1.27）。

**怎麼看**
- 加外部資料是 v17 到目前為止唯一一次明顯變好：IC 從 0.101 升到 0.115（STACK，2025 以後），race 標準下 +4.06 bp/日（13.95 → 18.01）。這和 race_std 的結論一致：資訊比模型重要。
- 第一次在 race 標準下贏過 C.LU（+1.85），但 t 只有 1.25，**還不顯著**。而且這是看過好幾個 v17 版本之後才比的（原本、combo、recent、ext），挑最好的那個會偏高；ext LGB 的 +3.03 是事後看到的，不能當證據，事先就定好的比較對象是 G。
- 2026 年特別好（24.73 對 C.LU 19.41），2025 年反而比 C.LU 差（12.37 對 13.44），好處集中在最近的一段，要小心。
- 營運風險和 C.LU 相同：每天要有 FinMind（前一晚）和 Yahoo（05:00 前）的資料，日經 / KOSPI 要 08:01 後抓；目前 v17 用的是 11/15 的快照，C 組在 2026-11-10 以後是缺值，要用在 live 必須先把 race ver 的爬蟲和 feature 程式接起來。

### 4.10 其他 0/1 決策規則（2026-12-06 追加，`step9_decision_rules.py`）

用 v17 ext 的兩個 score（G = STACK、LGB）測 29 個規則。**規則在 D（2022-2024；G 只有 2023-2024）挑，V（2025-01-02 .. 2026-11-09）只用來確認**，
因為挑規則本身也是 fitting。所有規則只用 09:00 前已知的資訊。

| 規則 | 意思 |
|---|---|
| TOPk_EXd | 每天 score 前 k 支猜 1（k = 10、15、20、25、30、35、40）；除權息 d = 4（當天 / 前一天 / 後一天 / 後兩天猜 0）、1（只有當天）、0（不用） |
| SIGN_lam | score 置中後 > 0 猜 1，再做 beta 對沖 λ（0、0.25、0.5、0.75、1；W0 是 0.5） |
| NIGHT_rev / NIGHT_mom | 用台指期夜盤調整猜 1 的支數：k = clip(25 ∓ 8z, 10, 40)，z = 夜盤報酬 / 前 250 個夜盤的 sd；rev = 夜盤跌多猜 1，mom = 夜盤漲多猜 1（大盤觀點） |
| TOM5 | 月初前 3 個交易日多猜 5 支 1（v11 的 T3） |

主要結果（bp/日；base = TOP25_EX4，就是 race 版的規則）：

| score | 規則 | D | V | V − base（NW t） |
|---|---|---|---|---|
| G | **TOM5（D 第 1 名）** | 15.95 | 18.59 | +0.58（0.89） |
| G | TOP25_EX4（base） | 15.46 | 18.01 | |
| G | TOP30_EX4 | 15.47 | 16.85 | −1.16（−1.04） |
| G | SIGN_lam0.5（W0 的規則） | 14.20 | 14.42 | −3.59（−2.29） |
| G | NIGHT_rev | 13.96 | 17.30 | −0.71（−0.49） |
| G | TOP10_EX4 / TOP40_EX4 | 10.35 / 11.52 | 13.93 / 10.48 | −4.08 / −7.53 |
| LGB | **TOP30_EX4（D 第 1 名）** | 16.10 | 17.64 | −1.55（−1.39） |
| LGB | TOM5（D 第 2 名） | 16.07 | 19.25 | +0.06（0.09） |
| LGB | TOP25_EX4（base） | 15.66 | 19.19 | |
| LGB | SIGN_lam0.5 | 14.16 | 15.52 | −3.67（−2.34） |

完整表在 `results\decision_rules.txt`。

**怎麼看**
- **照規則挑（D 最好的）到 V 沒有變好**：G 挑到 TOM5，V +0.58（t 0.89）；LGB 挑到 TOP30，V 反而 −1.55。D 前幾名彼此只差 0.5 bp/日以內，誰排第一主要是運氣。
- **selection bias**：從 29 個規則挑 D 最好的，就算全部規則其實一樣好，D 的第一名也會因為運氣看起來比較好。用「每日差的 sd × √(2 ln M) / √天數」估，
  上限約 3.2 bp/日（G，481 天）、2.7 bp/日（LGB，727 天）。規則之間高度相關，實際的高估比這個小，但遠大於 D 上第一名領先 base 的 0.4-0.5 bp，所以 D 的排名分不出前幾名。
- **有一致方向的結論**（D、V 同向，而且差距大）：
  - k 離 25 太遠很差：Top10、Top15、Top35、Top40 在 D、V 都少 2-10 bp/日。猜 1 的支數接近一半最好，因為選股分數在頭尾最準，中間的股票猜 1 或 0 都差不多。
  - beta 對沖 λ < 1 降低平均（λ 0.5：V −3.6，t −2.3），但也降低波動（每日 sd 49 → 41）。W0 選 λ 0.5 是風險上的選擇，不是為了提高平均。
  - 除權息規則（4 天猜 0）比只用當天或不用略好（+0.2-0.4 bp/日），和以前的結論相同。
  - 夜盤調整 k 不論反轉或順勢都沒有幫助。
  - D、V 在 29 個規則上的排序相關 +0.73（G）、+0.65（LGB）：大方向（k 的大小、要不要對沖）在兩段一致，細節（25 還是 30、月初多 5 支）不一致。
- **建議**：維持 race 版的 TOP25 + 4 天除權息規則。TOM5 在兩個 score、兩段都不差（D +0.4-0.5、V +0.1-0.6），如果要加，它是唯一說得過去的，但目前證據不足（t < 1.5）。

### 4.11 ext 再加 MLP、kNN、深層 LightGBM（2026-12-06 追加，`step10_ext_more_models.py`，`run_v17.bat extmore`）

做法：

- 在 ext 的 59 個 feature 上，加三個 base model：MLP（32-16）、kNN（k = 500）、LGB_DEEP（葉子 63）。
- 選這三個，是因為它們在 4.5 的 12 模型 NNLS 拿到權重。參數和 step5 完全相同，這裡沒有再調。
- walk-forward 和 NNLS stacking 都和 step4 相同：每年只用那年以前的資料訓練；權重用之前年份的樣本外預測學。
- 評估用 race 標準：Top25 + 除權息，不對沖，Newey-West t。

結果（bp/日）：

| 方法 | V（2025-01..2026-11-09，447 天）| − ext G（t）| − C.LU（t）| D（2023-2024）|
|---|---|---|---|---|
| ext G（LR + LGB，4.9）| 18.01 | | +1.85（1.25）| 15.46 |
| NNLS 7 個（4 + 3 個新的）| 18.36 | +0.35（0.50）| +2.20（1.37）| 15.33 |
| 7 個排名直接平均 | 18.90 | +0.89（1.45）| +2.74（1.77）| 14.97（含 2022）|
| LGB_DEEP 單獨 | 19.61 | +1.60（1.73）| +3.45（2.14）| 16.01（含 2022）|
| MLP 單獨 | 15.44 | −2.57 | −0.72 | 15.23（含 2022）|
| kNN 單獨 | 14.08 | −3.93 | −2.09 | 13.12（含 2022）|
| race C.LU | 16.16 | | | 15.10（含 2022）|

- **NNLS 權重**：新模型都拿到權重（2026 年 LGB 0.31、MLP 0.23、LGB_DEEP 0.22、kNN 0.18、LR 0.06）。原因是 MLP 和 kNN 和其他模型的相關比較低（排名相關 0.63-0.74），不是因為它們單獨比較準。它們單獨的 IC 都比 LGB 低。
- **V 期**：NNLS 7 個只比 ext G 多 0.35 bp/日（t 0.50）。
- **D 期**：NNLS 7 個反而少 0.14。
- **規則**：照「在 D 選、在 V 確認」，D 選到的仍然是 ext G。

**selection bias（看過結果再比較）**

- 這三個模型是看過 step5 的結果才挑的；ext 版本本身也是看過 V 期結果之後的第 N 次嘗試。這一節 V 期又同時比了 10 個方法。
- 10 個高度相關的方法裡，挑 V 期最好的一個，就算全部都沒有真的差別，期望值大約也會高出 1-1.5 個標準誤。這裡一個標準誤約 0.7-0.9 bp/日，換算約 +1 bp/日。
- 所以 LGB_DEEP 單獨 +1.60（t 1.73）和平均 +0.89 都在這個範圍內，不能當成確定的進步。V 期已經被重複使用很多次，不再是乾淨的測試期。
- 真的要確認，只能看 2026-11-10 以後的新資料（前瞻），或事先定好規則只在 D 選。

**結論（原本的建議）**：不改每日 bat，維持 ext G（LR + LGB）。後來使用者決定把每日 bat 換成 LGB_DEEP 單獨，ext G 保留成 `daily_v17.bat g`（第 8 節）。如果想換，比較說得過去的是 NNLS 7 個：它是事先定好的做法，沒有在 V 挑單一模型。但它在 D 沒有比較好，在 V 也只多 0.35，換了大概也看不出差別。

## 5. 怎麼看這個結果

1. **簡單模型就夠接近 production。** 24 個 feature、每年重訓一次，就和 W0 打平。表示 production 的複雜度（MLP、多 seed、每天重訓）帶來的好處不大，
   這和以前 v13、v15 的結論一致：瓶頸是資訊，不是模型。
2. **feature selection 的好處小。** 278 → 24 個，LightGBM 只多 +0.70 bp/日（t 0.55）；IC 反而是 LGB_ALL 最高。樹模型本身就會忽略沒用的 feature。
3. **Stage 1 的 MDI 不能單獨用。** 它讓 23 個 day-constant feature 過關，但這些在 2024 驗證裡幾乎全部沒用。一定要有 Stage 2 這種「在沒看過的資料上檢查」的步驟。
4. **相關 feature 要一起打亂。** gap_bias 這群在 Stage 1 importance 排第 1，但單獨打亂 t 只有 0.97，因為另外 3 個會補上；整群打亂 t 2.10。
5. **限制**
   - 每年只重訓一次（production 每天），對 v17 不利；但每天重訓 4 個模型 × 5 年在筆電上要很久。
   - 測試期只有 437 天，每日差的 sd 約 32 bp，標準誤約 1.5 bp/日，比 1 bp 小的差距看不出來。
   - 2024 被用來選 feature 和 L2B 的 M，所以 2024 的數字偏高；2025 以後才是乾淨的。
   - 比較只做選股觀點（和 W0 一樣），沒有 v11 的大盤觀點。

可以接著做的：把 v17 STACK 和 W0 各半合成（相關只有 0.70，平均可能降低波動），但要先寫好規則再看結果。

## 6. 怎麼跑

- 雙擊 `v17\run_v17.bat`：4 步全部跑，筆電約 6-10 分鐘（雲端 4 核心：step1 16 秒、step2 80 秒、step3 135 秒、step4 115 秒）。
- `run_v17.bat 3`：從第 3 步開始（前面的輸出要存在），2、4 同理。
- `run_v17.bat z`：只跑 z-score 版本的第 4 步（需要 step1-3 的輸出），約 2-4 分鐘。
- `run_v17.bat combo`：建組合 feature，再用它跑 Stage 1、Stage 2、walk-forward（結果在 `results\combo\`），約 8-12 分鐘。
- `run_v17.bat recent`：validation 改用 2026-07 到現在，重跑 Stage 1、Stage 2、walk-forward（結果在 `results\recent\`），約 8-12 分鐘。
- `run_v17.bat race`：用 race ver 的標準（Top25、D / V）評估所有已經跑過的 v17 版本，約 1 分鐘。
- `run_v17.bat ext`：加入 race ver 的 C 組（含爬取資料）和外部組合，跑 Stage 1、Stage 2、walk-forward、race 標準評估（結果在 `results\ext\`），約 10-15 分鐘。需要 `..\race ver\race_std\cache\panel.pkl`。
- `run_v17.bat extmore`：ext 再加 MLP、kNN、深層 LightGBM，NNLS stacking，race 標準評估（需要先跑 ext），約 2-4 分鐘。
- `run_v17.bat rules`：用 ext 的 score 測 29 個 0/1 決策規則（需要先跑 ext），約 1 分鐘。
- `run_v17.bat more`：只跑第 5 步（更多 base model + 負權重 stacking，需要第 4 步的輸出），約 3-6 分鐘。
- 需要 numpy、pandas、scipy、scikit-learn、lightgbm、pyarrow（和 v9、v15 相同）。
- 資料直接讀 `..\data`、`..\v7\data\tx_daily.csv`；production 的比較讀 `..\v11\cache\v11f_daily.pkl`。
- 隨機種子固定（17），同一台機器重跑結果相同；不同機器、不同套件版本會有很小的差異。

## 7. 檔案

| 檔案 | 內容 |
|---|---|
| `common17.py` | 路徑、時間切分（`V17_VARIANT`：空白 = 原本、`combo` = 加組合 feature、`recent` = 2026-07 起當驗證、`ext` = 再加外部資料）、樣本權重、評分（AR 用 `v9\rolling9.py` 的 decide / daily_ar，和 production 相同） |
| `step1_build_features.py` | 建 feature 表 → `cache\panel17.parquet`、`results\feature_catalog.csv` |
| `step2_rf_screen.py` | Stage 1 → `results\stage1_rf.csv`、`results\stage1_selected.json` |
| `step3_permutation.py` | Stage 2 → `results\stage2_perm.csv`、`results\stage2_clusters.csv`、`results\selected_features.json` |
| `step4_walkforward.py` | `--norm raw`（預設）或 `--norm z`；base model、L2-Boosting、stacking、AR → `cache\oof17.parquet`、`results\v17_daily.csv`、`results\v17_summary.txt`、`results\l2boost_path.csv`、`results\stack_weights.csv` |
| `step5_more_models.py` | 8 個新 base model、NNLS / OLS / Ridge stacking → `cache\oof17_more.parquet`、`results\v17_more_*` |
| `step6_combo_features.py` | 45 個概念組合 + 排名 → `cache\panel17_combo.parquet`、`results\combo\` |
| `step7_race_std_eval.py` | race ver 標準的評估 → `results\race_std_eval.txt`、`results\race_std_eval_daily.csv` |
| `step8_ext_features.py` | race C 組 169 個（40 個爬取）+ 外部組合 → `cache\panel17_ext.parquet`、`results\ext\` |
| `step9_decision_rules.py` | 0/1 決策規則（Top-K、對沖、夜盤、月初、除權息）→ `results\decision_rules.*` |
| `step10_ext_more_models.py` | ext + MLP / kNN / LGB_DEEP、NNLS → `cache\oof17_ext_more.parquet`、`results\ext\ext_more_*` |
| `run_v17.bat` | 一鍵執行 |

## 8. 每天上傳（2026-12-06 追加，`daily_v17.bat`、`daily_v17.py`）

**模型：預設是 LGB_DEEP 單獨**（4.11，2026-12-06 使用者決定）。`daily_v17.bat g` 切回 ext G（LR + LGB）。輸出檔名會帶模型名稱：

- `submission_v17_deep_MMDD.csv`（LGB_DEEP）
- `submission_v17_g_MMDD.csv`（ext G）

報告和模型檔也一樣分開：`report_v17_<model>_MMDD.txt`、`models_live\v17ext_<model>_YYYYMMDD.pkl`。可以同時給兩個選項，例如 `daily_v17.bat nofetch g`。

注意：LGB_DEEP 在 V 期贏 C.LU 3.45 bp/日（NW t 2.14），但贏 ext G 只有 1.60（t 1.73），而且它是看過 V 期結果之後才選的（4.11 的 selection bias）。所以它的優勢要用 11/10 以後的新資料確認。

用法和 race ver 的 `race_daily.bat` 一樣：

1. 早上 **08:01 以後**，從課程網站下載當天的 zip（`data*.zip`），放在「下載」資料夾或 `..\downloads`。
2. 雙擊 `v17\daily_v17.bat`。
3. 上傳 `v17\out\submission_v17_deep_MMDD.csv`（MMDD = 要預測的那天；用 g 時是 `submission_v17_g_MMDD.csv`）。同一個資料夾的 `report_v17_<model>_MMDD.txt` 有 Top50 排名和檢查結果；`pred_v17_<model>_MMDD.csv` 有每支股票的機率和分數。

bat 做的事：

| 步驟 | 程式 | 內容 |
|---|---|---|
| 1 | `..\transformer\update_data.py` | 把早上的 zip 合併進 `..\data`（最後一天是 -1 placeholder = 要預測的那天）|
| 2 | `..\v5\fetch_exdiv.py`、`..\v7\fetch\fetch_night_session.py` | 除權息表、台指期夜盤 |
| 3 | `..\race ver\race_live\fetch_live.py --yahoo`、`--finmind --stale` | race ver 的爬蟲（美股、ADR、費半、產業 ETF、融資融券、借券、當沖），寫到 `race ver\race_live\ext` |
| 4 | `daily_v17.py predict` | 建 feature 表 → 模型 → G → Top25 + 除權息 → 上傳檔 |

步驟 1-3 和 `race_daily.bat` 完全相同。如果當天早上已經跑過 `race_daily.bat`，可以用 `daily_v17.bat nofetch` 只做步驟 4（幾秒到半分鐘）。

### 8.1 時間

- 59 個 feature 裡沒有日經、KOSPI 開盤（那兩個要 08:00 以後才有），用到的外部資料都是前一天晚上以前公布的：美股、ADR、費半、產業 ETF（台北 05:00 收盤）、台指期夜盤（05:00 結束）、FinMind 融資融券 / 借券 / 當沖（前一天約 21:30 公布）。
- 所以只要 zip 下載得到就可以跑；為了和 race ver 一致，建議一樣在 08:01 以後跑。
- 不需要晚上的 bat：模型在早上需要時自動重訓（約 10 秒）。

### 8.2 前置條件

- Python 套件：numpy、pandas、scipy、scikit-learn、lightgbm、pyarrow（bat 會自動檢查，缺了就 pip install）。
- `FINMIND_TOKEN`：和 race ver 用同一個（Windows 環境變數設一次就好）。
- `race ver\race_live\ext` 要存在（race ver 至少跑過一次 `race_daily.bat`）。
- `v17\results\ext\selected_features.json`、`v17\results\ext\stack_weights.csv`（`run_v17.bat ext` 的輸出，已經在資料夾裡）。不需要 `cache\` 裡的大檔案。

### 8.3 模型（全部固定）

- **deep（預設）**：LGB_DEEP 單獨。LightGBM，葉子 63、每片葉子至少 200 個樣本，其他參數和 step4 的 LGB 相同（= step10）。分數 = 當天 100 支裡的排名。
- **g**：ext G，說明如下。

- feature：`results\ext\selected_features.json` 的 59 個。
- base model：LR、LGB，參數和 step4 完全相同。RF、L2B 在 stacking 的權重是 0，不訓練。
- G = 0.235 × 排名(LR) + 0.765 × 排名(LGB)。排名 = 當天 100 支的百分位 − 0.5；權重 = `stack_weights.csv` 最後一列（2026 年：用 2022-2025 的樣本外預測做 NNLS）。
- 訓練資料：2020-03-02 到最後一個有答案的日子。模型存在 `models_live\v17ext_YYYYMMDD.pkl`（YYYYMMDD = 訓練資料的最後一天），之後多了 20 個有答案的交易日（約一個月）就自動重訓；`daily_v17.bat retrain` 可以馬上重訓。
- 0/1：Top50 依 G 排序（同分用股票代號），前 25 名猜 1；除權息當天、前一天、後 1、2 天猜 0。和 race ver、和 4.8 / 4.10 的 backtest 相同。

### 8.4 檢查（FATAL 不寫上傳檔，WARN 照寫但要看）

- FATAL：沒有 -1 placeholder 日（zip 還沒合併）；要預測的日子不是最後一個有答案日的下一個交易日；Top50 的 feature 缺值超過 20%；Top50 不是 50 支；猜 1 的數目不在 15-25。確認是誤報後用 `daily_v17.bat force`。
- WARN：美股資料沒更新到前一個美國交易日；FinMind 資料比最後一個有答案日舊；某個 feature 今天整欄缺值但昨天有。

### 8.5 和 backtest 一致嗎（`python daily_v17.py check [--model g]`，結果在 `results\ext\live_check_<model>.txt`）

**LGB_DEEP（deep）**：

- 用和 backtest 2026 年那一格相同的資料訓練，機率和 `oof17_ext_more` 相同（差 < 2e-8）。2026-01..11-09 的 204 天，0/1 決策 100% 相同，AR 都是 27.24 bp/日。
- 11/10 以後：backtest 的 C 組是缺值，live 用的是真的資料，所以兩者不同。這 17 天 live 是 53.7 bp/日，backtest 是 44.8 bp/日。
- 用 live 的流程跑最近 40 天（每 20 天重訓一次）：live 平均 55.6 bp/日，同期 backtest LGB_DEEP 是 45.0 bp/日。

**ext G（g）**：以下是原本的檢查。

在雲端用 12/03 早上的資料跑過：

1. **feature**：live 程式算的表和 backtest 的表（`panel17_ext`）在 2026-01-01..11-09（204 天，race_std 快照的最後一天）比 59 個 feature + 4 個除權息欄：63 欄全部相同。C 組 169 欄和 `race_live\cache\live_panel.pkl` 在 2026-06..12-03 也全部相同。
2. **模型**：用和 backtest 2026 年那一格相同的資料（2025-12-31 以前）訓練：
   - LGB 機率和 `oof17_ext` 相同（差 < 1e-13）；LR 差 < 0.001，是 solver 的數值誤差。
   - 0/1 決策在 204 天 × 50 支裡有 99.96% 相同（2 天各差 1 支）。
   - AR 是 live 24.70 bp/日，backtest 24.73 bp/日。
3. **11/10 以後**：backtest 的 C 組是缺值（快照只到 11/09），live 用真的資料，所以兩者不同。這 17 天 live 的 AR 是 59.8 bp/日，backtest 是 35.2 bp/日；天數太少，不代表 live 比較好，只代表 live 有用到新資料。
4. **live 的流程**：最近 40 個有答案日（2026-10-05..12-02），每天只用前一天以前的資料、每 20 天重訓一次。live 平均 51.4 bp/日，同期 backtest ext G 是 36.9 bp/日（差異來自 11/10 以後 backtest 的 C 組缺值，和模型比較新）。

`check` 需要 `cache\panel17_ext.parquet` 和 `cache\oof17_ext.parquet`。這兩個檔案沒有複製到筆電，要先跑 `run_v17.bat ext` 重建。

### 8.6 12/03 的測試輸出（`out\test_1203\`）

- deep 和 g 都是 24 個 1。兩者在 50 支裡有 44 支的 0/1 相同。
- 原本 G 版本的說明如下：

- 用的是 12/03 早上的資料。預測 2026-12-03：24 個 1（Top25 裡的 2345 因為除權息改成 0）。
- 出現 1 個 WARN：FinMind 12/02 的當沖資料（`TaiwanStockDayTrading`）當時只有空白和 0 的 row，所以 `C__daytrade_imb` 和 `xr_kx_dt_imb_x_intra` 整欄缺值，LGB 會照缺值處理。race ver 用的是同一份資料。晚上 FinMind 補齊後，隔天會自動用到完整資料。

### 8.7 檔案

| 檔案 | 內容 |
|---|---|
| `daily_v17.bat` | 每天早上執行（選項：`accept`、`nofetch`、`force`、`retrain`、`g`）|
| `daily_v17.py` | `predict`（每天）、`check`（和 backtest 比）|
| `models_live\` | 固定模型（`v17ext_deep_*` 或 `v17ext_g_*`），每 20 個交易日重訓 |
| `cache\live17_panel.pkl` | live 的 feature 表（輸入檔沒變就直接讀）|
| `out\` | `submission_v17_<model>_MMDD.csv`（上傳）、`report_v17_<model>_MMDD.txt`、`pred_v17_<model>_MMDD.csv` |
| `results\ext\live.log` | 每次執行的紀錄 |
