# 預測電影分數：Keras 矩陣分解模型 Notebook 設計說明

---

## Goal

建立一個以 **Keras 為主** 的單一 Jupyter Notebook，使用 **矩陣分解 (Matrix Factorization)** 模型，利用 `UserID` 與 `MovieID` 來預測使用者對電影的評分 `Rating`，並以 **MAE (Mean Absolute Error)** 作為主要評估指標。

---

## Data Structure and Submission Format

### 資料來源與檔案

- 主資料檔：`movieRating.csv`（已提供）
- 無額外 sample submission 檔案，本作業的「測試集」為從同一資料中切分出的 20% 資料，用於 **評估 MAE**，並非對外提交平台。

### 欄位說明（依實際資料檢查）

資料集約有 **90 萬筆紀錄**，包含以下欄位：

1. `TrainDataID`
   - 類型：整數
   - 角色：**列的唯一識別碼 (row id)**，不作為訓練特徵。
2. `UserID`
   - 類型：整數
   - 範圍：約 1 ~ 6040，約 6,000 位使用者。
   - 角色：**特徵之一**，用來代表使用者。
3. `MovieID`
   - 類型：整數
   - 範圍：約 1 ~ 3952，約 3,600 部電影。
   - 角色：**特徵之一**，用來代表電影。
4. `Rating`
   - 類型：整數
   - 取值範圍：1 ~ 5
   - 角色：**預測目標 (label)**，使用者對電影的評分。

### 資料特性與注意事項

- 資料是「**依使用者排序**」的，亦即同一位使用者的評分記錄會連續出現。
- 作業提示強調：**在切分訓練／測試集之前，一定要先做 shuffle**，避免因排序帶來的偏差。
- 不需要外部測試檔，本 Notebook 內部使用 80% / 20% 的隨機切分來做訓練與驗證。

### Submission Format

- 本作業 **沒有** 平台 submission 檔需求。
- Notebook 的最終重點為：
  - 在測試集上計算並回報 **MAE**。
  - 可以額外輸出測試集的預測結果（例如存成 `predictions.csv`），但這不是作業強制要求。

---

## Overview of Steps

1. 讀取與初步檢視資料（pandas）
2. 清理資料與基本統計檢查
3. 將資料 **隨機打亂 (shuffle)**，並切分為訓練集 80% / 測試集 20%
4. 準備矩陣分解模型輸入格式（user/movie integer id → index 編碼）
5. 使用 Keras 建立矩陣分解模型（Embedding + dot product）
6. 訓練模型並監控訓練過程
7. 在測試集計算 MAE，並觀察預測結果分佈
8. 視覺化與結果說明

---

# Step 1. 資料讀取與初步檢視

### Objective

將 `movieRating.csv` 載入為 DataFrame，確認欄位結構與基本統計，以確保後續處理方向正確。

### Instructions

1. 在 Notebook 起始處載入必要套件，例如：
   - 資料處理：pandas, numpy
   - 建模：tensorflow / keras
   - 資料切分與評估：scikit-learn（例如 `train_test_split`, `mean_absolute_error`）
2. 使用 pandas 將 `movieRating.csv` 讀入為 DataFrame。
3. 檢查：
   - 資料列數與欄位名稱
   - 各欄位的資料型態（尤其確認 `UserID`, `MovieID`, `Rating` 為整數或可轉為整數）
   - 缺失值情況（例如使用 `isna().sum()`）
4. 簡單查看前幾列與描述統計（例如評分的平均值、標準差，以及不同欄位的大致範圍）。

### Requirements / Tools

- `pandas`：用來讀取與檢視 CSV。
- 確認 `Rating` 的值在 1~5 之間。

### Expected Output

✅ `df_raw` — 原始電影評分資料 DataFrame，包含 `TrainDataID`, `UserID`, `MovieID`, `Rating` 四欄。

---

# Step 2. 資料清理與欄位處理

### Objective

整理資料欄位，移除不必要特徵，並確認沒有不合理的數值或缺失。

### Instructions

1. 將 `TrainDataID` 保留為索引資訊或直接丟棄，**不作為模型輸入特徵**。
2. 確認 `UserID`, `MovieID`, `Rating` 是否有缺失值：
   - 若有缺失值，可選擇：
     - 丟棄該筆紀錄（通常資料量充足時可行），或
     - 用合理方式補值（但對 Rating 通常不建議補值，建議捨棄該筆）。
3. 確認評分範圍：
   - 若有超出 1~5 的值，需要檢查資料；如為錯誤資料則考慮排除。
4. 生成一個處理過的 DataFrame，例如命名為 `df`，只保留 `UserID`, `MovieID`, `Rating`。

### Requirements / Tools

- pandas DataFrame 操作：欄位刪除、缺失值處理。

### Expected Output

✅ `df` — 清理後只包含 `UserID`, `MovieID`, `Rating` 的乾淨資料集。

---

# Step 3. 隨機打亂資料並切分訓練／測試集

### Objective

依提示先將資料 **隨機打亂**，再做 80% / 20% 的切分，避免因排序（按使用者）帶來的偏差。

### Instructions

1. 對 `df` 做隨機打亂：
   - 使用固定的 random seed（例：`42`），以便結果可重現。
   - 例如可用 DataFrame 的隨機抽樣方式或其他 shuffle 方法。
2. 將打亂後的資料切分為：
   - `X_train`, `X_test`：包含 `UserID` 與 `MovieID`
   - `y_train`, `y_test`：對應的 `Rating`
3. 切分比例：
   - 訓練集：80%
   - 測試集：20%
4. 確認：
   - 切分後的資料筆數是否正確。
   - 訓練集與測試集的評分分佈是否大致相似（避免極端分佈差異）。

### Requirements / Tools

- 可以使用 `sklearn.model_selection.train_test_split` 或 pandas 自行切分。
- 需設定 `random_state` 確保實驗可重現。

### Expected Output

✅ `X_train`, `X_test`, `y_train`, `y_test` — 已打亂且切分好的訓練與測試資料。

---

# Step 4. 將 UserID / MovieID 映射為連續索引

### Objective

為了在 Keras 中使用 Embedding 層，需要將 `UserID` 與 `MovieID` 映射成 **從 0 開始的連續整數索引**。

### Instructions

1. 從完整資料（或至少訓練資料）中取得：
   - 所有獨特的使用者 ID 集合。
   - 所有獨特的電影 ID 集合。
2. 建立對應字典：
   - `user_id_to_index`：將原始 `UserID` 映射到 `[0, num_users-1]`
   - `movie_id_to_index`：將原始 `MovieID` 映射到 `[0, num_movies-1]`
3. 將 `X_train`, `X_test` 中的 `UserID`, `MovieID` 分別轉換為對應的索引欄位，例如：
   - `user_idx_train`, `movie_idx_train`
   - `user_idx_test`, `movie_idx_test`
4. 記錄：
   - `num_users`
   - `num_movies`
   - 這兩個值將會用在 Embedding 層的 `input_dim`。

### Requirements / Tools

- pandas / numpy 用於 ID 映射。
- 注意：**測試集中的 ID 必須皆出現在訓練集映射中**；由於此資料是同一集合隨機切分，一般不會出現新 ID。

### Expected Output

✅ `user_idx_train`, `movie_idx_train`, `user_idx_test`, `movie_idx_test`, `num_users`, `num_movies` — 可直接餵給 Keras Embedding 的整數索引與相關統計。

---

# Step 5. 建立 Keras 矩陣分解模型結構

### Objective

使用 Keras 建立一個 **矩陣分解模型**，透過 user / movie Embedding 的內積來預測 Rating。

### Instructions

1. 選擇框架：
   - 建議使用 `tensorflow.keras`（或安裝的 Keras 版本）。
2. 定義模型輸入：
   - 一個代表 `user` 的整數輸入（shape 為 `(None, 1)`）。
   - 一個代表 `movie` 的整數輸入（shape 為 `(None, 1)`）。
3. 定義 Embedding 層：
   - `user_embedding`：
     - `input_dim = num_users`
     - `output_dim = latent_dim`（例如 32 或 50，可調整）
   - `movie_embedding`：
     - `input_dim = num_movies`
     - `output_dim = latent_dim`（需與 user 相同維度）
4. 將 Embedding 輸出展平成向量（若 Embedding 輸出是 2D，可能需要 Flatten）。
5. 使用 **dot product** 將 user 與 movie 的向量結合，產生一個標量預測：
   - 內積代表該使用者與電影的相容程度。
6. 選擇是否加入 bias：
   - 使用者偏差（user bias）
   - 電影偏差（movie bias）
   - 全域平均評分（global bias）
   - 這些可視為額外 Dense 或 Embedding + 加總層。
7. 決定輸出層：
   - 輸出為一個實數（Rating 預測）。
   - 可不加 activation，或使用適合的 activation（例如線性輸出後再手動 clip 到 1~5）。

### Requirements / Tools

- Keras Functional API 或 Sequential API。
- `latent_dim` 作為可調整超參數（例如 16, 32, 64）。

### Expected Output

✅ `model` — 定義完成但尚未訓練的 Keras 矩陣分解模型。

---

# Step 6. 模型編譯與訓練設定

### Objective

選擇適當的 loss、optimizer 與 metrics，並設定訓練過程的超參數。

### Instructions

1. 模型編譯：
   - `loss`：
     - 可以使用 `mean_squared_error` 或 `mean_absolute_error`。
     - 雖然評估指標是 MAE，但訓練時用 MSE 有時收斂較穩定；可視情況選擇。
   - `optimizer`：
     - 例如 `Adam`，並設定合適的學習率。
   - `metrics`：
     - 至少包含 `mean_absolute_error`，方便監控 MAE。
2. 設定訓練參數：
   - `batch_size`（例如 1024 或 4096，可依硬體調整）
   - `epochs`（例如 10~30 視收斂情況而定）
   - 可以使用 `validation_data` 或 `validation_split`：
     - 這裡建議直接用 `X_test`, `y_test` 做 validation，或者再從訓練集中切一部分作為 validation。
3. 加入適當的 callback（選擇性）：
   - `EarlyStopping`：避免過度訓練
   - `ModelCheckpoint`：保存最佳權重

### Requirements / Tools

- `model.compile`, `model.fit`。
- 若使用 GPU，注意 batch 大小對記憶體的影響。

### Expected Output

✅ 已編譯的 Keras 模型，可以呼叫 `fit` 進行訓練；訓練過程中會顯示 loss 和 MAE 的變化。

---

# Step 7. 訓練模型並觀察訓練歷程

### Objective

對訓練資料進行模型訓練，並觀察訓練集與驗證集上 loss / MAE 的變化，以確認模型是否有學習效果與過擬合情形。

### Instructions

1. 使用訓練資料：
   - 輸入為 `(user_idx_train, movie_idx_train)`。
   - 標籤為 `y_train`。
2. 在 `fit` 時加入：
   - `validation_data=( (user_idx_test, movie_idx_test), y_test )`
   - 或預先從訓練集中切出 validation set。
3. 儲存訓練歷程（history 物件）：
   - 後續可用來繪圖觀察 loss / MAE。
4. 記錄：
   - 每個 epoch 的訓練 MAE 與驗證 MAE。
   - 最佳驗證 MAE 是多少。

### Requirements / Tools

- Keras 訓練 API。
- 可以透過 `history.history` 取得指標。

### Expected Output

✅ `history` 物件與訓練完成的矩陣分解模型；可得知最佳驗證 MAE 表現。

---

# Step 8. 在測試集上評估與計算 MAE

### Objective

使用訓練完成的模型對測試集做預測，並計算實際的 **MAE** 作為作業要求的主要數值評估。

### Instructions

1. 使用模型對測試資料進行預測：
   - 輸入 `(user_idx_test, movie_idx_test)`，輸出為預測評分向量。
2. 視需要，將預測結果：
   - 限制在 1~5 範圍內（例如 clip）。
3. 使用評估指標：
   - `mean_absolute_error(y_test, y_pred)` 計算 MAE。
4. 額外可比較：
   - 使用簡單基準模型（例如「全部預測為訓練集平均評分」）得到的 MAE，與矩陣分解模型進行比較，確認模型有實質提升。

### Requirements / Tools

- scikit-learn 的 `mean_absolute_error`。
- numpy 的 clip 函數（或手動限制）。

### Expected Output

✅ `test_mae` — 模型在測試集上的 MAE 數值。  
✅ （選擇性）`baseline_mae` — 基準模型 MAE，用於比較。

---

# Step 9. 預測結果與錯誤分析（選擇性但建議）

### Objective

透過觀察實際 vs 預測評分，了解模型錯誤分佈，找出可能改進方向。

### Instructions

1. 建立一個包含以下欄位的 DataFrame：
   - `UserID`, `MovieID`, `Rating`（真實值）
   - `PredRating`（模型預測值）
   - `AbsError = |Rating - PredRating|`
2. 檢查：
   - 哪些樣本誤差較大（AbsError 最大的幾筆）。
   - 某些使用者或電影是否特別難以預測（平均誤差較高）。
3. 分析錯誤分佈：
   - 繪製 `AbsError` 的直方圖或盒鬚圖。
   - 觀察在不同真實評分（1~5）下的平均預測誤差。

### Requirements / Tools

- pandas 合併與計算欄位。
- matplotlib 用於繪圖。

### Expected Output

✅ `df_results` — 包含真實與預測評分的結果表，附帶絕對誤差。  
✅ 若干圖表，顯示誤差分佈與潛在模式。

---

# Reporting / Visualization (Optional)

### What to include

在 Notebook 的最後加入一段簡短報告與視覺化，內容可以包含：

1. **訓練歷程圖**
   - epoch vs training MAE
   - epoch vs validation MAE
   - 判斷是否過擬合／欠擬合。
2. **誤差分佈圖**
   - 測試集 `AbsError` 的直方圖。
   - 以真實評分為 x 軸、平均誤差為 y 軸的條狀圖。
3. **文字說明**
   - 最佳測試集 MAE 數值。
   - 與基準模型比較的結果。
   - 對模型表現的簡短評論（例如：在哪些情況下表現較好或較差）。
   - 未來可能的改進方向（例如加入使用者或電影的額外特徵、使用更複雜的模型等）。

✅ Output: `report_section` — Notebook 末尾的一段圖表與文字說明區塊。

---

# Technical Notes

- **Language:** Python
- **Libraries:**
  - `pandas`, `numpy`
  - `tensorflow.keras` 或 `keras`
  - `scikit-learn`（用於切分資料與計算 MAE）
  - `matplotlib`（與可能的 `seaborn`）用於視覺化
- **Reproducibility:**
  - 在整個 Notebook 中固定 random seed（例如 42），包含：
    - numpy
    - tensorflow
    - train/test split
  - 記錄主要超參數（embedding 維度、batch size、epochs 等）。
- **Coding style:**
  - 建議分成多個小段落／函式來實作（例如建立映射函式、建立模型函式等）。
  - 在關鍵步驟加上註解，說明其目的與理由（尤其是 shuffle 與 ID 映射）。

---

# Deliverables

- **單一 Jupyter Notebook**，內含：
  - 資料載入與清理流程。
  - 資料隨機打亂與 80% / 20% 訓練／測試切分。
  - ID 映射與矩陣分解模型構建（Keras）。
  - 模型訓練過程與訓練／驗證 MAE 曲線。
  - 測試集 MAE 計算與簡單報告。
  - （選擇性）誤差分析與視覺化。
- **指標與結果：**
  - 測試集 MAE 數值（至少要在 Notebook 中清楚顯示）。
  - （選擇性）與基準模型 MAE 比較。
