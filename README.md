<div align="center">

<!-- ===================================================================== -->
<!--               HERO ANIMATED BANNER (REPOSITORY-HOSTED SVG)            -->
<!-- ===================================================================== -->
<img src="assets/hero-banner.svg" alt="VisioAI — Automated Model Evaluation Framework" width="100%" />

<br/>

<!-- ===================================================================== -->
<!--                  LIVE DEPLOYMENT CTA & STATUS BADGES                  -->
<!-- ===================================================================== -->
<p align="center">
  <a href="https://automated-model-evaluation-framewor.vercel.app/">
    <img src="https://img.shields.io/badge/%F0%9F%9A%80_LIVE_WEB_APPLICATION-VERCEL_FRONTEND-2563EB?style=for-the-badge&logo=vercel&logoColor=white" alt="Live Web Application on Vercel" />
  </a>
  <a href="https://automated-model-evaluation-framework.onrender.com/health">
    <img src="https://img.shields.io/badge/%E2%9A%A1_BACKEND_API_HEALTH-RENDER_LIVE-10B981?style=for-the-badge&logo=render&logoColor=white" alt="Render Backend Health Check" />
  </a>
  <a href="https://automated-model-evaluation-framework.onrender.com/docs">
    <img src="https://img.shields.io/badge/%F0%9F%93%96_OPENAPI_SWAGGER_DOCS-FASTAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI Swagger Docs" />
  </a>
</p>

<!-- ===================================================================== -->
<!--                TWO-ROW FOR-THE-BADGE TECHNOLOGY STACK                 -->
<!-- ===================================================================== -->
<p align="center">
  <a href="#-1-enterprise-automl-features--pipeline-highlights"><img src="https://img.shields.io/badge/PYTHON-3.11_%7C_3.14-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" /></a>
  <a href="#-3-tech-stack--project-structure"><img src="https://img.shields.io/badge/REACT_%2B_TYPESCRIPT-18.3-61DAFB?style=for-the-badge&logo=react&logoColor=0F172A" alt="React + TypeScript" /></a>
  <a href="#-3-tech-stack--project-structure"><img src="https://img.shields.io/badge/VITE-5.4-646CFF?style=for-the-badge&logo=vite&logoColor=white" alt="Vite 5.4" /></a>
  <a href="#-3-tech-stack--project-structure"><img src="https://img.shields.io/badge/TAILWIND_CSS-3.4-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white" alt="Tailwind CSS" /></a>
  <a href="#%EF%B8%8F-2-dual-track-engine--randomizedsearchcv-hyperparameter-tuning"><img src="https://img.shields.io/badge/SCIKIT--LEARN-1.3%2B-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" /></a>
  <a href="#%EF%B8%8F-2-dual-track-engine--randomizedsearchcv-hyperparameter-tuning"><img src="https://img.shields.io/badge/XGBOOST_%7C_LIGHTGBM_%7C_CATBOOST-ENSEMBLE-10B981?style=for-the-badge&logo=apachespark&logoColor=white" alt="XGBoost | LightGBM | CatBoost" /></a>
</p>
<p align="center">
  <a href="#%EF%B8%8F-2-dual-track-engine--randomizedsearchcv-hyperparameter-tuning"><img src="https://img.shields.io/badge/RANDOMIZEDSEARCHCV-5--FOLD_CV-8B5CF6?style=for-the-badge&logo=scipy&logoColor=white" alt="RandomizedSearchCV (5-Fold)" /></a>
  <a href="#-4-shap-explainability-benchmarks--pytest-qa"><img src="https://img.shields.io/badge/SHAP-EXPLAINABILITY-EC4899?style=for-the-badge&logo=plotly&logoColor=white" alt="SHAP Explainability" /></a>
  <a href="#-4-shap-explainability-benchmarks--pytest-qa"><img src="https://img.shields.io/badge/PYTEST-QA_SUITE-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="PyTest QA Suite" /></a>
  <a href="#%EF%B8%8F-2-dual-track-engine--randomizedsearchcv-hyperparameter-tuning"><img src="https://img.shields.io/badge/SYMBOLIC_ENGINE-183_DOMAIN_RULES-F59E0B?style=for-the-badge&logo=databricks&logoColor=white" alt="183 Domain Rules" /></a>
</p>

<!-- ===================================================================== -->
<!--                         QUICK-JUMP NAVIGATION                         -->
<!-- ===================================================================== -->
<p align="center">
  <a href="#-1-enterprise-automl-features--pipeline-highlights"><b>✨ Core Features</b></a> &nbsp;•&nbsp;
  <a href="#%EF%B8%8F-2-dual-track-engine--randomizedsearchcv-hyperparameter-tuning"><b>🏗️ Dual-Track &amp; Tuning</b></a> &nbsp;•&nbsp;
  <a href="#-3-tech-stack--project-structure"><b>🛠️ Architecture &amp; API</b></a> &nbsp;•&nbsp;
  <a href="#-4-shap-explainability-benchmarks--pytest-qa"><b>🔍 SHAP &amp; Benchmarks</b></a> &nbsp;•&nbsp;
  <a href="#-5-societal-contribution--impact"><b>🌍 Societal Impact</b></a> &nbsp;•&nbsp;
  <a href="#-6-local-setup--cloud-deployment"><b>🚀 Quick Start</b></a>
</p>

<br/>

<!-- ===================================================================== -->
<!--               ANIMATED KPI METRICS STRIP (HOSTED SVG)                 -->
<!-- ===================================================================== -->
<img src="assets/metrics-strip.svg" alt="VisioAI Key Performance Metrics Strip" width="100%" />

</div>

---

## ✨ 1. Enterprise AutoML Features & Pipeline Highlights

**VisioAI (Automated Model Evaluation Framework — AMEF / AURORA)** is an end-to-end, domain-agnostic **Hybrid Automated Machine Learning Framework** engineered for tabular CSV classification and regression datasets. Rather than relying on dataset-specific scripts or brute-force trial and error, VisioAI automates every stage from raw CSV sanitization to game-theoretic feature explainability:

| Pipeline Stage | Core Capability | Technical Execution Summary |
| :--- | :--- | :--- |
| **🧹 1. Automated Preprocessing Engine** | **100+ Deterministic Sanitization & Feature Rules** | Profiles every feature column (`df.columns[:-1]`) across 40+ statistical metrics (missing ratio, cardinality, skewness, kurtosis, IQR outliers, Shannon entropy, regex domain patterns) through a **4-Layer Cascade**: Symbolic Rule Engine $\rightarrow$ `NeuralOracle` (XGBoost + LightGBM soft-voting fallback) $\rightarrow$ `SafetyValidator` $\rightarrow$ Conservative Fallback. Generates `reports/preprocessing_report.csv` and `preprocessed/preprocessed_dataset.csv`. |
| **📊 2. Empirical Track (Track A)** | **16 Machine Learning Algorithm Benchmarks** | Trains **15 Classification Models** (`Decision Tree`, `Naive Bayes`, `Random Forest`, `XGBoost`, `CatBoost`, `AdaBoost`, `Gradient Boosting`, `HistGradientBoosting`, `LightGBM`, `Logistic Regression`, `KNN`, `SVM`, `LDA`, `QDA`, `MLP`) plus **`Linear Regression`** on an 80/20 stratified train-test split, ranking all candidates by **Accuracy, Precision, Recall, and F1-Score** (or **MAE, MSE, RMSE, $R^2$**) to select **Model A**. |
| **🧠 3. Symbolic Track (Track B)** | **183 Domain Meta-Rules (`100 CLS / 83 REG`)** | Evaluates dataset-level structural meta-features ($N/p$ dimensionality ratio, categorical-to-numeric balance, high-cardinality ratios, rare category prevalence, class imbalance, skewness, outlier density) across **100 classification rules** and **83 regression rules** to recommend **Model B** with human-readable rule explanations and recommendation scores. |
| **⚖️ 4. Dual-Track Comparator Arena** | **Empirical Champion vs. Symbolic Champion** | Trains the rule-recommended **Model B** to measure its empirical predictive performance, then compares **Model A** (Track A) head-to-head against **Model B** (Track B) to crown the overall champion model. |
| **🎯 5. Hyperparameter Optimization** | **`RandomizedSearchCV` with 5-Fold Stratified CV** | Optimizes selected models across tailored hyperparameter search spaces (`n_iter=20`, `cv=5` via `StratifiedKFold`, `scoring="f1_weighted"`) to maximize generalization and control overfitting, saving tuned `.pkl` models and `LabelEncoder` mappings. |
| **🔍 6. Explainable AI (XAI)** | **SHAP Feature Attribution & 5-Fold Verification** | Validates final model stability across 5 stratified folds (reporting Fold Accuracies, Mean $\mu$, and Standard Deviation $\sigma$) and generates **SHAP (SHapley Additive exPlanations)** summary plots (`reports/shap_summary.png` at 300 DPI). |

---

## 🏗️ 2. Dual-Track Engine & RandomizedSearchCV Hyperparameter Tuning

<div align="center">

<!-- ===================================================================== -->
<!--        ANIMATED DUAL-TRACK ARCHITECTURE PIPELINE (HOSTED SVG)         -->
<!-- ===================================================================== -->
<img src="assets/architecture-pipeline.svg" alt="VisioAI Dual-Track AutoML System Architecture & Live Dataflow" width="100%" />

</div>

<br/>

VisioAI eliminates the blind spots of traditional single-path AutoML by running a **Dual-Track Discovery Engine** where **Track A (16 Empirical ML Models)** and **Track B (183 Symbolic Rules: 100 Classification + 83 Regression)** converge through **`RandomizedSearchCV` (`cv=5` Stratified Cross-Validation)** into the **Dual-Track Comparator**, **SHAP Explainability**, and the **Live Interactive Dashboard**:

- **Live Frontend Workspace (Vercel)**: [https://automated-model-evaluation-framewor.vercel.app/](https://automated-model-evaluation-framewor.vercel.app/)
- **Live Backend Health Check (Render)**: [https://automated-model-evaluation-framework.onrender.com/health](https://automated-model-evaluation-framework.onrender.com/health)

### 🎯 Why `RandomizedSearchCV` with 5-Fold Stratified Cross-Validation (`cv=5`)?

1. **Efficient High-Dimensional Search (`RandomizedSearchCV`, `n_iter=20`)**:
   - Exhaustive `GridSearchCV` scales combinatorially ($O(\prod |P_i|)$), creating severe compute bottlenecks when tuning multi-parameter gradient-boosted ensembles (`XGBoost`, `LightGBM`, `CatBoost`, `Random Forest`).
   - `RandomizedSearchCV` samples **20 diverse hyperparameter combinations** (`n_iter=20`, `random_state=42`) across continuous and discrete parameter distributions, reaching near-optimal performance in a fraction of exhaustive grid search time.
2. **Overfitting Prevention via 5-Fold `StratifiedKFold`**:
   - Each sampled parameter set is evaluated across **5 stratified folds** (`StratifiedKFold(n_splits=min(5, min_class_count), shuffle=True, random_state=42)`) optimizing **`scoring="f1_weighted"`**.
   - Preserves exact class ratios across every fold so hyperparameters generalize across the full data distribution rather than overfitting a single validation split.
3. **Reproducible Model & Encoder Persistence**:
   - Target labels are deterministically encoded with `LabelEncoder`, features are aligned via one-hot encoding (`pd.get_dummies`) and median imputation, and the refitted best estimator (`random_search.best_estimator_`) is persisted via `joblib` to `models/tuned_{stage}_{model_name}.pkl`.

<details>
<summary><b>🔬 Click to Expand: Dual-Engine Rule vs. Empirical Comparison &amp; All 16 ML Hyperparameter Search Spaces</b></summary>

<br/>

#### ⚖️ Track A (Empirical Benchmark) vs. Track B (Symbolic Rule Engine)

| Dimension | Track A: Empirical ML Arena (`Approach 1`) | Track B: Symbolic Meta-Rule Engine (`Approach 2`) |
| :--- | :--- | :--- |
| **Selection Mechanism** | Brute-force empirical training of all candidate estimators on an 80/20 stratified train-test split. | Zero-shot meta-feature evaluation across **183 domain rules** (**100 Classification Rules** + **83 Regression Rules**). |
| **Primary Signal** | Measured holdout predictive metrics (`Accuracy`, `Precision`, `Recall`, `F1 Score` / `MAE`, `MSE`, `RMSE`, `R2 Score`). | Cumulative weighted rule score (`recommendation_score`) + human-readable structural `reasons`. |
| **Dataset Meta-Features Inspected** | Direct gradient/tree/kernel optimization on encoded feature matrix $X$ and target vector $y$. | Sample-to-feature ratio ($N/p$), categorical-to-numeric ratio, high-cardinality columns ($\ge 20$ levels), rare categories ($<1\%$), skewness, outlier density, and class imbalance. |
| **Verification & Convergence** | Produces **Model A** $\rightarrow$ tuned via 5-Fold `RandomizedSearchCV`. | Recommends **Model B** $\rightarrow$ trained & tuned via 5-Fold `RandomizedSearchCV` $\rightarrow$ compared head-to-head against **Model A**. |

#### 📊 Complete Catalog of 16 ML Models & `RandomizedSearchCV` Search Grids

| # | Model Name | Family | Estimator Class | Hyperparameter Search Space (`n_iter=20`, `cv=5`) | Artifact Path |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Decision Tree** | Tree | `DecisionTreeClassifier` | `criterion`: `["gini", "entropy", "log_loss"]`, `max_depth`: `[None, 5, 10, 15, 20]`, `min_samples_split`: `[2, 5, 10, 20]`, `min_samples_leaf`: `[1, 2, 4, 8]` | `models/decision_tree.pkl` |
| **2** | **Naive Bayes** | Probabilistic | `GaussianNB` | `var_smoothing`: `[1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6]` | `models/naive_bayes.pkl` |
| **3** | **Random Forest** | Bagging Ensemble | `RandomForestClassifier` | `n_estimators`: `[100, 200, 300, 500]`, `criterion`: `["gini", "entropy", "log_loss"]`, `max_depth`: `[None, 5, 10, 15, 20]`, `min_samples_split`: `[2, 5, 10]`, `min_samples_leaf`: `[1, 2, 4]` | `models/random_forest.pkl` |
| **4** | **XGBoost** | Gradient Boosting | `XGBClassifier` | `n_estimators`: `[100, 200, 300]`, `max_depth`: `[3, 5, 7, 10]`, `learning_rate`: `[0.01, 0.05, 0.1, 0.2]`, `subsample`: `[0.7, 0.8, 1.0]`, `colsample_bytree`: `[0.7, 0.8, 1.0]` | `models/xgboost.pkl` |
| **5** | **CatBoost** | Categorical Boosting | `CatBoostClassifier` | `iterations`: `[100, 200, 300]`, `depth`: `[4, 6, 8, 10]`, `learning_rate`: `[0.01, 0.05, 0.1, 0.2]`, `l2_leaf_reg`: `[1, 3, 5, 7]` | `models/catboost.pkl` |
| **6** | **AdaBoost** | Adaptive Boosting | `AdaBoostClassifier` | `n_estimators`: `[50, 100, 200, 300]`, `learning_rate`: `[0.01, 0.05, 0.1, 0.5, 1.0]` | `models/adaboost.pkl` |
| **7** | **Gradient Boosting** | Gradient Boosting | `GradientBoostingClassifier` | `n_estimators`: `[100, 200, 300]`, `learning_rate`: `[0.01, 0.05, 0.1, 0.2]`, `max_depth`: `[3, 5, 7]`, `subsample`: `[0.7, 0.8, 1.0]` | `models/gradient_boosting.pkl` |
| **8** | **HistGradientBoosting** | Histogram Boosting | `HistGradientBoostingClassifier` | `max_iter`: `[100, 200, 300]`, `learning_rate`: `[0.01, 0.05, 0.1, 0.2]`, `max_depth`: `[None, 5, 10, 15]`, `min_samples_leaf`: `[10, 20, 30, 50]` | `models/hist_gradient_boosting.pkl` |
| **9** | **LightGBM** | Leaf-Wise Boosting | `LGBMClassifier` | `n_estimators`: `[100, 200, 300]`, `learning_rate`: `[0.01, 0.05, 0.1, 0.2]`, `num_leaves`: `[15, 31, 63, 127]`, `max_depth`: `[-1, 5, 10, 15]` | `models/lightgbm.pkl` |
| **10** | **Logistic Regression** | Linear Classifier | `LogisticRegression` | `C`: `[0.01, 0.1, 1.0, 10.0, 100.0]`, `solver`: `["lbfgs", "liblinear", "saga"]`, `max_iter`: `[500, 1000, 2000]` | `models/logistic_regression.pkl` |
| **11** | **KNN** | Instance-Based | `KNeighborsClassifier` | `n_neighbors`: `[3, 5, 7, 9, 11, 15]`, `weights`: `["uniform", "distance"]`, `metric`: `["euclidean", "manhattan", "minkowski"]` | `models/knn.pkl` |
| **12** | **SVM** | Kernel Margin | `SVC` | `C`: `[0.1, 1.0, 10.0, 50.0]`, `kernel`: `["linear", "rbf", "poly", "sigmoid"]`, `gamma`: `["scale", "auto"]` | `models/svm.pkl` |
| **13** | **LDA** | Discriminant | `LinearDiscriminantAnalysis` | `solver`: `["svd", "lsqr", "eigen"]` | `models/lda.pkl` |
| **14** | **QDA** | Discriminant | `QuadraticDiscriminantAnalysis` | `reg_param`: `[0.0, 0.01, 0.05, 0.1, 0.2, 0.5]` | `models/qda.pkl` |
| **15** | **Multi Layer Perceptron** | Neural Network | `MLPClassifier` | `hidden_layer_sizes`: `[(64,), (128,), (100, 50), (128, 64)]`, `activation`: `["relu", "tanh"]`, `alpha`: `[0.0001, 0.001, 0.01]`, `learning_rate`: `["constant", "adaptive"]` | `models/mlp.pkl` |
| **16** | **Linear Regression** | Linear Regressor | `LinearRegression` | Evaluated via `MAE`, `MSE`, `RMSE`, and `R2 Score` alongside 83 regression rules | `models/linear_regression.pkl` |

</details>

---

## 🛠️ 3. Tech Stack & Project Structure

VisioAI is architected around a modular Python AutoML engine (`src/`), an asynchronous FastAPI service bridge (`api.py`), a CLI orchestrator (`run.py`), and a 9-page React 18 + TypeScript + Tailwind CSS web workspace (`frontend/`):

```text
VisioAI — Automated_ML_Model/
├── assets/                                 # 🎨 Custom Animated SVG Architecture & Hero Graphics
│   ├── hero-banner.svg                     #    Futuristic animated dark-mode hero showcase banner
│   ├── metrics-strip.svg                   #    Animated 5-card KPI & telemetry showcase strip
│   └── architecture-pipeline.svg           #    Animated dual-track system dataflow diagram
├── run.py                                  # 🖥️ CLI Pipeline Orchestrator (7-Stage End-to-End Execution)
├── api.py                                  # ⚡ FastAPI REST Server (Endpoints + Async Background Job Runner)
├── requirements.txt                        # 📦 Production Python Dependencies
│
├── src/
│   ├── core/                               # 🧠 Core Preprocessing & Profiling Engine
│   │   ├── preprocessor.py                 #    IntelligentPreprocessor (4-Layer Symbolic → Neural → Safety → Fallback)
│   │   ├── actions.py                      #    50+ PreprocessingAction & ActionCategory enum definitions
│   │   ├── column_profiler.py              #    ColumnProfiler (distributions, histograms, IQR outlier diagnostics)
│   │   ├── robust_parser.py                #    RobustCSVParser (chardet encoding & delimiter auto-detection)
│   │   ├── executor.py                     #    DataFrame transformation execution engine
│   │   ├── explainer.py                    #    Human-readable preprocessing decision explanations
│   │   └── pipeline_exporter.py            #    Standalone Python preprocessing pipeline exporter
│   ├── features/                           # 📐 Statistical Meta-Feature Extraction (minimal, enhanced, meta)
│   ├── neural/                             # 🤖 Pre-Trained ML Meta-Classifier Fallback (XGBoost + LightGBM Oracle)
│   ├── symbolic/                           # 📜 100+ Deterministic Preprocessing & Sanitization Rules
│   ├── model_selection/                    # ⚖️ Dual-Track Rule Selector (183 Rules) & RandomizedSearchCV Tuner
│   ├── training/                           # ⚡ 16 Standardized ML Model Trainers (train_*.py)
│   ├── evaluation/                         # 📈 5-Fold Stratified Cross-Validation (cross_validation.py)
│   ├── explainability/                     # 🔍 SHAP Summary Plot Generator (shap_explainer.py)
│   └── utils/                              # 🛡️ SafetyValidator, TargetDetector & UniversalTypeDetector
│
└── frontend/                               # 🌐 React 18 + TypeScript + Vite 5.4 + Tailwind CSS Web UI
    ├── vercel.json                         #    Production API proxy rewrites & SPA routing configuration
    └── src/pages/                          #    Landing, Dashboard, Upload, Overview, Selection, Processing,
                                            #    Comparison, HyperparameterTuning & ResultsDashboard pages
```

<details>
<summary><b>🧠 Click to Expand: Deep-Dive Architecture — 4-Layer Hybrid Preprocessing Cascade &amp; 50+ Actions</b></summary>

<br/>

Every feature column (`df.columns[:-1]`) is profiled by `ColumnProfiler` across **40+ statistical and structural metrics** (`null_pct`, `unique_ratio`, `skewness`, `kurtosis`, `iqr`, `outlier_pct`, `entropy`, `cv`, and regex domain patterns) and routed through 4 decision layers in `src/core/preprocessor.py`:

1. **Layer 1 — Symbolic Rule Engine (`src/symbolic/`)**: Evaluates 100+ priority-ordered (`0–150`) deterministic rules across 7 categories (`DATA_QUALITY`, `TYPE_DETECTION`, `STATISTICAL`, `CATEGORICAL`, `DOMAIN_SPECIFIC`, `FEATURE_ENGINEERING`, `UNIVERSAL`), augmented by an adaptive SQLite rule-learning engine (`src/learning/adaptive_engine.py`).
2. **Layer 2 — `NeuralOracle` Soft-Voting Ensemble (`src/neural/oracle.py`)**: Triggered automatically when symbolic rule confidence falls below `0.65`. Extracts statistical meta-features and queries a pre-trained **XGBoost + LightGBM `VotingClassifier`** trained on OpenML datasets.
3. **Layer 3 — `SafetyValidator` Guardrails (`src/utils/safety_validator.py`)**: Verifies mathematical and domain validity before execution (blocking `log_transform` on non-positive columns, preventing numeric scaling on raw text/IDs, and protecting the target column `df.columns[-1]`).
4. **Layer 4 — Conservative Fallback**: Guarantees zero runtime crashes by defaulting to safe operations (`standard_scale`, `onehot_encode`, or `keep_as_is`).

| Action Category | Supported `PreprocessingAction` Operations (`src/core/actions.py`) |
| :--- | :--- |
| **Data Quality & Imputation** | `keep_as_is`, `drop_column`, `drop_if_mostly_null`, `drop_if_constant`, `drop_if_all_unique`, `remove_duplicates`, `fill_null_mean`, `fill_null_median`, `fill_null_mode`, `fill_null_forward`, `fill_null_backward`, `fill_null_interpolate` |
| **Scaling & Normalization** | `standard_scale`, `minmax_scale`, `robust_scale`, `maxabs_scale`, `normalize_l1`, `normalize_l2` |
| **Distributional Transforms** | `log_transform`, `log1p_transform`, `sqrt_transform`, `box_cox`, `yeo_johnson`, `quantile_transform`, `power_transform` |
| **Outliers & Categorical Encoding** | `clip_outliers`, `winsorize`, `remove_outliers`, `cap_floor_outliers`, `onehot_encode`, `label_encode`, `ordinal_encode`, `target_encode`, `frequency_encode`, `binary_encode`, `hash_encode` |
| **Feature Engineering & Domain** | `binning_equal_width`, `binning_equal_freq`, `polynomial_features`, `interaction_features`, `currency_normalize`, `percentage_to_decimal`, `text_clean`, `text_vectorize_tfidf`, `geo_cluster_kmeans` |

</details>

<details>
<summary><b>🔌 Click to Expand: FastAPI REST API Endpoints (<code>api.py</code>) &amp; React 18 Frontend Pages (<code>frontend/</code>)</b></summary>

<br/>

#### ⚡ FastAPI REST Endpoints (`https://automated-model-evaluation-framework.onrender.com`)

| Method & Endpoint | Purpose & Underlying Pipeline Function |
| :--- | :--- |
| `GET /` & `GET /health` & `GET /api/health` | Live service health probe, active candidate registries, and workspace status. |
| `GET /api/datasets/samples` | Lists all 21 built-in benchmark CSV datasets in `datasets/` with row, column, and task metadata. |
| `POST /api/datasets/upload` | Uploads a custom CSV file (`multipart/form-data`), runs `preprocess_dataset()`, detects task type, and profiles all columns. |
| `POST /api/datasets/load-sample` | Loads any built-in benchmark CSV from `datasets/` through the 4-layer preprocessing and profiling pipeline. |
| `GET /api/datasets/current` | Returns the active dataset overview, column profiles, symbolic preprocessing recommendations, and sample rows. |
| `POST /api/analysis/start` | Launches an asynchronous background job for `approach_1` (Track A), `approach_2` (Track B), or `both`. |
| `GET /api/analysis/status/{job_id}` | Polls real-time execution stages, completed model count, live training console logs, and final leaderboard results. |
| `GET /api/analysis/latest` | Retrieves the most recent completed analysis payload and session history. |
| `POST /api/tuning/optimize` | Executes `tune_selected_model()` (`RandomizedSearchCV`, `n_iter=20`, `cv=5`) on Model A, Model B, or any candidate classifier. |
| `POST /api/evaluation/cross-validate` | Runs `perform_cross_validation()` (5-Fold `StratifiedKFold`) and returns per-fold scores, mean accuracy, and std dev. |
| `POST /api/evaluation/shap` | Runs `generate_shap()` to compute Shapley feature attributions and render `reports/shap_summary.png`. |
| `GET /api/reports/shap-image` | Serves the generated 300-DPI `reports/shap_summary.png` plot. |
| `GET /api/reports/preprocessing-csv` | Downloads the column-level `reports/preprocessing_report.csv` audit report. |

#### 🖥️ Frontend Analytical Views (`https://automated-model-evaluation-framewor.vercel.app/`)
- **`LandingPage.tsx` (`/`)** & **`DashboardPage.tsx` (`/dashboard`)**: Interactive workflow launcher, system capability overview, and session history archive.
- **`DatasetUploadPage.tsx` (`/upload`)** & **`DatasetOverviewPage.tsx` (`/overview`)**: Drag-and-drop CSV upload, 1-click benchmark dataset loader, column distribution profiles, and symbolic sanitization report table.
- **`ModelSelectionPage.tsx` (`/select-approach`)** & **`ProcessingPage.tsx` (`/processing`)**: Track selector (Empirical Track A, Symbolic Track B, or Combined) with real-time stage and log streaming.
- **`ResultsDashboardPage.tsx` (`/results`)**, **`ModelComparisonPage.tsx` (`/comparison`)** & **`HyperparameterTuningPage.tsx` (`/tuning`)**: Champion cards, Recharts leaderboards, head-to-head Track A vs. Track B arena, interactive `RandomizedSearchCV` tuning studio, 5-Fold CV verifier, and embedded SHAP visualization.

</details>

---

## 🔍 4. SHAP Explainability, Benchmarks & PyTest QA

### 🧠 SHAP (SHapley Additive exPlanations) Model Interpretability
Once the champion model is selected and cross-validated, `src/explainability/shap_explainer.py` (`generate_shap`) unlocks model transparency by computing game-theoretic Shapley values:
- Samples a representative subset ($N \le 100$, `random_state=42`) from the preprocessed feature matrix.
- Computes marginal feature contributions via `shap.Explainer(model.predict, X_sample)` across all encoded and imputed attributes.
- Renders a **300-DPI SHAP Summary Plot** to `reports/shap_summary.png` (served live in `ResultsDashboardPage.tsx`), ranking features by global predictive impact and revealing how high/low feature values drive class predictions.

### 📊 Dry Bean Multi-Class Benchmark & Tabular Validation Suite
VisioAI includes **21 benchmark CSV datasets** in `datasets/` validating binary classification, multi-class classification, and continuous regression:

| Benchmark Dataset | Instances ($N$) | Features ($p$) | Target Structure | Pipeline Validation Highlights |
| :--- | :---: | :---: | :--- | :--- |
| **🫘 Dry Bean (`dry_bean.csv`)** | **13,611** | **16** | **7 Classes** *(Multiclass)* | Primary flagship stress-test benchmark: **13,611 grains** across **16 morphological features** (`Area`, `Perimeter`, `MajorAxisLength`, `MinorAxisLength`, `AspectRation`, `Eccentricity`, `ConvexArea`, `EquivDiameter`, `Extent`, `Solidity`, `Roundness`, `Compactness`, `ShapeFactor1–4`) classifying **7 bean varieties**. Validates high-volume symbolic sanitization, gradient boosting superiority (`CatBoost` / `XGBoost` / `LightGBM`), 5-fold `RandomizedSearchCV` tuning, and multi-class SHAP attribution. |
| **❤️ Heart Disease (`heart_disease.csv`)** | 303–1,025 | 13 | 2 Classes *(Binary)* | Mixed clinical numerical & categorical features; validates median imputation, one-hot encoding, and 5-Fold Stratified CV stability. |
| **🩺 Breast Cancer & Diabetes** | 569 / 768 | 30 / 8 | 2 Classes *(Binary)* | High-dimensional diagnostic numerical attributes; benchmarks collinearity rules, scaling rules, and `RandomizedSearchCV` regularized classifiers. |
| **🏡 California Housing & Abalone** | 20,640 / 4,177 | 8 / 8 | Continuous / Multiclass | Large-scale tabular benchmarks verifying `TargetDetector` task characterization (Classification vs. Regression), skewness log transforms, and regression/classification rule parity. |

### 🧪 PyTest Quality Assurance & Safety Verification
Automated validation suites (`pytest`, `pytest-cov`, `pytest-asyncio`) verify:
- **Zero-Crash Preprocessing Guardrails (`SafetyValidator` & `PreprocessingValidator`)**: Guarantees non-positive columns never trigger invalid `log_transform` calls, string/ID columns are never passed to numeric scalers, and target columns (`df.columns[-1]`) remain strictly isolated from feature transformations.
- **Deterministic Dual-Track Contracts**: Confirms `select_model_using_rules(X, y, task_type)` deterministically scores candidate models across all 183 domain rules, emits human-readable `reasons`, and keeps symbolic `recommendation_score` strictly distinct from empirical holdout metrics.

---

## 🌍 5. Societal Contribution & Impact

1. **Democratizing AI for Non-Experts**:
   - Domain specialists in healthcare, agriculture, education, and small businesses often possess high-value tabular datasets but lack dedicated data science teams to hand-craft preprocessing pipelines or tune model families. VisioAI transforms raw CSV files into validated, production-ready `.pkl` models through an intuitive visual interface.
2. **Auditability, Trust & Glass-Box Transparency**:
   - In high-stakes domains (clinical diagnostics, financial risk, agricultural grading), opaque black-box predictions cannot be trusted blindly. VisioAI pairs every preprocessing recommendation with a confidence score and source (`symbolic` vs. `neural`), accompanies symbolic model selection with explicit human-readable rule justifications (**183 domain rules**), and explains final predictions via **SHAP feature attributions**.
3. **Sustainable Compute & Green AutoML**:
   - Exhaustive brute-force hyperparameter grid search across dozens of models wastes substantial compute energy. By pairing **Track B's zero-shot symbolic rule engine** (which identifies the structurally optimal algorithm in milliseconds prior to training) with targeted **5-Fold `RandomizedSearchCV` (`n_iter=20`)**, VisioAI achieves high predictive accuracy while drastically reducing unnecessary CPU cycles and carbon footprint.

---

## 🚀 6. Local Setup & Cloud Deployment

> [!NOTE]
> **☁️ Render Free-Tier Cold-Start Note**: The live backend on Render ([`https://automated-model-evaluation-framework.onrender.com/health`](https://automated-model-evaluation-framework.onrender.com/health)) runs on Render's free web service tier, which spins down after 15 minutes of inactivity. The first request after an idle period may take **~40–50 seconds** to wake the container; subsequent requests and model evaluations respond immediately.

### 1️⃣ Backend Setup & CLI Execution
```bash
# Install Python dependencies
pip install -r requirements.txt

# Option A: Run the interactive 7-stage CLI pipeline (enter e.g. datasets/dry_bean.csv)
python run.py

# Option B: Start the FastAPI REST Backend on http://127.0.0.1:8000 (Swagger docs at /docs)
python -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

### 2️⃣ Frontend Web Application Setup
```bash
# In a second terminal, launch the React 18 + TypeScript + Vite UI on http://127.0.0.1:5173
cd frontend
npm install
npm run dev
```

### 3️⃣ Run PyTest Quality Assurance
```bash
pytest
```
