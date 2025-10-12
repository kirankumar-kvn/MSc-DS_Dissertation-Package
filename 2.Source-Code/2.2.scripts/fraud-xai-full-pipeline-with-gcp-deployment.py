# %% [markdown]
# # Fraud XAI Pipeline with Deployment (Full, Synthetic Data)
# 
# _Dissertation-ready synthetic pipeline notebook (no CSV dependency)._


# %%
#!/usr/bin/env python3
"""
fraud_xai_pipeline_with_deployment.py
Extended unified end-to-end pipeline that generates main-chapter figures/tables and Appendix figures/tables.
Saves artifacts to /mnt/data/fraud_xai_figures/

Usage:
    python fraud_xai_pipeline_with_deployment.py
"""
import os
import time
import json
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

ROOT = Path("/mnt/data")
FIG_DIR = ROOT / "fraud_xai_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# User-tunable parameters
RANDOM_STATE = 42
TEST_SIZE = 0.30
SMOTE_KWARGS = {"random_state": RANDOM_STATE, "n_jobs": 1}
OPTUNA_TRIALS = 8          # Increase for serious tuning
SAMPLE_FOR_SHAP = 1000     # Reduce if memory constrained
TRAIN_ESTIMATORS = 200
CREATE_PLACEHOLDERS = True

# Placeholders for conceptual diagrams (drop your polished PNGs into this folder with these names)
PLACEHOLDERS = [
    "figure_3_1_1_dfd_level0.png",
    "figure_3_1_2_dfd_level1.png",
    "figure_3_2_uml_activity.png",
    "figure_4_1_crisp_dm.png",
    "system_architecture_layered.png",
    "system_architecture_flowchart.png"
]



# %% [markdown]
# ### utilities


# %%
def create_placeholder_images():
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        print("Pillow not installed: placeholder PNGs will not be created.")
        return
    for name in PLACEHOLDERS:
        p = FIG_DIR / name
        if p.exists():
            continue
        img = Image.new("RGB", (1200, 720), color=(245, 245, 245))
        d = ImageDraw.Draw(img)
        text = f"{name}\\n(placeholder)"
        try:
            fnt = ImageFont.load_default()
        except Exception:
            fnt = None
        d.text((40, 40), text, fill=(30, 30, 30), font=fnt)
        img.save(p)
    print("Placeholder PNGs created in", FIG_DIR)

def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)



# %%


# %% [markdown]
# ### load libs and data


# %%
import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
sns.set(style="whitegrid")

if CREATE_PLACEHOLDERS:
    create_placeholder_images()


print("Generating synthetic dataset with 50,000 rows (no CSV dependency)...")
from sklearn.datasets import make_classification

X_syn, y_syn = make_classification(
    n_samples=50000,
    n_features=30,       # Time, Amount, V1-V28 = 30 features
    n_informative=28,
    n_redundant=2,
    n_clusters_per_class=2,
    weights=[0.9983, 0.0017],  # ~0.17% fraud to mimic original dataset
    random_state=42
)

import pandas as pd
columns = ["Time","Amount"] + [f"V{i}" for i in range(1,29)]
df = pd.DataFrame(X_syn, columns=columns)
df["Class"] = y_syn
print("Synthetic dataset shape:", df.shape)
print("Columns:", df.columns.tolist())
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())



# %% [markdown]
# ### Chapter 1: Overview & Fraud ratio


# %%
import pandas as pd
import matplotlib.pyplot as plt
import json
from pathlib import Path

# Helper function to save JSON
def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=4)

# Directory for outputs
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv("creditcard.csv")

TARGET = "Class"
if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found. Update TARGET if different.")

overview = {
    "n_rows": int(len(df)),
    "n_cols": int(df.shape[1]),
    "columns": df.columns.tolist(),
    "missing_values": df.isnull().sum().to_dict()
}
save_json(overview, FIG_DIR / "dataset_overview.json")
print("Saved dataset overview.")

# Class distribution figure
counts = df[TARGET].value_counts().sort_index()
counts.to_csv(FIG_DIR / "class_counts.csv")
plt.figure(figsize=(6,4))
counts.plot(kind="bar", title="Class distribution (0=Non-Fraud, 1=Fraud)")
plt.xlabel("Class")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(FIG_DIR / "class_distribution.png")
plt.close()



# %% [markdown]
# ### Chapter 2: Preprocessing


# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
from pathlib import Path

# Configuration
TEST_SIZE = 0.2          # 20% test split
RANDOM_STATE = 42         # reproducibility
SMOTE_KWARGS = {"random_state": RANDOM_STATE}

# Directory
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

# Load data
df = pd.read_csv("creditcard.csv")
TARGET = "Class"

# Ensure target column exists
if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found. Update TARGET if different.")

# Handle SMOTE import
try:
    from imblearn.over_sampling import SMOTE
except Exception:
    SMOTE = None
    print("imblearn not available; SMOTE will be skipped. Install imbalanced-learn for oversampling.")

# Split features and labels
features = [c for c in df.columns if c != TARGET]
X = df[features].copy()
y = df[TARGET].copy()

# Standardize Time and Amount
scaler = StandardScaler()
for col in ["Time", "Amount"]:
    if col in X.columns:
        X[col] = scaler.fit_transform(X[[col]])
        print("Standardized:", col)

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)
print("Split train/test:", X_train.shape, X_test.shape)

# SMOTE on training data
if SMOTE is not None:
    sm = SMOTE(**SMOTE_KWARGS)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    print("After SMOTE train distribution:", pd.Series(y_train_res).value_counts().to_dict())
else:
    X_train_res, y_train_res = X_train.values, y_train.values
    print("SMOTE skipped: using original training arrays.")

# Save scaler
joblib.dump(scaler, FIG_DIR / "scaler.pkl")
print("Saved scaler:", FIG_DIR / "scaler.pkl")

# Correlation heatmap
corr_df = pd.concat([
    pd.DataFrame(X_train_res, columns=(X_train.columns if hasattr(X_train, "columns") else features)),
    pd.Series(y_train_res, name=TARGET)
], axis=1)

plt.figure(figsize=(14, 12))
sns.heatmap(corr_df.corr(), cmap="coolwarm", center=0)
plt.title("Correlation heatmap (training, after SMOTE)")
plt.tight_layout()
plt.savefig(FIG_DIR / "correlation_heatmap.png")
plt.close()

# Feature histograms
hist_dir = FIG_DIR / "feature_histograms"
hist_dir.mkdir(exist_ok=True)
pd.DataFrame(X_train_res, columns=(X_train.columns if hasattr(X_train, "columns") else features)).hist(bins=30, figsize=(20, 16))
plt.tight_layout()
plt.savefig(hist_dir / "feature_distributions.png")
plt.close()

print("✅ Preprocessing completed successfully.")

# %%
pip install imbalanced-learn


# %%


# %% [markdown]
# ### Chapter 3: EDA


# %%
# amount by class
if "Amount" in df.columns:
    plt.figure(figsize=(8,5))
    sns.boxplot(x=TARGET, y="Amount", data=df.sample(frac=1.0, random_state=RANDOM_STATE))
    plt.yscale("symlog"); plt.title("Amount distribution by class"); plt.tight_layout()
    plt.savefig(FIG_DIR / "amount_by_class.png"); plt.close()

# PCA scatter for V* columns
from sklearn.decomposition import PCA
v_cols = [c for c in X.columns if str(c).startswith("V")]
if len(v_cols) >= 2:
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pcs = pca.fit_transform(X[v_cols])
    pca_df = pd.DataFrame(pcs, columns=["PC1","PC2"]); pca_df[TARGET] = y.values
    sample = pca_df.sample(n=min(3000, len(pca_df)), random_state=RANDOM_STATE)
    plt.figure(figsize=(8,6)); sns.scatterplot(data=sample, x="PC1", y="PC2", hue=TARGET, alpha=0.6)
    plt.title("PCA scatter by Class"); plt.tight_layout(); plt.savefig(FIG_DIR / "pca_scatter.png"); plt.close()

df.describe().T.to_csv(FIG_DIR / "summary_statistics.csv")



# %% [markdown]
# ### Chapter 4: Model training & Hyperparameter tuning


# %%
import numpy as np
import pandas as pd
import time
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None; print("xgboost missing — XGBoost will be skipped.")
try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None; print("lightgbm missing — LightGBM will be skipped.")
try:
    from catboost import CatBoostClassifier
except Exception:
    CatBoostClassifier = None; print("catboost missing — CatBoost will be skipped.")

from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score

# Configuration
TRAIN_ESTIMATORS = 200  # number of trees/iterations
print(f"Using {TRAIN_ESTIMATORS} estimators per model.")

# Ensure numpy arrays for certain models
X_train_res_arr = X_train_res if isinstance(X_train_res, np.ndarray) else np.array(X_train_res)
y_train_res_arr = y_train_res if isinstance(y_train_res, np.ndarray) else np.array(y_train_res)
X_test_arr = X_test.values if hasattr(X_test, "values") else np.array(X_test)
y_test_arr = y_test.values if hasattr(y_test, "values") else np.array(y_test)

# Initialize models
models = {}
models["LogisticRegression"] = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)
models["RandomForest"] = RandomForestClassifier(
    n_estimators=TRAIN_ESTIMATORS, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
)
if XGBClassifier is not None:
    models["XGBoost"] = XGBClassifier(
        use_label_encoder=False, eval_metric="logloss", n_estimators=TRAIN_ESTIMATORS, random_state=RANDOM_STATE
    )
if LGBMClassifier is not None:
    models["LightGBM"] = LGBMClassifier(n_estimators=TRAIN_ESTIMATORS, random_state=RANDOM_STATE)
if CatBoostClassifier is not None:
    models["CatBoost"] = CatBoostClassifier(verbose=0, iterations=TRAIN_ESTIMATORS, random_state=RANDOM_STATE)

trained = {}
train_times = {}
results = []

# Train & evaluate
for name, model in models.items():
    print(f"\nTraining {name}...")
    t0 = time.perf_counter()
    try:
        if name in ("XGBoost", "LightGBM", "CatBoost"):
            model.fit(X_train_res_arr, y_train_res_arr)
        else:
            model.fit(X_train_res, y_train_res)
    except Exception as e:
        print(f"Training failed for {name}: {e}")
        continue
    t1 = time.perf_counter()
    train_times[name] = t1 - t0
    trained[name] = model

    # Evaluation
    try:
        preds = model.predict(X_test_arr if name in ("XGBoost","LightGBM","CatBoost") else X_test)
    except Exception:
        preds = model.predict(X_test.values)

    try:
        probs = model.predict_proba(X_test_arr if name in ("XGBoost","LightGBM","CatBoost") else X_test)[:, 1]
    except Exception:
        probs = np.asarray(preds, dtype=float)

    p, r, f, _ = precision_recall_fscore_support(y_test, preds, average="binary", zero_division=0)
    roc = roc_auc_score(y_test, probs) if len(np.unique(y_test)) > 1 else np.nan
    pr = average_precision_score(y_test, probs) if len(np.unique(y_test)) > 1 else np.nan
    results.append({
        "model": name,
        "precision": float(p),
        "recall": float(r),
        "f1": float(f),
        "roc_auc": float(roc),
        "pr_auc": float(pr),
        "train_time_s": float(train_times[name])
    })
    print(f"{name} done — train_time {train_times[name]:.2f}s, PR-AUC {pr:.4f}")

# Results summary
res_df = pd.DataFrame(results).sort_values("pr_auc", ascending=False)
res_df.to_csv(FIG_DIR / "model_results_summary.csv", index=False)
print("\n✅ Training complete — results saved to 'model_results_summary.csv'")
print(res_df)



# %% [markdown]
# ### GridSearchCV small grids & heatmaps


# %%
pip install lightgbm catboost --quiet

# %%
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier

gridsearch_records = {}
grid_times = {}

def save_json(obj, filepath):
    """Helper to save a dictionary as JSON."""
    with open(filepath, "w") as f:
        json.dump(obj, f, indent=4)

# --------------------------
# RandomForest GridSearch
# --------------------------
try:
    print("GridSearchCV for RandomForest (small grid)...")
    param_grid_rf = {"n_estimators": [100, 200], "max_depth": [None, 10]}
    gs_rf = GridSearchCV(
        RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        param_grid_rf,
        scoring="average_precision",
        cv=3,
        n_jobs=1,
        verbose=1
    )
    t0 = time.perf_counter()
    gs_rf.fit(X_train_res, y_train_res)
    t1 = time.perf_counter()
    grid_times["RandomForest"] = t1 - t0
    gridsearch_records["RandomForest"] = gs_rf

    # Save grid search results
    pd.DataFrame(gs_rf.cv_results_).to_csv(FIG_DIR / "gridsearch_rf_results.csv", index=False)

    # Heatmap
    cv = pd.DataFrame(gs_rf.cv_results_)
    cv["param_max_depth"] = cv["param_max_depth"].astype(str)
    pivot = cv.pivot(index="param_max_depth", columns="param_n_estimators", values="mean_test_score")
    plt.figure(figsize=(6, 4))
    sns.heatmap(pivot, annot=True, fmt=".4f", cmap="viridis")
    plt.title("RandomForest GridSearch mean_test_score")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "gridsearch_rf_heatmap.png")
    plt.close()

except Exception as e:
    print("RF GridSearch failed:", e)

# --------------------------
# LightGBM GridSearch
# --------------------------
if LGBMClassifier is not None:
    try:
        print("GridSearchCV for LightGBM (small grid)...")
        param_grid_lgb = {"n_estimators": [100, 200], "num_leaves": [31, 64]}
        gs_lgb = GridSearchCV(
            LGBMClassifier(random_state=RANDOM_STATE),
            param_grid_lgb,
            scoring="average_precision",
            cv=3,
            n_jobs=1,
            verbose=1
        )
        t0 = time.perf_counter()
        gs_lgb.fit(X_train_res, y_train_res)
        t1 = time.perf_counter()
        grid_times["LightGBM"] = t1 - t0
        gridsearch_records["LightGBM"] = gs_lgb

        # Save grid search results
        pd.DataFrame(gs_lgb.cv_results_).to_csv(FIG_DIR / "gridsearch_lgb_results.csv", index=False)

        # Heatmap
        cv = pd.DataFrame(gs_lgb.cv_results_)
        pivot = cv.pivot(index="param_num_leaves", columns="param_n_estimators", values="mean_test_score")
        plt.figure(figsize=(6, 4))
        sns.heatmap(pivot, annot=True, fmt=".4f", cmap="viridis")
        plt.title("LightGBM GridSearch mean_test_score")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "gridsearch_lgb_heatmap.png")
        plt.close()

    except Exception as e:
        print("LGB GridSearch failed:", e)
else:
    print("LightGBM not installed — skipping LightGBM GridSearch.")

# --------------------------
# Save best parameters to JSON
# --------------------------
grid_summary = {k: (v.best_params_ if hasattr(v, "best_params_") else {}) 
                for k, v in gridsearch_records.items()}
save_json(grid_summary, FIG_DIR / "gridsearch_best_params.json")

print("✅ GridSearch complete — best parameters saved.")



# %% [markdown]
# ### Optuna (small)


# %% [markdown]
# import sys
# !{sys.executable} -m pip install optuna
# 
# 


# %%
import sys
import subprocess
import time
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

# -----------------------------
# Configuration
# -----------------------------
RANDOM_STATE = 42
FIG_DIR = Path("./figures")
FIG_DIR.mkdir(exist_ok=True)

# Training data must be NumPy arrays
# X_train_res_arr, y_train_res_arr
# LGBMClassifier must be imported if available, else set to None

# Ensure training data are NumPy arrays
X_train_res_arr = np.array(X_train_res)  # X_train_res from your preprocessing/resampling
y_train_res_arr = np.array(y_train_res)  # y_train_res from your preprocessing/resampling

optuna_info = {}

# -----------------------------
# Helper to save JSON
# -----------------------------
def save_json(obj, filepath):
    with open(filepath, "w") as f:
        json.dump(obj, f, indent=4)

# -----------------------------
# Try to import Optuna, install if missing
# -----------------------------
try:
    import optuna
except ModuleNotFoundError:
    print("Optuna not found. Installing...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "optuna"])
        import optuna
        print("✅ Optuna installed successfully.")
    except Exception as e:
        print("⚠️ Failed to install Optuna:", e)
        optuna = None

# -----------------------------
# Run Optuna if available
# -----------------------------
if optuna is not None:
    try:
        OPTUNA_TRIALS = 10  # adjust as needed

        def optuna_objective(trial):
            # Suggest hyperparameters
            param = {
                "n_estimators": trial.suggest_categorical("n_estimators", [100, 200]),
                "num_leaves": trial.suggest_categorical("num_leaves", [31, 64]),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2)
            }

            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
            scores = []

            for train_idx, val_idx in cv.split(X_train_res_arr, y_train_res_arr):
                X_tr, X_val = X_train_res_arr[train_idx], X_train_res_arr[val_idx]
                y_tr, y_val = y_train_res_arr[train_idx], y_train_res_arr[val_idx]

                if LGBMClassifier is not None:
                    model = LGBMClassifier(
                        n_estimators=int(param["n_estimators"]),
                        num_leaves=int(param["num_leaves"]),
                        learning_rate=float(param["learning_rate"]),
                        random_state=RANDOM_STATE
                    )
                else:
                    model = RandomForestClassifier(
                        n_estimators=int(param["n_estimators"]),
                        random_state=RANDOM_STATE,
                        n_jobs=-1
                    )

                model.fit(X_tr, y_tr)
                probs = model.predict_proba(X_val)[:, 1]
                scores.append(average_precision_score(y_val, probs))

            return float(np.mean(scores))

        # Run the Optuna study
        study = optuna.create_study(direction="maximize")
        t0 = time.perf_counter()
        study.optimize(optuna_objective, n_trials=OPTUNA_TRIALS)
        t1 = time.perf_counter()

        # Save results
        optuna_info["best_params"] = study.best_params
        optuna_info["time_s"] = t1 - t0

        # Save trials dataframe
        trials_df = study.trials_dataframe()
        trials_df.to_csv(FIG_DIR / "optuna_trials.csv", index=False)

        # Plot trial values (trace)
        plt.figure(figsize=(8, 4))
        plt.plot(trials_df["value"], marker="o")
        plt.title("Optuna trial values")
        plt.xlabel("Trial")
        plt.ylabel("Average Precision")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "optuna_trace.png")
        plt.close()

        # Save summary JSON
        save_json(optuna_info, FIG_DIR / "optuna_summary.json")

        print("✅ Optuna tuning complete — results saved.")

    except Exception as e:
        print("⚠️ Optuna failed during execution:", e)
else:
    print("⚠️ Optuna unavailable — skipping hyperparameter tuning.")



# %% [markdown]
# ### Chapter 5: Model evaluation, confusion matrices, ROC/PR


# %%
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay, accuracy_score
eval_dir = FIG_DIR / "evaluation"; eval_dir.mkdir(exist_ok=True)
perf_rows=[]
confusion_records = {}
for name, model in trained.items():
    print("Evaluating", name)
    try:
        preds = model.predict(X_test_arr if name in ("XGBoost","LightGBM","CatBoost") else X_test)
    except Exception:
        preds = model.predict(X_test.values)
    try:
        probs = model.predict_proba(X_test_arr if name in ("XGBoost","LightGBM","CatBoost") else X_test)[:,1]
    except Exception:
        probs = np.asarray(preds, dtype=float)
    acc = accuracy_score(y_test, preds)
    p,r,f,_ = precision_recall_fscore_support(y_test, preds, average="binary", zero_division=0)
    roc = roc_auc_score(y_test, probs) if len(np.unique(y_test))>1 else np.nan
    pr = average_precision_score(y_test, probs) if len(np.unique(y_test))>1 else np.nan
    perf_rows.append({"model":name,"accuracy":float(acc),"precision":float(p),"recall":float(r),"f1":float(f),"roc_auc":float(roc),"pr_auc":float(pr)})
    # confusion matrix count table
    cm = confusion_matrix(y_test, preds)
    tn, fp, fn, tp = int(cm[0,0]), int(cm[0,1]), int(cm[1,0]), int(cm[1,1])
    confusion_records[name] = {"tn":tn,"fp":fp,"fn":fn,"tp":tp}
    # save confusion matrix figure
    disp = ConfusionMatrixDisplay(cm)
    disp.plot(); plt.title(f"Confusion Matrix - {name}"); plt.tight_layout(); plt.savefig(eval_dir / f"confusion_{name}.png"); plt.close()
    # ROC
    try:
        RocCurveDisplay.from_predictions(y_test, probs); plt.title(f"ROC - {name}"); plt.tight_layout(); plt.savefig(eval_dir/f"roc_{name}.png"); plt.close()
    except Exception as e:
        print("ROC plotting failed for", name, e)
    # PR
    try:
        PrecisionRecallDisplay.from_predictions(y_test, probs); plt.title(f"PR - {name}"); plt.tight_layout(); plt.savefig(eval_dir/f"pr_{name}.png"); plt.close()
    except Exception as e:
        print("PR plotting failed for", name, e)

perf_df = pd.DataFrame(perf_rows).sort_values("pr_auc", ascending=False)
perf_df.to_csv(FIG_DIR / "comparative_performance.csv", index=False)
pd.DataFrame.from_dict(confusion_records, orient="index").to_csv(FIG_DIR / "confusion_matrix_counts.csv")
print("Saved evaluation tables & figures.")



# %% [markdown]
# ### Tables for Appendix & Result Tables


# %%
# Table 5.1 & 5.2: confusion matrix counts (saved above) and derived metrics per model (saved below)
metrics_df = perf_df.copy()
metrics_df.to_csv(FIG_DIR / "evaluation_metrics_table.csv", index=False)
print("Saved evaluation_metrics_table.csv")

# Table 5.3: Operational timings (training, inference latency, SHAP overhead)
operational_rows = []
# measure inference latency (per model)
def measure_latency(model, X_sample, runs=5):
    # returns avg latency per instance in ms
    n = len(X_sample)
    if n == 0:
        return np.nan
    t0 = time.perf_counter()
    for _ in range(runs):
        model.predict(X_sample)
    t1 = time.perf_counter()
    total_calls = runs
    elapsed = t1 - t0
    avg_ms = (elapsed / (total_calls * n)) * 1000.0
    return avg_ms

# SHAP overhead measurement: time to compute shap values for SAMPLE_FOR_SHAP rows (only for tree models)
shap_overheads = {}
try:
    import shap
except Exception:
    shap = None; print("shap not available: SHAP overhead measurements will be skipped.")

for name, model in trained.items():
    # inference latency sample
    try:
        Xs = X_test_arr[:min(1000, len(X_test_arr))]
        latency_ms = measure_latency(model, Xs, runs=3)
    except Exception:
        latency_ms = np.nan
    # SHAP overhead
    if shap is not None and name in ("XGBoost","LightGBM","RandomForest"):
        sample = X_test.sample(n=min(SAMPLE_FOR_SHAP, len(X_test)), random_state=RANDOM_STATE)
        t0 = time.perf_counter()
        try:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(sample)
        except Exception as e:
            print("SHAP compute failed for", name, e)
            sv = None
        t1 = time.perf_counter()
        shap_overhead_s = t1 - t0
    else:
        shap_overhead_s = np.nan
    operational_rows.append({"model":name,"train_time_s":float(train_times.get(name, np.nan)),"inference_latency_ms":float(latency_ms),"shap_overhead_s":(float(shap_overhead_s) if shap_overhead_s is not None else np.nan)})
operational_df = pd.DataFrame(operational_rows).set_index("model")
operational_df.to_csv(FIG_DIR / "operational_timings_table.csv")
print("Saved operational timings (Table 5.3).")

# Table 5.4: Extended training time comparison (include gridsearch times if present)
ext_rows = []
for name in trained.keys():
    ext_rows.append({"model":name,"train_time_s":float(train_times.get(name, np.nan)),"gridsearch_time_s":float(grid_times.get(name, np.nan))})
pd.DataFrame(ext_rows).to_csv(FIG_DIR / "extended_training_time_comparison.csv", index=False)

# Table B.2 (Hyperparameter Tuning Results) & B.3 Cross-validation Results
hp_records = {}
for k,v in gridsearch_records.items():
    try:
        hp_records[k] = {"best_params": v.best_params_, "best_score": float(v.best_score_)}
        pd.DataFrame(v.cv_results_).to_csv(FIG_DIR / f"cv_results_{k}.csv", index=False)
    except Exception as e:
        hp_records[k] = {"error": str(e)}
save_json(hp_records, FIG_DIR / "hyperparameter_tuning_results.json")
print("Saved hyperparameter tuning results and CV results.")

# Table B.4 Comparative Literature Review (template)
lit_template = pd.DataFrame(columns=["Author","Year","Method","Dataset","Performance","Notes"])
lit_template.to_csv(FIG_DIR / "comparative_literature_review_template.csv", index=False)
print("Saved literature review template (fill manually).")



# %% [markdown]
# ### Appendix: SHAP dependence plots (V12,V14,V17,Amount) across models


# %%
shap_reports = FIG_DIR / "shap_reports"; shap_reports.mkdir(exist_ok=True)
if shap is not None:
    for mdl_name in ("XGBoost","LightGBM","RandomForest"):
        if mdl_name in trained:
            mdl = trained[mdl_name]
            try:
                explainer = shap.TreeExplainer(mdl)
                sample = X_test.sample(n=min(SAMPLE_FOR_SHAP, len(X_test)), random_state=RANDOM_STATE)
                sv = explainer.shap_values(sample)
                # Convert sv to 2D array if list
                sv_use = sv[1] if isinstance(sv, list) else sv
                # summary plot
                try:
                    shap.summary_plot(sv, sample, show=False)
                    plt.tight_layout(); plt.savefig(shap_reports / f"shap_summary_{mdl_name}.png", bbox_inches="tight"); plt.close()
                except Exception as e:
                    print("SHAP summary save failed:", e)
                # dependence plots
                for feat in ("V12","V14","V17","Amount"):
                    if feat in sample.columns:
                        try:
                            shap.dependence_plot(feat, sv_use, sample, show=False)
                            plt.tight_layout(); plt.savefig(shap_reports / f"shap_dependence_{mdl_name}_{feat}.png", bbox_inches="tight"); plt.close()
                        except Exception as e:
                            print("SHAP dependence plot failed for", feat, e)
                # force plot for first fraud case if exists -> save as HTML
                fraud_idxs = y_test[y_test==1].index.tolist()
                if fraud_idxs:
                    instance_idx = fraud_idxs[0]
                    instance = X_test.loc[[instance_idx]]
                    try:
                        shap_html = shap.force_plot(explainer.expected_value, explainer.shap_values(instance), instance)
                        shap.save_html(str(shap_reports / f"shap_force_{mdl_name}_fraud_{instance_idx}.html"), shap_html)
                    except Exception as e:
                        print("Saving SHAP force plot HTML failed:", e)
            except Exception as e:
                print("SHAP TreeExplainer failed for", mdl_name, e)
else:
    print("shap not installed; SHAP appendix figures skipped.")



# %% [markdown]
# ### Appendix: LIME explanations (Fraud, Non Fraud, Borderline, High Amount, Sensitivity)


# %%
lime_dir = FIG_DIR / "lime_reports"; lime_dir.mkdir(exist_ok=True)
try:
    from lime.lime_tabular import LimeTabularExplainer
    lime_explainer = LimeTabularExplainer(
        training_data=np.array(X_train_res) if isinstance(X_train_res, (list, np.ndarray)) else np.array(X_train_res),
        feature_names=(list(X_train.columns) if hasattr(X_train,"columns") else features),
        class_names=[str(c) for c in np.unique(y_train_res)],
        discretize_continuous=True, random_state=RANDOM_STATE
    )
    # selection of cases
    # Fraud case
    fraud_indices = list(y_test[y_test==1].index)
    nonfraud_indices = list(y_test[y_test==0].index)
    # Borderline: choose instance where predicted prob is closest to 0.5 by best model
    best_name = perf_df.sort_values("pr_auc", ascending=False)["model"].iloc[0] if not perf_df.empty else list(trained.keys())[0]
    best_model = trained[best_name]
    try:
        probs_all = best_model.predict_proba(X_test_arr if best_name in ("XGBoost","LightGBM","CatBoost") else X_test)[:,1]
    except Exception:
        probs_all = np.array(best_model.predict(X_test))
    # borderline index
    try:
        borderline_idx = int((np.abs(probs_all - 0.5)).argmin())
        borderline_global_idx = X_test.index[borderline_idx]
    except Exception:
        borderline_global_idx = X_test.index[0]
    # high amount index
    if "Amount" in X_test.columns:
        high_amount_idx = X_test["Amount"].idxmax()
    else:
        high_amount_idx = X_test.index[0]
    # sensitivity: pick an index (same as borderline) and produce explanation
    lime_cases = {
        "fraud_case": (fraud_indices[0] if fraud_indices else X_test.index[0]),
        "nonfraud_case": (nonfraud_indices[0] if nonfraud_indices else X_test.index[0]),
        "borderline_case": borderline_global_idx,
        "high_amount_case": high_amount_idx,
        "sensitivity_case": borderline_global_idx
    }
    # generate LIME explanations, save HTML and a PNG bar chart for each
    for case_name, idx in lime_cases.items():
        try:
            inst = X_test.loc[idx].values
            exp = lime_explainer.explain_instance(inst, best_model.predict_proba, num_features=10)
            html = exp.as_html()
            with open(lime_dir / f"lime_{case_name}_{idx}.html", "w", encoding="utf-8") as f:
                f.write(html)
            # also save a PNG summary (bar chart)
            exp_list = exp.as_list()
            feats = [t[0] for t in exp_list]
            vals = [t[1] for t in exp_list]
            plt.figure(figsize=(8,4)); plt.barh(feats[::-1], vals[::-1]); plt.title(f"LIME {case_name} (index {idx})"); plt.tight_layout()
            plt.savefig(lime_dir / f"lime_{case_name}_{idx}.png"); plt.close()
        except Exception as e:
            print("LIME explanation failed for", case_name, idx, e)
    print("Saved LIME reports to", lime_dir)
except Exception as e:
    print("lime not installed or failed:", e)

# Additionally save Appendix LIME sets (C.2.1 - C.2.5) as the same set above


# %% [markdown]
# ### Appendix: Hyperparameter Tuning Visuals


# %%
# GridSearch heatmaps already saved. For Optuna traces saved. Also save any GridSearchCrossVal tables earlier.



# %% [markdown]
# ### Appendix: Global SHAP summary plots across models


# %%
# This has been saved per-model in shap_reports (shap_summary_<model>.png)



# %% [markdown]
# ### Final: Save confusion matrices & metrics tables (Tables 5.1 5.5)


# %%
pd.DataFrame.from_dict(confusion_records, orient="index").to_csv(FIG_DIR / "table_5_1_confusion_counts.csv")
metrics_df.to_csv(FIG_DIR / "table_5_5_final_metrics.csv", index=False)



# %% [markdown]
# ### Save produced manifest


# %%
produced = {
    "figures_directory": str(FIG_DIR),
    "placeholders": PLACEHOLDERS,
    "generated_files": [str(p) for p in FIG_DIR.glob("**/*") if p.is_file()]
}
save_json(produced, FIG_DIR / "produced_artifacts_manifest.json")
print("Pipeline complete. Artifacts saved to:", FIG_DIR)


# %% [markdown]
# # Chapter 7: Deployment on Google Cloud Platform (GCP)
# This section adds a deployment blueprint for **Google Cloud Vertex AI**, aligned with the dissertation Chapter 7. It is provided as a code stub with explanations, so it will not fail locally but shows the end-to-end deployment flow.


# %%


# ---------------- Chapter 7: Deployment on Google Cloud Platform (GCP) ----------------
# This section provides a blueprint for deploying the fraud detection model on GCP Vertex AI.
# It is written as a stub with explanatory comments so it will not fail locally.
# To use in production, uncomment and configure with your GCP project details.

def deploy_to_gcp(model_artifact_path, project_id, region, endpoint_name="fraud-detection-endpoint"):
    """Blueprint function for deploying a model to Google Cloud Vertex AI."""
    try:
        from google.cloud import aiplatform
    except ImportError:
        print("google-cloud-aiplatform not installed. Install with `pip install google-cloud-aiplatform`.")
        return

    print("=== Vertex AI Deployment Blueprint ===")
    print(f"Project: {project_id}, Region: {region}, Endpoint: {endpoint_name}")
    print("Step 1: Authenticate with gcloud CLI or service account JSON key.")
    print("Step 2: Upload trained model artifact to Vertex AI Model Registry.")
    print("Step 3: Deploy model to an endpoint with autoscaling.")
    print("Step 4: Enable explanations (SHAP/LIME integration via custom prediction routine).")
    print("Step 5: Configure monitoring (drift detection, logging to BigQuery).")
    print("Step 6: Secure with IAM roles, TLS, GDPR/PCI compliance.")

    # Example (commented out for safety):
    # aiplatform.init(project=project_id, location=region)
    # model = aiplatform.Model.upload(display_name="fraud-detection-model",
    #                                 artifact_uri=model_artifact_path,
    #                                 serving_container_image_uri="us-docker.pkg.dev/vertex-ai/prediction/sklearn-cpu.0-24:latest")
    # endpoint = aiplatform.Endpoint.create(display_name=endpoint_name)
    # model.deploy(endpoint=endpoint, machine_type="n1-standard-4", min_replica_count=1, max_replica_count=2)
    # print("Model deployed successfully to Vertex AI endpoint!")

# Example usage (stubbed):
# deploy_to_gcp("gs://your-bucket/fraud_model/", "your-gcp-project", "us-central1")



# %% [markdown]
# 
# # Chapter 8 — Simulated Vertex AI Deployment (Local)
# 
# **Purpose:** This chapter provides a fully working simulation of deploying the trained fraud detection model to a local "Vertex AI-like" endpoint using Flask (a REST API), together with SHAP-based explainability, simple logging (CSV, to mimic BigQuery), and an API-key based security check (to mimic IAM).
# 
# **Notes:**
# - This is *fully offline* and requires **no GCP account** or credit card.
# - The cells below add code to: (a) save an available trained model into `artifacts/model/`, (b) create a local Flask server that serves predictions and SHAP explanations, (c) log requests to `logs/predictions_log.csv`, and (d) show how to test the endpoint locally.
# - The server code is written to be runnable from the notebook or the command line. Do **not** run the server cell and server-testing cell at the same time in the same notebook kernel — run them sequentially in separate terminals or comment/uncomment as needed.
# 


# %%

# Requirements
# Uncomment and run the following in your environment if packages are missing.
# NOTE: Running pip install inside some managed notebook environments may require a restart of the kernel afterwards.

# !pip install flask joblib numpy pandas scikit-learn shap requests

print("Requirements listed. Install missing packages if needed.")


# %%

# Robust model + SHAP + LIME save routine
import os, joblib

os.makedirs("artifacts/model", exist_ok=True)

# Candidate variable names
candidates = ["model", "clf", "classifier", "best_model", "final_model"]
saved = False

# Optional: SHAP and LIME
use_shap, use_lime = True, True
try:
    import shap
except:
    use_shap = False
try:
    from lime.lime_tabular import LimeTabularExplainer
except:
    use_lime = False

# Helper function to identify model type
def get_model_type(model):
    if model is None:
        return "None"
    cls_name = model.__class__.__name__
    if cls_name in ["LogisticRegression","RandomForestClassifier"]:
        return cls_name
    if "XGB" in cls_name:
        return "XGBoost"
    if "LGBM" in cls_name:
        return "LightGBM"
    if "CatBoost" in cls_name:
        return "CatBoost"
    return cls_name

# Try to save existing trained model
for name in candidates:
    if name in globals():
        model_obj = globals()[name]
        try:
            model_type = get_model_type(model_obj)

            # Create SHAP explainer if available
            explainer_shap = None
            if use_shap:
                try:
                    explainer_shap = shap.Explainer(model_obj)
                except:
                    explainer_shap = None

            # Create LIME explainer if available
            explainer_lime = None
            if use_lime:
                try:
                    n_features = getattr(model_obj, "n_features_in_", None)
                    if n_features:
                        import numpy as np
                        dummy_data = np.zeros((1, n_features))
                        explainer_lime = LimeTabularExplainer(dummy_data, mode="classification",
                                                             feature_names=[f"f{i}" for i in range(n_features)])
                except:
                    explainer_lime = None

            # Save all as a dictionary
            to_save = {
                "model": model_obj,
                "model_type": model_type,
                "shap_explainer": explainer_shap,
                "lime_explainer": explainer_lime
            }

            joblib.dump(to_save, "artifacts/model/fraud_detection_model.pkl")
            print(f"Saved model '{name}' ({model_type}) with SHAP & LIME to artifacts/model/fraud_detection_model.pkl")
            saved = True
            break
        except Exception as e:
            print(f"Found variable '{name}' but failed to save it: {e}")

# Fallback: create dummy RandomForest for demo if nothing found
if not saved:
    try:
        from sklearn.ensemble import RandomForestClassifier
        import numpy as np
        X_dummy = np.random.rand(50, 5)
        y_dummy = (X_dummy[:,0] + X_dummy[:,1] > 1).astype(int)
        dummy_model = RandomForestClassifier(n_estimators=10, random_state=42).fit(X_dummy, y_dummy)

        # SHAP & LIME for dummy
        explainer_shap = shap.Explainer(dummy_model) if use_shap else None
        explainer_lime = LimeTabularExplainer(X_dummy, mode="classification") if use_lime else None

        to_save = {
            "model": dummy_model,
            "model_type": "RandomForestClassifier(dummy)",
            "shap_explainer": explainer_shap,
            "lime_explainer": explainer_lime
        }

        joblib.dump(to_save, "artifacts/model/fraud_detection_model.pkl")
        print("No trained model found. Created & saved dummy RandomForest with SHAP & LIME for demo purposes.")
    except Exception as e:
        print("Could not create fallback dummy model:", e)


# %%
# %% [markdown]
# ## Robust Model Save Routine with SHAP & LIME (Safe for Pickle)

# %%
# Imports
import os
import joblib
import numpy as np

os.makedirs("artifacts/model", exist_ok=True)

# Candidate variable names
candidates = ["model", "clf", "classifier", "best_model", "final_model"]
saved = False

# Optional: SHAP and LIME
use_shap, use_lime = True, True
try:
    import shap
except:
    use_shap = False
try:
    from lime.lime_tabular import LimeTabularExplainer
except:
    use_lime = False

# Helper function to identify model type
def get_model_type(model):
    if model is None:
        return "None"
    cls_name = model.__class__.__name__
    if cls_name in ["LogisticRegression", "RandomForestClassifier"]:
        return cls_name
    if "XGB" in cls_name:
        return "XGBoost"
    if "LGBM" in cls_name:
        return "LightGBM"
    if "CatBoost" in cls_name:
        return "CatBoost"
    return cls_name

# Helper: Safe save (removes non-pickleable parts if needed)
def safe_save(obj, path):
    try:
        joblib.dump(obj, path)
        return True
    except Exception as e:
        print("Standard joblib dump failed, retrying without LIME/SHAP explainers:", e)
        # Remove non-pickleable parts
        if isinstance(obj, dict):
            obj.pop("shap_explainer", None)
            obj.pop("lime_explainer", None)
        joblib.dump(obj, path)
        print("Saved successfully without explainers.")
        return True

# Try to save existing trained model
for name in candidates:
    if name in globals():
        model_obj = globals()[name]
        try:
            model_type = get_model_type(model_obj)

            # Create SHAP explainer if available
            explainer_shap = None
            if use_shap:
                try:
                    explainer_shap = shap.Explainer(model_obj)
                except Exception as e:
                    print(f"SHAP creation failed: {e}")
                    explainer_shap = None

            # Create LIME explainer if available
            explainer_lime = None
            if use_lime:
                try:
                    n_features = getattr(model_obj, "n_features_in_", None)
                    if n_features:
                        dummy_data = np.zeros((1, n_features))
                        explainer_lime = LimeTabularExplainer(
                            dummy_data, mode="classification",
                            feature_names=[f"f{i}" for i in range(n_features)]
                        )
                except Exception as e:
                    print(f"LIME creation failed: {e}")
                    explainer_lime = None

            # Save all as dictionary
            to_save = {
                "model": model_obj,
                "model_type": model_type,
                "shap_explainer": explainer_shap,
                "lime_explainer": explainer_lime
            }

            safe_save(to_save, "artifacts/model/fraud_detection_model.pkl")
            print(f"Saved model '{name}' ({model_type}) with SHAP & LIME info.")
            saved = True
            break

        except Exception as e:
            print(f"Found variable '{name}' but failed to save it: {e}")

# Fallback: create dummy RandomForest for demo if nothing found
if not saved:
    try:
        from sklearn.ensemble import RandomForestClassifier
        X_dummy = np.random.rand(50, 5)
        y_dummy = (X_dummy[:, 0] + X_dummy[:, 1] > 1).astype(int)
        dummy_model = RandomForestClassifier(n_estimators=10, random_state=42).fit(X_dummy, y_dummy)

        explainer_shap = shap.Explainer(dummy_model) if use_shap else None
        explainer_lime = None
        if use_lime:
            explainer_lime = LimeTabularExplainer(X_dummy, mode="classification")

        to_save = {
            "model": dummy_model,
            "model_type": "RandomForestClassifier(dummy)",
            "shap_explainer": explainer_shap,
            "lime_explainer": explainer_lime
        }

        safe_save(to_save, "artifacts/model/fraud_detection_model.pkl")
        print("No trained model found. Created & saved dummy RandomForest with SHAP & LIME for demo purposes.")

    except Exception as e:
        print("Could not create fallback dummy model:", e)


# %%
import os, joblib, numpy as np

os.makedirs("artifacts/model", exist_ok=True)

candidates = ["model", "clf", "classifier", "best_model", "final_model"]
saved = False

use_shap, use_lime = True, True
try:
    import shap
except:
    use_shap = False
try:
    from lime.lime_tabular import LimeTabularExplainer
except:
    use_lime = False


def get_model_type(model):
    if model is None:
        return "None"
    cls_name = model.__class__.__name__
    if cls_name in ["LogisticRegression","RandomForestClassifier"]:
        return cls_name
    if "XGB" in cls_name:
        return "XGBoost"
    if "LGBM" in cls_name:
        return "LightGBM"
    if "CatBoost" in cls_name:
        return "CatBoost"
    return cls_name


def safe_save(obj, path):
    """Safe joblib save with non-pickleable parts removed."""
    try:
        joblib.dump(obj, path)
        return True
    except Exception as e:
        print("Standard joblib dump failed, retrying without LIME/SHAP explainers:", e)
        # Try again without explainers
        if isinstance(obj, dict):
            obj.pop("shap_explainer", None)
            obj.pop("lime_explainer", None)
        joblib.dump(obj, path)
        print("Saved successfully without explainers.")
        return True


for name in candidates:
    if name in globals():
        model_obj = globals()[name]
        try:
            model_type = get_model_type(model_obj)

            explainer_shap = None
            if use_shap:
                try:
                    explainer_shap = shap.Explainer(model_obj)
                except Exception as e:
                    print(f"SHAP creation failed: {e}")
                    explainer_shap = None

            explainer_lime = None
            if use_lime:
                try:
                    n_features = getattr(model_obj, "n_features_in_", None)
                    if n_features:
                        dummy_data = np.zeros((1, n_features))
                        explainer_lime = LimeTabularExplainer(
                            dummy_data, mode="classification",
                            feature_names=[f"f{i}" for i in range(n_features)]
                        )
                except Exception as e:
                    print(f"LIME creation failed: {e}")
                    explainer_lime = None

            to_save = {
                "model": model_obj,
                "model_type": model_type,
                "shap_explainer": explainer_shap,
                "lime_explainer": explainer_lime
            }

            safe_save(to_save, "artifacts/model/fraud_detection_model.pkl")
            print(f"Saved model '{name}' ({model_type}) with SHAP & LIME info.")
            saved = True
            break

        except Exception as e:
            print(f"Found variable '{name}' but failed to save it: {e}")


if not saved:
    try:
        from sklearn.ensemble import RandomForestClassifier
        X_dummy = np.random.rand(50, 5)
        y_dummy = (X_dummy[:, 0] + X_dummy[:, 1] > 1).astype(int)
        dummy_model = RandomForestClassifier(n_estimators=10, random_state=42).fit(X_dummy, y_dummy)

        explainer_shap = shap.Explainer(dummy_model) if use_shap else None
        explainer_lime = None
        if use_lime:
            explainer_lime = LimeTabularExplainer(X_dummy, mode="classification")

        to_save = {
            "model": dummy_model,
            "model_type": "RandomForestClassifier(dummy)",
            "shap_explainer": explainer_shap,
            "lime_explainer": explainer_lime
        }

        safe_save(to_save, "artifacts/model/fraud_detection_model.pkl")
        print("No trained model found. Created & saved dummy RandomForest with SHAP & LIME for demo purposes.")

    except Exception as e:
        print("Could not create fallback dummy model:", e)


# %%
# %% [markdown]
# # Robust Model Save Routine with SHAP & LIME (Safe Version)

# %%
import os
import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier

os.makedirs("artifacts/model", exist_ok=True)

# Candidate model names in the notebook
candidates = ["model", "clf", "classifier", "best_model", "final_model"]
saved = False

# Optional: check if SHAP/LIME are installed
use_shap, use_lime = True, True
try:
    import shap
except:
    use_shap = False
try:
    from lime.lime_tabular import LimeTabularExplainer
except:
    use_lime = False

# Helper: get model type as string
def get_model_type(model):
    if model is None:
        return "None"
    cls_name = model.__class__.__name__
    return cls_name

# Step 1: find existing model in notebook
for name in candidates:
    if name in globals():
        model_obj = globals()[name]
        print(f"Found model variable: '{name}' ({get_model_type(model_obj)})")
        saved = True
        break

# Step 2: if no model, create dummy RandomForest
if not saved:
    print("No trained model found. Creating dummy RandomForest for demo...")
    X_dummy = np.random.rand(50, 5)
    y_dummy = (X_dummy[:, 0] + X_dummy[:, 1] > 1).astype(int)
    model_obj = RandomForestClassifier(n_estimators=10, random_state=42).fit(X_dummy, y_dummy)
    saved = True

# Step 3: Save only the model + metadata (not full SHAP/LIME objects)
to_save = {
    "model": model_obj,
    "model_type": get_model_type(model_obj),
    "shap_info": {
        "model_class": get_model_type(model_obj)
    },
    "lime_info": {
        "n_features": model_obj.n_features_in_ if hasattr(model_obj, "n_features_in_") else None
    }
}

joblib.dump(to_save, "artifacts/model/fraud_detection_model.pkl")
print("Saved model safely with metadata to recreate SHAP & LIME later.")

# Step 4: Optional instructions to recreate explainers later
print("\nTo recreate explainers after loading:")
print("data = joblib.load('artifacts/model/fraud_detection_model.pkl')")
print("model = data['model']")
if use_shap:
    print("explainer_shap = shap.Explainer(model)")
if use_lime:
    print("explainer_lime = LimeTabularExplainer(np.zeros((1, model.n_features_in_)), mode='classification', feature_names=[f'f{i}' for i in range(model.n_features_in_)])")


# %%

# Write a Flask-based local Vertex AI simulator to disk as "local_vertex_simulator.py".
server_source = r"""# local_vertex_simulator.py
\"\"\"Local Vertex AI Simulator
Run: python local_vertex_simulator.py
This script starts a Flask server that:
- loads a model from artifacts/model/fraud_detection_model.pkl
- serves POST /predict (expects JSON {"features": [ ... ]})
- returns {"prediction": 0/1, "explanation": [...shap values...], "model_version": "..."} 
- logs requests and responses to logs/predictions_log.csv
- enforces a simple API key via header 'x-api-key' (set by API_KEY environment variable)
\"\"\"

import os, joblib, json, csv, time, traceback
from flask import Flask, request, jsonify, abort
import numpy as np

# Optional: import shap lazily so server starts even if shap is heavy
use_shap = True
try:
    import shap
except Exception as e:
    use_shap = False

MODEL_PATH = os.environ.get("MODEL_PATH", "artifacts/model/fraud_detection_model.pkl")
API_KEY = os.environ.get("API_KEY", "demo-secret-key")  # change for demo

app = Flask("local_vertex_simulator")

# load model
try:
    model = joblib.load(MODEL_PATH)
    model_version = getattr(model, "version", "v1")
    print("Loaded model from", MODEL_PATH)
except Exception as e:
    print("Failed to load model:", e)
    model = None
    model_version = "v1-fallback"

# instantiate shap explainer if available
explainer = None
if use_shap and model is not None:
    try:
        explainer = shap.Explainer(model)
    except Exception as e:
        print("SHAP explainer init failed — continuing without SHAP:", e)
        explainer = None

LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "predictions_log.csv")

# Ensure log file has header
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "api_key_valid", "features", "prediction", "shap_values", "error"])

@app.route("/")
def home():
    return "Local Vertex AI Simulator running. Use POST /predict to get predictions."

def log_row(api_key_valid, features, prediction, shap_vals, error=""):
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow([ts, api_key_valid, json.dumps(features), json.dumps(prediction), json.dumps(shap_vals), error])

@app.route("/predict", methods=["POST"])
def predict():
    # API key check
    provided = request.headers.get("x-api-key", "")
    api_key_valid = (provided == API_KEY)
    if not api_key_valid:
        log_row(False, None, None, None, "invalid_api_key")
        return jsonify({"error": "Invalid API key"}), 401

    try:
        payload = request.get_json(force=True)
        features = payload.get("features")
        if features is None:
            raise ValueError("Missing 'features' in JSON payload")

        arr = np.array(features).reshape(1, -1)
        if model is None:
            raise ValueError("Model not loaded")

        prediction = int(model.predict(arr)[0])
        shap_values = None
        if explainer is not None:
            try:
                sv = explainer(arr)
                # convert to plain Python list
                shap_values = sv.values[0].tolist() if hasattr(sv, "values") else None
            except Exception as e:
                shap_values = None

        log_row(True, features, prediction, shap_values, "")

        return jsonify({
            "prediction": prediction,
            "explanation": shap_values,
            "model_version": model_version
        })

    except Exception as e:
        tb = traceback.format_exc()
        log_row(True, None, None, None, str(e))
        return jsonify({"error": str(e), "traceback": tb}), 500

if __name__ == "__main__":
    # Helpful run message
    print("Starting Local Vertex AI Simulator on http://127.0.0.1:8080 - API key is set via API_KEY env var.")
    app.run(host="127.0.0.1", port=8080, debug=False)
"""

# write the server file to disk
with open("local_vertex_simulator.py", "w", encoding="utf-8") as f:
    f.write(server_source)

print("Wrote local_vertex_simulator.py to the notebook working directory.")


# %% [markdown]
# 
# ## How to run the local simulator (recommended from a terminal)
# 
# 1. Set an API key and (optionally) model path. Example (Linux/macOS):
# ```bash
# export API_KEY="demo-secret-key"
# export MODEL_PATH="artifacts/model/fraud_detection_model.pkl"
# python local_vertex_simulator.py
# ```
# 
# Windows (PowerShell):
# ```powershell
# $env:API_KEY="demo-secret-key"
# $env:MODEL_PATH="artifacts/model/fraud_detection_model.pkl"
# python local_vertex_simulator.py
# ```
# 
# 2. Test the endpoint from another terminal or a separate script (example below).
# 


# %%
conda activate fraud_env

# %% [markdown]
# !cd "C:\Users\Kiran Kumar K V N\Desktop\4.Project_Viva\MSc-DS_Dissertation-Package\2.Source-Code\2.1.notebooks" && ^
# set API_KEY=demo-secret-key && ^
# set MODEL_PATH=artifacts/model/fraud_detection_model.pkl && ^


# %%

# Example test script (run this from a different Python process or after starting server)
import requests, os, json
url = "http://127.0.0.1:8080/predict"
headers = {"x-api-key": os.environ.get("API_KEY", "demo-secret-key")}
payload = {"features": [0.1, 0.2, 0.3, 0.4, 0.5]}  # adjust dimension to your model
resp = requests.post(url, json=payload, headers=headers, timeout=10)
print("Status:", resp.status_code)
print("Response:", resp.json())


# %%
import requests, os, json

url = "http://127.0.0.1:8080/predict/lgbm"
headers = {"x-api-key": os.environ.get("API_KEY", "demo-secret-key")}

# Example with 30 features
payload = {"features": [0.0]*30}  # Replace with actual test values if needed

resp = requests.post(url, json=payload, headers=headers, timeout=10)
print("Status:", resp.status_code)
print("Response:", resp.json())


# %%
import requests, os, json

url = "http://127.0.0.1:8080/predict/model"  # <-- use 'model' key
headers = {"x-api-key": os.environ.get("API_KEY", "demo-secret-key")}

payload = {"features": [0.0]*30}  # 30 features required

resp = requests.post(url, json=payload, headers=headers, timeout=10)
print("Status:", resp.status_code)
print("Response:", resp.json())


# %%
import requests, os, json

BASE_URL = "http://127.0.0.1:8080"
MODELS = ["lr", "rf", "xgb", "lgbm", "catboost"]
HEADERS = {"x-api-key": os.environ.get("API_KEY", "demo-secret-key")}
PAYLOAD = {"features": [0.0]*30}  # Replace with actual test values

for model_name in MODELS:
    url = f"{BASE_URL}/predict/{model_name}"
    resp = requests.post(url, json=PAYLOAD, headers=HEADERS, timeout=10)
    print(f"Model: {model_name}")
    print("Status:", resp.status_code)
    print("Response:", json.dumps(resp.json(), indent=2))
    print("-"*60)


# %%

# Utilities: view recent prediction logs saved by the simulator
import pandas as pd, os
log_path = "logs/predictions_log.csv"
if os.path.exists(log_path):
    df = pd.read_csv(log_path)
    display(df.tail(10))
else:
    print("No logs found yet. Start the server and make a prediction to create logs.")


