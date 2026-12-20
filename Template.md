# =====================================================================
# МОДУЛЬ В — ЕДИНЫЙ БЛОК (п. 2.1–2.7)
# Используются только разрешённые библиотеки + стандартный Python
# =====================================================================
import warnings
import zipfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from IPython.display import Markdown, display
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# --- Настройки ---
RANDOM_STATE = 67
WORK_NUMBER = "23"  # замените на ваш номер рабочего места
DATA_DIR = Path(".")
ART_DIR = Path(f"B_{WORK_NUMBER}_artifacts")
ZIP_PATH = Path(f"B_{WORK_NUMBER}_data.zip")
ART_DIR.mkdir(parents=True, exist_ok=True)
np.random.seed(RANDOM_STATE)

# --- Загрузка данных ---
train_df = pd.read_csv(DATA_DIR / "train_prep.csv", low_memory=False)
test_df = pd.read_csv(DATA_DIR / "test_prep.csv", low_memory=False)

target_col = "y" if "y" in train_df.columns else train_df.columns[-1]
feature_cols = [c for c in train_df.columns if c != target_col]

X_train = train_df[feature_cols].astype(np.float32)
y_train = train_df[target_col].astype(np.int8)
X_test = test_df[feature_cols].astype(np.float32)
y_test = test_df[target_col].astype(np.int8)

del train_df, test_df

# ---------------------------------------------------------------------
# 2.1. Подбор алгоритмов для выявления зависимостей (обоснование)
# ---------------------------------------------------------------------
display(Markdown("""
### 2.1. Подбор алгоритмов для выявления зависимостей
- **Между входными признаками (4 алгоритма):**
  1. **Корреляция Пирсона** — оценка линейных связей.
  2. **Корреляция Спирмена** — оценка монотонных (ранговых) связей, устойчивая к выбросам.
  3. **Тау Кендалла** — ранговая мера согласованности порядков.
  4. **VIF (`statsmodels`)** — диагностика мультиколлинеарности между признаками.
- **Между признаками и целевой переменной `y` (4 алгоритма):**
  1. **Mutual Information (`mutual_info_classif`)** — выявление нелинейных зависимостей.
  2. **ANOVA F-test (`f_classif`)** — линейная разделимость классов.
  3. **Корреляция Спирмена с `y`** — сила и направление монотонной связи с риском.
  4. **Важность признаков в `RandomForestClassifier`** — многомерный учёт взаимодействий.
"""))

# ---------------------------------------------------------------------
# 2.2. Оценка зависимостей между входными признаками (X - X)
# ---------------------------------------------------------------------
X_dep = X_train.sample(min(100_000, len(X_train)), random_state=RANDOM_STATE)

corr_pearson = X_dep.corr(method="pearson")
corr_spearman = X_dep.corr(method="spearman")
corr_kendall = (
    X_dep.sample(min(15_000, len(X_dep)), random_state=RANDOM_STATE)
    .corr(method="kendall")
)

# VIF через statsmodels на стандартизованной подвыборке
X_vif_s = X_dep.sample(min(30_000, len(X_dep)), random_state=RANDOM_STATE)
X_vif_scaled = StandardScaler().fit_transform(X_vif_s)
vif_vals = [variance_inflation_factor(X_vif_scaled, i) for i in range(X_vif_scaled.shape[1])]
vif_df = (
    pd.DataFrame({"feature": feature_cols, "vif": vif_vals})
    .sort_values("vif", ascending=False)
    .reset_index(drop=True)
)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sns.heatmap(corr_pearson, cmap="coolwarm", center=0, ax=axes[0], cbar=True)
axes[0].set_title("Матрица корреляций Пирсона (X - X)")
sns.heatmap(corr_spearman, cmap="coolwarm", center=0, ax=axes[1], cbar=True)
axes[1].set_title("Матрица корреляций Спирмена (X - X)")
plt.tight_layout()
plt.savefig(ART_DIR / "corr_X_X.png", dpi=150)
plt.show()

display(Markdown("### 2.2. Топ-10 признаков по мультиколлинеарности (VIF)"))
display(vif_df.head(10))

corr_pearson.to_csv(ART_DIR / "corr_pearson.csv")
corr_spearman.to_csv(ART_DIR / "corr_spearman.csv")
corr_kendall.to_csv(ART_DIR / "corr_kendall.csv")
vif_df.to_csv(ART_DIR / "vif.csv", index=False)

# ---------------------------------------------------------------------
# 2.3. Оценка зависимостей с целевой переменной (X - y)
# ---------------------------------------------------------------------
sub_idx = X_train.sample(min(150_000, len(X_train)), random_state=RANDOM_STATE).index
X_sub = X_train.loc[sub_idx]
y_sub = y_train.loc[sub_idx]

mi_scores = mutual_info_classif(X_sub, y_sub, random_state=RANDOM_STATE)
f_scores, _ = f_classif(X_sub, y_sub)
spearman_y = X_sub.apply(lambda s: s.corr(y_sub, method="spearman")).fillna(0.0).values

rf_dep = RandomForestClassifier(
    n_estimators=100, max_depth=10, n_jobs=-1, random_state=RANDOM_STATE
)
rf_dep.fit(X_sub, y_sub)

dep_y_df = (
    pd.DataFrame({
        "feature": feature_cols,
        "mutual_info": mi_scores,
        "f_classif": np.nan_to_num(f_scores, nan=0.0),
        "spearman_y": spearman_y,
        "spearman_abs_y": np.abs(spearman_y),
        "rf_importance": rf_dep.feature_importances_,
    })
    .sort_values("mutual_info", ascending=False)
    .reset_index(drop=True)
)

plt.figure(figsize=(10, 6))
sns.barplot(data=dep_y_df.head(12), y="feature", x="mutual_info")
plt.title("Топ-12 признаков по Mutual Information с целевой переменной y")
plt.tight_layout()
plt.savefig(ART_DIR / "dep_X_y_mi.png", dpi=150)
plt.show()

display(Markdown("### 2.3. Топ-12 признаков по влиянию на целевую переменную `y`"))
display(dep_y_df.head(12))
dep_y_df.to_csv(ART_DIR / "dep_X_y.csv", index=False)

# ---------------------------------------------------------------------
# 2.4. Выбор моделей и настройка гиперпараметров (CV на подвыборке)
# ---------------------------------------------------------------------
display(Markdown("""
### 2.4. Обоснование выбора моделей классификации
1. **`LogisticRegression`** — быстрый линейный бейзлайн для задачи кредитного скоринга.
2. **`LightGBM` (`LGBMClassifier`)** — гистограммный градиентный бустинг: оптимален по скорости и памяти на выборках >1.6 млн строк.
3. **`XGBoost` (`XGBClassifier`)** — высокопроизводительный градиентный бустинг с регуляризацией, хорошо улавливает нелинейные взаимодействия признаков.
"""))

tune_n = min(200_000, len(X_train))
X_tune, _, y_tune, _ = train_test_split(
    X_train, y_train, train_size=tune_n, stratify=y_train, random_state=RANDOM_STATE
)

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

model_grid = {
    "LogReg_C0.1": make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=300, class_weight="balanced", random_state=RANDOM_STATE),
    ),
    "LogReg_C1.0": make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=300, class_weight="balanced", random_state=RANDOM_STATE),
    ),
    "LGBM_d6_lr0.05": LGBMClassifier(
        n_estimators=250, learning_rate=0.05, max_depth=6, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1
    ),
    "LGBM_d10_lr0.08": LGBMClassifier(
        n_estimators=300, learning_rate=0.08, max_depth=10, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1
    ),
    "XGB_d5_lr0.05": XGBClassifier(
        n_estimators=250, learning_rate=0.05, max_depth=5, tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=RANDOM_STATE
    ),
    "XGB_d7_lr0.08": XGBClassifier(
        n_estimators=300, learning_rate=0.08, max_depth=7, tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=RANDOM_STATE
    ),
}

cv_rows = []
for name, est in model_grid.items():
    scores = cross_val_score(est, X_tune, y_tune, cv=cv, scoring="roc_auc", n_jobs=-1)
    cv_rows.append({
        "model": name,
        "cv_roc_auc_mean": float(scores.mean()),
        "cv_roc_auc_std": float(scores.std()),
    })

cv_df = pd.DataFrame(cv_rows).sort_values("cv_roc_auc_mean", ascending=False).reset_index(drop=True)
display(cv_df)
cv_df.to_csv(ART_DIR / "cv_results.csv", index=False)

best_name = cv_df.loc[0, "model"]
best_model = model_grid[best_name]
best_model.fit(X_train, y_train)

# ---------------------------------------------------------------------
# 2.5. Оценка на тесте и интерпретация через SHAP
# ---------------------------------------------------------------------
y_proba = best_model.predict_proba(X_test)[:, 1]
y_pred = (y_proba >= 0.5).astype(int)

freq_map = y_train.value_counts(normalize=True).to_dict()
sample_weights = y_test.map(lambda c: 1.0 / max(freq_map.get(int(c), 1e-6), 1e-6))

weighted_acc = float(accuracy_score(y_test, y_pred, sample_weight=sample_weights))
bal_acc = float(balanced_accuracy_score(y_test, y_pred))
f1_val = float(f1_score(y_test, y_pred))
roc_auc_val = float(roc_auc_score(y_test, y_proba))

metrics_df = pd.DataFrame([{
    "best_model": best_name,
    "weighted_accuracy": weighted_acc,
    "balanced_accuracy": bal_acc,
    "f1_score": f1_val,
    "roc_auc": roc_auc_val,
}])
display(Markdown(f"### 2.5. Итоговые метрики лучшей модели (`{best_name}`) на тесте"))
display(metrics_df)
metrics_df.to_csv(ART_DIR / "test_metrics.csv", index=False)
print(classification_report(y_test, y_pred, digits=4))

fig, ax = plt.subplots(figsize=(7, 6))
RocCurveDisplay.from_predictions(y_test, y_proba, name=best_name, ax=ax)
ax.set_title(f"ROC-AUC кривая ({best_name})")
plt.tight_layout()
plt.savefig(ART_DIR / "roc_auc_test.png", dpi=150)
plt.show()

# SHAP-интерпретация на подвыборке теста
X_shap = X_test.sample(min(5_000, len(X_test)), random_state=RANDOM_STATE)
explainer = shap.Explainer(best_model, X_shap)
shap_values = explainer(X_shap)

plt.figure(figsize=(10, 6))
shap.plots.bar(shap_values, max_display=12, show=False)
plt.tight_layout()
plt.savefig(ART_DIR / "shap_importance.png", dpi=150)
plt.show()

# ---------------------------------------------------------------------
# 2.6–2.7. Сохранение модели и упаковка архива B_[N]_data.zip
# ---------------------------------------------------------------------
model_path = ART_DIR / "best_model.joblib"
joblib.dump(best_model, model_path)

with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for file_path in sorted(ART_DIR.iterdir()):
        zf.write(file_path, arcname=file_path.name)

archived_files = sorted(zipfile.ZipFile(ZIP_PATH).namelist())
display(Markdown(f"""
### 2.6–2.7. Отчёт по модулю В
- **Лучшая модель:** `{best_name}`, обучена на полном `train_prep.csv` и сохранена в `{model_path}`.
- **Метрики на тесте:** `weighted_accuracy = {weighted_acc:.4f}`, `balanced_accuracy = {bal_acc:.4f}`, `F1 = {f1_val:.4f}`, `ROC-AUC = {roc_auc_val:.4f}`.
- **Состав `{ZIP_PATH}`:** `{", ".join(archived_files)}`.
"""))
