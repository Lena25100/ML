### Краткий анализ матриц корреляций и VIF

* **Сходство Пирсона и Спирмена:** обе матрицы в целом разреженные (преобладают слабые связи около нуля), но в Спирмене чуть заметнее монотонные зависимости внутри блоков кредитной истории, лимитов и дат открытия счетов[cite: 17].
* **Сильные пары признаков:** яркие блоки на тепловых картах ожидаемо возникают между экономически связанными полями — в первую очередь `funded_amnt`, `monthly_payment` и `loan_term_months`, а также счётчиками кредитных линий[cite: 17].
* **Мультиколлинеарность (VIF):** выявлена выраженная избыточность у параметров займа — `funded_amnt` (~52.0), `monthly_payment` (~44.6), `interest_rate` (~18.6) и `grade` (~18.3); у `loan_term_months` (~6.4) она умеренная, а у `tot_num_credit_lines` (~2.4) и `num_open_credit_lines` (~2.3) низкая[cite: 17].

**Вывод для моделей:** для бустинга (`LightGBM` / `XGBoost`) дублирование не критично, а для линейных моделей (`LogisticRegression`) при необходимости стоит учитывать регуляризацию или отбросить одно из дублирующих полей (`funded_amnt` / `monthly_payment`)[cite: 17].

# =====================================================================
# 2.4. Подбор гиперпараметров (CV + Optuna) и выбор лучшей модели
# =====================================================================
import optuna
from sklearn.metrics import (
    RocCurveDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
import shap
import joblib

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Подвыборка для быстрого тюнинга (финальное обучение — на полном X_train)
tune_n = min(200_000, len(X_train))
X_tune, _, y_tune, _ = train_test_split(
    X_train, y_train, train_size=tune_n, stratify=y_train, random_state=RANDOM_STATE
)
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

def tune_model(model_name: str, n_trials: int = 10):
    def objective(trial):
        if model_name == "logreg":
            c_val = trial.suggest_float("C", 1e-3, 10.0, log=True)
            est = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(
                    C=c_val, max_iter=400, class_weight="balanced", random_state=RANDOM_STATE
                )),
            ])
        elif model_name == "lgbm":
            est = LGBMClassifier(
                n_estimators=trial.suggest_int("n_estimators", 150, 400),
                learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                num_leaves=trial.suggest_int("num_leaves", 31, 127),
                subsample=trial.suggest_float("subsample", 0.7, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.7, 1.0),
                n_jobs=-1,
                random_state=RANDOM_STATE,
                verbose=-1,
            )
        elif model_name == "xgb":
            est = XGBClassifier(
                n_estimators=trial.suggest_int("n_estimators", 150, 400),
                learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                max_depth=trial.suggest_int("max_depth", 4, 9),
                subsample=trial.suggest_float("subsample", 0.7, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.7, 1.0),
                tree_method="hist",
                eval_metric="logloss",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )
        else:
            raise ValueError(model_name)

        scores = cross_val_score(est, X_tune, y_tune, cv=cv, scoring="roc_auc", n_jobs=-1)
        return float(scores.mean())

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials)
    return study.best_value, study.best_params

def build_best_estimator(model_name: str, params: dict):
    if model_name == "logreg":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=params["C"], max_iter=400, class_weight="balanced", random_state=RANDOM_STATE
            )),
        ])
    if model_name == "lgbm":
        return LGBMClassifier(**params, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
    if model_name == "xgb":
        return XGBClassifier(
            **params, tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=RANDOM_STATE
        )

tuning_summary = []
best_estimators = {}
for m_name in ["logreg", "lgbm", "xgb"]:
    best_cv_auc, best_params = tune_model(m_name, n_trials=8)  # при нехватке времени поставьте 5
    best_estimators[m_name] = build_best_estimator(m_name, best_params)
    tuning_summary.append({"model": m_name, "cv_roc_auc": best_cv_auc, "best_params": str(best_params)})

cv_df = pd.DataFrame(tuning_summary).sort_values("cv_roc_auc", ascending=False).reset_index(drop=True)
display(cv_df)
cv_df.to_csv(ART_DIR / "cv_tuning_results.csv", index=False)

best_name = cv_df.loc[0, "model"]
best_model = best_estimators[best_name]
best_model.fit(X_train, y_train)
print("Отобрана лучшая модель по CV ROC-AUC:", best_name)

# =====================================================================
# 2.5. Оценка на отложенной выборке и интерпретация
# =====================================================================
y_proba = best_model.predict_proba(X_test)[:, 1]
y_pred = (y_proba >= 0.5).astype(int)

# Weighted accuracy (обратные частоты классов по train) + balanced accuracy
class_freq = y_train.value_counts(normalize=True).to_dict()
sample_weights = y_test.map(lambda c: 1.0 / max(class_freq.get(int(c), 1e-6), 1e-6))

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
display(metrics_df)
metrics_df.to_csv(ART_DIR / "test_metrics.csv", index=False)
print(classification_report(y_test, y_pred, digits=4))

fig, ax = plt.subplots(figsize=(7, 6))
RocCurveDisplay.from_predictions(y_test, y_proba, name=best_name, ax=ax)
ax.set_title(f"ROC-AUC кривая ({best_name})")
plt.tight_layout()
plt.savefig(ART_DIR / "roc_auc_test.png", dpi=150)
plt.show()

# SHAP-интерпретация с учётом типа модели
X_shap = X_test.sample(min(3_000, len(X_test)), random_state=RANDOM_STATE)
if best_name == "logreg":
    scaler = best_model.named_steps["scaler"]
    clf = best_model.named_steps["clf"]
    explainer = shap.LinearExplainer(clf, scaler.transform(X_shap))
    shap_values = explainer(scaler.transform(X_shap))
    shap_values.feature_names = list(X_shap.columns)
else:
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer(X_shap)

plt.figure(figsize=(10, 6))
shap.plots.bar(shap_values, max_display=12, show=False)
plt.tight_layout()
plt.savefig(ART_DIR / "shap_importance.png", dpi=150)
plt.show()

# =====================================================================
# 2.6–2.7. Сохранение модели и архива B_[N]_data.zip
# =====================================================================
model_path = ART_DIR / "best_model.joblib"
joblib.dump(best_model, model_path)

with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(ART_DIR.iterdir()):
        zf.write(p, arcname=p.name)

print("Архив готов:", ZIP_PATH)
print("Файлы в архиве:", zipfile.ZipFile(ZIP_PATH).namelist())
