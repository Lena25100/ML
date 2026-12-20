# 1. Приветственный экран: данные и механизм модели
if page == "О системе, данных и модели":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train строк", "1 604 732")
    c2.metric("Test строк", "534 911")
    c3.metric("Признаков", str(len(expected_features) if expected_features else 27))
    if metrics_df is not None and not metrics_df.empty:
        row = metrics_df.iloc[0]
        c4.metric("Test ROC-AUC", f"{float(row.get('roc_auc', 0)):.4f}")
    else:
        c4.metric("Test ROC-AUC", "fallback")

    st.markdown(
        "- **Исходные данные:** предобработанные таблицы `train_prep.csv` и `test_prep.csv` (целевая переменная `y`, исключены признаки 5-го блока погашения для предотвращения утечки данных).\n"
        "- **Механизм модели:** градиентный бустинг (`XGBClassifier` / лучшая модель из Модуля B, `RANDOM_STATE=67`), оценивающий вероятность кредитного риска; при пороге `0.5` требуется учитывать дисбаланс классов."
    )

    if cv_df is not None and {"model", "cv_roc_auc"}.issubset(cv_df.columns):
        fig_cv = px.bar(
            cv_df,
            x="model",
            y="cv_roc_auc",
            text_auto=".4f",
            title="CV ROC-AUC",
            height=340,
        )
        fig_cv.update_yaxes(range=[0.65, 0.80])
        st.plotly_chart(fig_cv, use_container_width=True)

    if model is not None and test_sample is not None and "y" in test_sample.columns and expected_features:
        X_eval = test_sample[expected_features].astype(np.float32)
        y_eval = test_sample["y"].astype(int).to_numpy()
        probs = model.predict_proba(X_eval)[:, 1]
        preds = (probs >= threshold).astype(int)
        m1, m2, m3 = st.columns(3)
        m1.metric("ROC-AUC (sample)", f"{roc_auc_score(y_eval, probs):.4f}")
        m2.metric("Balanced Acc", f"{balanced_accuracy_score(y_eval, preds):.4f}")
        m3.metric("F1 (класс 1)", f"{f1_score(y_eval, preds, zero_division=0):.4f}")
        cm = confusion_matrix(y_eval, preds, labels=[0, 1])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["0", "1"],
            y=["0", "1"],
            title="Матрица ошибок",
            height=360,
        )
        fig_cm.update_coloraxes(showscale=False)
        st.plotly_chart(fig_cm, use_container_width=True)

    if dep_df is not None:
        st.dataframe(dep_df.head(15), use_container_width=True)


# =====================================================================
# МОДУЛЬ C — «Рекомендательная система кредитного риска»
# Запуск: streamlit run app_credit_risk.py
# =====================================================================
from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from streamlit_option_menu import option_menu

RANDOM_STATE = 67

st.set_page_config(
    page_title="Рекомендательная система кредитного риска",
    page_icon="📊",
    layout="wide",
)


class ConstantFallbackModel:
    """Модель-заглушка с константным предсказанием при отсутствии артефакта Модуля B."""

    def __init__(self, proba_class_1: float = 0.13):
        self.proba_class_1 = float(proba_class_1)

    def predict_proba(self, X):
        n = len(X)
        p1 = np.full(n, self.proba_class_1, dtype=np.float64)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def resolve_artifacts_dir(base_dir: Path) -> Path | None:
    dirs = sorted(base_dir.glob("B_*_artifacts"))
    if dirs:
        return dirs[0]
    zips = sorted(base_dir.glob("B_*_data.zip"))
    if zips:
        target = base_dir / zips[0].stem.replace("_data", "_artifacts")
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zips[0], "r") as zf:
            zf.extractall(target)
        return target
    return None


@st.cache_resource
def load_model_or_fallback(model_path: Path):
    if model_path.exists():
        return joblib.load(model_path), False
    return ConstantFallbackModel(proba_class_1=0.13), True


@st.cache_data
def load_csv_if_exists(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def load_sample_test(path: Path, n_rows: int = 50_000) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path, low_memory=False)
    if len(df) > n_rows:
        return df.sample(n_rows, random_state=RANDOM_STATE).reset_index(drop=True)
    return df


def build_conclusion(proba: float, threshold: float) -> str:
    if proba >= threshold:
        return "Высокий риск задолженности (рекомендуется доп. проверка / отказ)"
    return "Низкий/умеренный риск задолженности (допустимо к рассмотрению)"


base_dir = Path(".")
auto_art_dir = resolve_artifacts_dir(base_dir)

with st.sidebar:
    st.title("Модуль C")
    work_num = st.text_input("Номер рабочего места [N]", value="23")
    art_input = st.text_input(
        "Папка артефактов Модуля B",
        value=str(auto_art_dir) if auto_art_dir else f"B_{work_num}_artifacts",
    )
    art_dir = Path(art_input)
    test_path = Path(st.text_input("Путь к test_prep.csv", value="test_prep.csv"))
    threshold = st.slider("Порог риска P(y=1)", 0.05, 0.95, 0.50, 0.01)

    page = option_menu(
        menu_title="Навигация",
        options=[
            "О системе, данных и модели",
            "Прогноз по клиенту",
            "Загрузка файла и CSV-отчёт",
        ],
        icons=["info-circle", "person-check", "file-earmark-spreadsheet"],
        default_index=0,
    )

model, is_fallback = load_model_or_fallback(art_dir / "best_model.joblib")
cv_df = load_csv_if_exists(art_dir / "cv_tuning_results.csv")
metrics_df = load_csv_if_exists(art_dir / "test_metrics.csv")
dep_df = load_csv_if_exists(art_dir / "dep_X_y.csv")
test_sample = load_sample_test(test_path, n_rows=50_000)

expected_features = (
    list(model.feature_names_in_)
    if hasattr(model, "feature_names_in_")
    else ([c for c in test_sample.columns if c != "y"] if test_sample is not None else [])
)

st.markdown("## Рекомендательная система кредитного риска")
if is_fallback:
    st.warning("Файл `best_model.joblib` не найден — активирована модель-заглушка с константным прогнозом.")

# 1. Приветственный экран: данные и механизм модели
if page == "О системе, данных и модели":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train строк", "1 604 732")
    c2.metric("Test строк", "534 911")
    c3.metric("Признаков", str(len(expected_features) if expected_features else 27))
    if metrics_df is not None and not metrics_df.empty:
        row = metrics_df.iloc[0]
        c4.metric("Test ROC-AUC", f"{float(row.get('roc_auc', 0)):.4f}")
    else:
        c4.metric("Test ROC-AUC", "fallback")

    st.markdown(
        "- **Исходные данные:** предобработанные таблицы `train_prep.csv` и `test_prep.csv` (целевая переменная `y`, исключены признаки 5-го блока погашения для предотвращения утечки данных).\n"
        "- **Механизм модели:** градиентный бустинг (`XGBClassifier` / лучшая модель из Модуля B, `RANDOM_STATE=67`), оценивающий вероятность кредитного риска; при пороге `0.5` требуется учитывать дисбаланс классов."
    )

    if cv_df is not None and {"model", "cv_roc_auc"}.issubset(cv_df.columns):
        st.plotly_chart(px.bar(cv_df, x="model", y="cv_roc_auc", text_auto=".4f", title="CV ROC-AUC"), use_container_width=True)

    if model is not None and test_sample is not None and "y" in test_sample.columns and expected_features:
        X_eval = test_sample[expected_features].astype(np.float32)
        y_eval = test_sample["y"].astype(int).to_numpy()
        probs = model.predict_proba(X_eval)[:, 1]
        preds = (probs >= threshold).astype(int)
        m1, m2, m3 = st.columns(3)
        m1.metric("ROC-AUC (sample)", f"{roc_auc_score(y_eval, probs):.4f}")
        m2.metric("Balanced Acc", f"{balanced_accuracy_score(y_eval, preds):.4f}")
        m3.metric("F1 (класс 1)", f"{f1_score(y_eval, preds, zero_division=0):.4f}")
        cm = confusion_matrix(y_eval, preds, labels=[0, 1])
        st.plotly_chart(px.imshow(cm, text_auto=True, x=["0", "1"], y=["0", "1"], title="Матрица ошибок"), use_container_width=True)

    for fname, cap in [("models_comparison.png", "Сравнение моделей"), ("roc_auc_test.png", "ROC-AUC"), ("shap_importance.png", "SHAP")]:
        p = art_dir / fname
        if p.exists():
            st.image(str(p), caption=cap, use_container_width=True)

    if dep_df is not None:
        st.dataframe(dep_df.head(15), use_container_width=True)

# 2. Предсказание по одному клиенту
elif page == "Прогноз по клиенту":
    if not expected_features:
        st.error("Не определена сигнатура признаков модели. Укажите `test_prep.csv` или модель с `feature_names_in_`.")
    else:
        defaults = (
            test_sample[expected_features].median(numeric_only=True).to_dict()
            if test_sample is not None
            else {c: 0.0 for c in expected_features}
        )
        inputs = {}
        cols = st.columns(3)
        for i, col_name in enumerate(expected_features):
            with cols[i % 3]:
                inputs[col_name] = st.number_input(col_name, value=float(defaults.get(col_name, 0.0)), format="%.4f")

        X_one = pd.DataFrame([inputs])[expected_features].astype(np.float32)
        proba = float(model.predict_proba(X_one)[0, 1])
        pred = int(proba >= threshold)
        conclusion = build_conclusion(proba, threshold)

        st.plotly_chart(
            go.Figure(go.Indicator(mode="gauge+number", value=proba * 100, title={"text": "Риск дефолта, %"})),
            use_container_width=True,
        )
        st.write(f"**Прогноз:** `{pred}` | **Вероятность:** `{proba:.4f}` | **Заключение:** {conclusion}")

        single_out = X_one.copy()
        single_out["default_proba"] = proba
        single_out["prediction"] = pred
        single_out["conclusion"] = conclusion
        st.download_button(
            "Скачать заключение клиента (CSV)",
            data=single_out.to_csv(index=False).encode("utf-8"),
            file_name=f"client_risk_C_{work_num}.csv",
            mime="text/csv",
        )

# 3. Загрузка файла и выгрузка CSV с сигнатурой (входные данные + предсказание)
elif page == "Загрузка файла и CSV-отчёт":
    if not expected_features:
        st.error("Не определена сигнатура признаков модели.")
    else:
        uploaded = st.file_uploader("Загрузите CSV или Parquet с данными клиентов", type=["csv", "parquet"])
        if uploaded is not None:
            batch_df = pd.read_parquet(uploaded) if uploaded.name.endswith(".parquet") else pd.read_csv(uploaded, low_memory=False)
            missing = [c for c in expected_features if c not in batch_df.columns]
            if missing:
                st.error(f"Отсутствуют колонки по сигнатуре модели: {missing}")
            else:
                X_batch = batch_df[expected_features].astype(np.float32)
                probs = model.predict_proba(X_batch)[:, 1]
                preds = (probs >= threshold).astype(int)

                result_df = batch_df.copy()
                result_df["default_proba"] = probs
                result_df["prediction"] = preds
                result_df["conclusion"] = [build_conclusion(float(p), threshold) for p in probs]

                st.dataframe(result_df.head(50), use_container_width=True)
                st.download_button(
                    "Скачать результат предсказания (.csv)",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"predictions_C_{work_num}.csv",
                    mime="text/csv",
                )




ROC-кривая xgb (AUC = 0.7519, на графике 0.75) подтверждает устойчивое ранжирование риска без просадки относительно кросс-валидации (0.7527), но при пороге 0.5 и дисбалансе классов модель почти не ловит дефолты (recall = 0.0054, F1 = 0.0108, balanced_accuracy = 0.5024). По CV ROC-AUC лидируют бустинги xgb (0.7527) и lgbm (0.7525), заметно опережая линейный бейзлайн logreg (0.7328).

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Используем результаты CV из cv_df (если уже посчитан в ноутбуке);
# ниже задан fallback по значениям с экрана для всех 3 моделей.
if "cv_df" in globals() and {"model", "cv_roc_auc"}.issubset(cv_df.columns):
    comp_df = cv_df.copy()
else:
    comp_df = pd.DataFrame({
        "model": ["xgb", "lgbm", "logreg"],
        "cv_roc_auc": [0.752714, 0.752546, 0.732750],
    })

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

# 1. Сравнение всех моделей по CV ROC-AUC
sns.barplot(data=comp_df, x="model", y="cv_roc_auc", ax=axes[0])
axes[0].set_title("Сравнение моделей по CV ROC-AUC")
axes[0].set_xlabel("Модель")
axes[0].set_ylabel("CV ROC-AUC")
axes[0].set_ylim(0.70, 0.78)
for p in axes[0].patches:
    axes[0].annotate(
        f"{p.get_height():.4f}",
        (p.get_x() + p.get_width() / 2, p.get_height()),
        ha="center", va="bottom", fontsize=9,
    )

# 2. Тестовые метрики лучшей модели (xgb) на пороге 0.5
xgb_test_df = pd.DataFrame({
    "metric": ["ROC-AUC", "Balanced Acc", "Weighted Acc", "F1 (class 1)"],
    "value": [0.75186, 0.502432, 0.502432, 0.010796],
})
sns.barplot(data=xgb_test_df, x="metric", y="value", ax=axes[1])
axes[1].set_title("Метрики лучшей модели (xgb) на тесте")
axes[1].set_xlabel("Метрика")
axes[1].set_ylabel("Значение")
axes[1].set_ylim(0, 0.85)
for p in axes[1].patches:
    axes[1].annotate(
        f"{p.get_height():.3f}",
        (p.get_x() + p.get_width() / 2, p.get_height()),
        ha="center", va="bottom", fontsize=9,
    )

plt.tight_layout()
if "ART_DIR" in globals():
    plt.savefig(ART_DIR / "models_comparison.png", dpi=150)
plt.show()




from IPython.display import Markdown, display

text = """
### 2.3. Оценка зависимостей с целевой переменной (dep_X_y)

Наибольший вклад в разделение классов показывают параметры цены и качества кредита, а также временной сдвиг портфеля: по mutual_info лидируют interest_rate (0.0422), grade (0.0304), issue_date_year (0.0251) и disbursement_method (0.0247), а по rf_importance — grade (0.2192), issue_date_year (0.1716) и interest_rate (0.1493). Знак spearman_y для issue_date_year отрицательный (-0.1488), что отражает изменение доли дефолтов по годам выдачи. Сочетание нелинейных (mutual_info, rf_importance) и линейно-ранговых (f_classif, spearman_y) метрик оправдано, поскольку часть признаков имеет пороговую или категориальную природу.

### 2.4. Обоснование выбора моделей классификации

**LogisticRegression** (в связке со StandardScaler) — обязательный линейный бейзлайн для кредитного скоринга: прозрачен, быстро сходится и показывает ориентир качества (CV ROC-AUC = 0.7328).

**LightGBM** (LGBMClassifier) — гистограммный градиентный бустинг, рассчитанный на большие табличные выборки и нелинейные взаимодействия; показал результат почти на уровне лидера (CV ROC-AUC = 0.7525).

**XGBoost** (XGBClassifier, tree_method="hist") — ансамбль деревьев с регуляризацией, лучше остальных справившийся с кросс-валидацией (CV ROC-AUC = 0.7527), поэтому выбран в качестве лучшей модели.

### 2.5. Оценка на отложенной выборке и метрики (xgb)

На тесте (534 911 записей) модель xgb достигла ROC-AUC = 0.7519 (устойчивое обобщение без просадки относительно CV), но при стандартном пороге 0.5 даёт сильный перекос в сторону класса 0: precision для класса 1 — 0.5835, recall — 0.0054, F1-score — 0.0108, а weighted_accuracy и balanced_accuracy равны 0.5024. Это типичный эффект дисбаланса классов (464 982 против 69 929): модель хорошо ранжирует риски (ROC-AUC), но для бинарного решения по дефолтам порог 0.5 нужно сдвигать (или учитывать веса классов при обучении).

### Интерпретация лучшей модели (SHAP)

По mean(|SHAP value|) наибольшее влияние на предсказания xgb оказывают issue_date_year (+0.53), grade (+0.42), issue_date_month (+0.11) и interest_rate (+0.10), за ними следуют home_ownership_status (+0.09), dept_paym_income_ratio, addr_state, num_inq_in_6mths, annual_income (около +0.06). Высокий вес issue_date_year и issue_date_month означает, что модель чувствительна к временному дрейфу кредитного портфеля, поэтому при внедрении в продакшн нужен регулярный мониторинг стабильности признаков и переобучение.
"""

display(Markdown(text))
