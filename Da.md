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
