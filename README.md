```python
data = pd.read_csv('data.csv')
labels = pd.read_csv('labels.csv')

print("data shape:", data.shape)
print("labels shape:", labels.shape)
print("\ndata columns:",
data.columns.tolist())
print("\nlabels columns:",
labels.columns.tolist())
print("\ndata head:")
display(data.head())
print("\nlabels head:")
display(labels.head())
print("\ndata info:")
data.info()
print("\nlabels info:")
labels.info()
```

import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# =====================================================================
# Настройки артефактов и параметров эксперимента (сохраняем ваш сид 67)
# =====================================================================
WORK_NUMBER = "N"  # Номер рабочего места для имён файлов A_[N]_data.zip и отчёта
DATA_DIR = Path("/home/enijameflora/Desktop/New Folder")  # Папка с исходными файлами
ART_DIR = Path(f"A_{WORK_NUMBER}_artifacts")  # Временная папка для артефактов модуля
ZIP_PATH = Path(f"A_{WORK_NUMBER}_data.zip")  # Итоговый архив для сдачи
DROP_LEAKAGE = True  # Исключать ли блок 5 (пост-фактум поля погашения) из обучения

# Создаём директорию для артефактов, если её ещё нет
ART_DIR.mkdir(parents=True, exist_ok=True)

# Список полей из 5-го блока («Текущий статус обслуживания и погашения займа»).
# Они содержат фактические выплаты/штрафы и могут вызывать утечку таргета (data leakage).
LEAKAGE_COLS = [
    "remaining_princ_for_tot_amnt_fund",
    "paym_rec_for_tot_amt_fund",
    "princ_rec",
    "interest_rec",
    "late_fees_rec",
]

# =====================================================================
# 1.1. Определение итогового набора полей (признаки X и целевая метка y)
# =====================================================================
# Извлекаем целевую переменную в виде 1D Series (в вашем файле колонка называется 'y')
y = labels["y"] if "y" in labels.columns else labels.iloc[:, 0]

# Находим те поля утечки, которые реально присутствуют в загруженном data
leakage_present = [col for col in LEAKAGE_COLS if col in data.columns]

# Формируем итоговый набор признаков X (с удалением блока 5 при DROP_LEAKAGE=True)
if DROP_LEAKAGE and leakage_present:
    X = data.drop(columns=leakage_present)
else:
    X = data

print(f"Итоговое число признаков в X: {X.shape[1]}")
print(f"Исключённые поля утечки: {leakage_present if DROP_LEAKAGE else []}")

# =====================================================================
# 1.2. Базовое профилирование итоговой структуры данных
# =====================================================================
# Считаем пропуски и долю пропусков по каждому признаку
missing_cnt = X.isna().sum()
missing_pct = (X.isna().mean() * 100).round(2)

# Для 2.1+ млн строк полный nunique по всем столбцам может быть долгим,
# поэтому берём быструю оценку на выборке (при необходимости можно заменить на X.nunique())
sample_for_card = X.iloc[:200_000] if len(X) > 200_000 else X
nunique_est = sample_for_card.nunique(dropna=True)

# Собираем сводную таблицу профилирования признаков
profile_df = pd.DataFrame({
    "dtype": X.dtypes.astype(str),
    "missing_cnt": missing_cnt.values,
    "missing_pct": missing_pct.values,
    "nunique_est_200k": nunique_est.values,
}, index=X.columns)

# Оцениваем объём памяти (в мегабайтах) и дубликаты
mem_mb = X.memory_usage(deep=True).sum() / (1024 ** 2)
dup_sample_cnt = int(sample_for_card.duplicated().sum())

print(f"Объём памяти признаков X: {mem_mb:.2f} МБ")
print(f"Дубликатов строк в выборке (до 200k строк): {dup_sample_cnt}")
print("Баланс целевого признака y (доли):")
display(y.value_counts(normalize=True, dropna=False).round(4))
display(profile_df)

# Описательные статистики для числовых и категориальных признаков
num_cols_raw = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols_raw = [c for c in X.columns if c not in num_cols_raw]

if num_cols_raw:
    print("Описательные статистики (числовые признаки):")
    display(X[num_cols_raw].describe().T)

if cat_cols_raw:
    print("Описательные статистики (категориальные признаки):")
    display(X[cat_cols_raw].describe().T)

# =====================================================================
# 1.3. Разбиение на обучающую и тестовую выборки (80/20)
# =====================================================================
# Используем стратифицированное разбиение (stratify=y), чтобы доли классов
# в train и test совпадали, и фиксируем RANDOM_STATE = 67 для воспроизводимости.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=RANDOM_STATE,
)

print(f"Train: {X_train.shape}, доля y=1: {y_train.mean():.4f}")
print(f"Test:  {X_test.shape}, доля y=1: {y_test.mean():.4f}")

# =====================================================================
# 1.4. Предобработка данных (все статистики считаем строго по train)
# =====================================================================
# Делаем копии сплитов, чтобы не портить исходные объекты
X_train_proc = X_train.copy()
X_test_proc = X_test.copy()

# 1) Удаляем полные дубликаты внутри обучающей выборки (с учётом y_train),
#    чтобы модель не завышала качество на повторяющихся записях.
train_with_y = X_train_proc.copy()
train_with_y["__y__"] = y_train.values
keep_mask = ~train_with_y.duplicated()
X_train_proc = X_train_proc.loc[keep_mask].copy()
y_train_proc = y_train.loc[keep_mask].copy()
print(f"Удалено дубликатов в train: {int((~keep_mask).sum())}")

# 2) Преобразуем стаж emp_length из строк ('10+ years', '< 1 year', и т.д.)
#    в числовой признак (годы), чтобы сохранить его порядок.
if "emp_length" in X_train_proc.columns:
    emp_map = {
        "< 1 year": 0.0,
        "1 year": 1.0,
        "2 years": 2.0,
        "3 years": 3.0,
        "4 years": 4.0,
        "5 years": 5.0,
        "6 years": 6.0,
        "7 years": 7.0,
        "8 years": 8.0,
        "9 years": 9.0,
        "10+ years": 10.0,
    }
    X_train_proc["emp_length"] = X_train_proc["emp_length"].map(emp_map)
    X_test_proc["emp_length"] = X_test_proc["emp_length"].map(emp_map)

# 3) Порядковое кодирование grade вида A1..G5 -> 1..35 (сохраняем иерархию риска)
if "grade" in X_train_proc.columns:
    letters = list("ABCDEFG")
    grade_order = {
        f"{letter}{sub}": idx
        for idx, letter in enumerate(letters, start=1)
        for sub in range(1, 6)
    }
    X_train_proc["grade"] = X_train_proc["grade"].map(grade_order)
    X_test_proc["grade"] = X_test_proc["grade"].map(grade_order)

# 4) Числовые признаки: заполняем пропуски медианой по train и ограничиваем
#    экстремальные выбросы квантилями [0.005, 0.995] (winsorization).
num_cols = X_train_proc.select_dtypes(include=[np.number]).columns.tolist()
train_medians = X_train_proc[num_cols].median()
q_low = X_train_proc[num_cols].quantile(0.005)
q_high = X_train_proc[num_cols].quantile(0.995)

X_train_proc[num_cols] = (
    X_train_proc[num_cols]
    .fillna(train_medians)
    .clip(lower=q_low, upper=q_high, axis=1)
)
X_test_proc[num_cols] = (
    X_test_proc[num_cols]
    .fillna(train_medians)
    .clip(lower=q_low, upper=q_high, axis=1)
)

# 5) Категориальные признаки (включая высококардинальный emp_title):
#    заменяем пропуски на 'MISSING' и применяем frequency encoding по train.
cat_cols = [c for c in X_train_proc.columns if c not in num_cols]
for col in cat_cols:
    tr_series = X_train_proc[col].fillna("MISSING").astype(str)
    te_series = X_test_proc[col].fillna("MISSING").astype(str)
    freq_map = tr_series.value_counts(normalize=True)
    X_train_proc[col] = tr_series.map(freq_map).fillna(0.0).astype("float32")
    X_test_proc[col] = te_series.map(freq_map).fillna(0.0).astype("float32")

# Понижаем float64 -> float32 для числовых колонок, чтобы сэкономить RAM и диск
for col in num_cols:
    if pd.api.types.is_float_dtype(X_train_proc[col]):
        X_train_proc[col] = X_train_proc[col].astype("float32")
        X_test_proc[col] = X_test_proc[col].astype("float32")

print("Пропусков после предобработки (train / test):",
      int(X_train_proc.isna().sum().sum()),
      "/",
      int(X_test_proc.isna().sum().sum()))

# =====================================================================
# 1.5. Сохранение артефактов и упаковка в A_[N]_data.zip
# =====================================================================
# Сохраняем обработанные выборки и профиль признаков в parquet/csv
X_train_proc.to_parquet(ART_DIR / "X_train.parquet", index=False)
X_test_proc.to_parquet(ART_DIR / "X_test.parquet", index=False)
y_train_proc.to_frame("y").to_parquet(ART_DIR / "y_train.parquet", index=False)
y_test.to_frame("y").to_parquet(ART_DIR / "y_test.parquet", index=False)
profile_df.to_csv(ART_DIR / "feature_profile.csv")

# Упаковываем все файлы из ART_DIR в единый архив A_[N]_data.zip
with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for file_path in sorted(ART_DIR.iterdir()):
        zf.write(file_path, arcname=file_path.name)

print(f"Архив сформирован: {ZIP_PATH}")

Ниже — готовые текстовые пояснения для markdown-ячеек отчёта по Модулю А (1.1–1.5), которые можно скопировать напрямую в ноутбук.

### 1.1. Загрузка и определение итогового набора полей
Исходные данные представлены двумя таблицами: признаковым описанием кредитных заявок (`dataset.csv`, 2 139 643 строки, 45 столбцов) и отдельным файлом целевой переменной (`target.csv`, столбец `y`, тип `int64`)[cite: 1, 7, 8]. Для защиты от утечки целевой информации (data leakage) при обучении модели из итогового набора признаков `X` исключаются поля 5-го блока («Текущий статус обслуживания и погашения займа»: `remaining_princ_for_tot_amnt_fund`, `paym_rec_for_tot_amt_fund`, `princ_rec`, `interest_rec`, `late_fees_rec`), поскольку они отражают фактические выплаты и штрафы после выдачи кредита[cite: 1, 2, 6, 7].

### 1.2. Описание итоговой структуры данных и профилирование
Для каждого отобранного атрибута формируется сводный профиль: тип данных (`dtype`), число и доля пропусков, оценка кардинальности на выборке (для ускорения работы на 2.1+ млн строк) и объём занимаемой памяти[cite: 2, 7, 8]. Дополнительно рассчитываются описательные статистики для числовых и категориальных признаков, проверяется наличие дубликатов и выводится баланс классов целевой переменной `y`[cite: 2, 7, 8].

### 1.3. Разбиение на обучающую и тестовую выборки
Данные разделены на обучающую (`80%`) и тестовую (`20%`) выборки с помощью стратифицированного разбиения (`stratify=y`) и фиксированным `RANDOM_STATE = 67`[cite: 2, 8]. Стратификация нужна, чтобы доли классов дефолтных и благонадёжных заёмщиков сохранялись одинаковыми в обоих сплитах, а фиксация сида обеспечивает воспроизводимость эксперимента[cite: 2, 3, 8].

### 1.4. Предобработка данных
Все преобразования обучаются строго на `train` и затем применяются к `test`, чтобы избежать утечки данных из валидации:
* Удаляются полные дубликаты внутри обучающей выборки с синхронизацией целевой метки `y`.
* Признак `emp_length` переводится из текстовых интервалов (`< 1 year` … `10+ years`) в числовую шкалу стажа[cite: 4, 7].
* Рейтинг `grade` (`A1`–`G5`) кодируется порядковыми числами с сохранением иерархии риска[cite: 3, 7].
* Числовые признаки заполняются медианой по `train` (устойчива к скосам) и ограничиваются квантилями `[0.005, 0.995]` (`clip`) для сглаживания экстремальных выбросов.
* Категориальные признаки (включая высококардинальный `emp_title`) после замены пропусков на `MISSING` кодируются частотами по `train` (`frequency encoding`), а вещественные столбцы приводятся к `float32` для экономии памяти[cite: 4, 7].

### 1.5. Артефакты и итоги модуля
По итогам предобработки сохраняются таблицы `X_train.parquet`, `X_test.parquet`, `y_train.parquet`, `y_test.parquet` и профиль признаков `feature_profile.csv`, после чего они упаковываются в архив `A_[N]_data.zip`[cite: 1, 2]. В результате получен очищенный и согласованный по размерностям набор данных без пропусков, готовый для обучения моделей в следующих модулях[cite: 1, 2].


# Сколько лишних дублей только по признакам X
dup_X = X.duplicated().sum()

# Соединяем X и y временно, чтобы проверить полные дубли вместе с ответом
X_y = X.copy()
X_y["y"] = y.values
dup_XY = X_y.duplicated().sum()

print("Дублей по признакам:", dup_X)
print("Дублей вместе с y:", dup_XY)

del X_y  # удаляем временную таблицу, чтобы не тратить память


### Микро-отчёт по описательной статистике

По выборке из **2 139 643** записей видны следующие ключевые особенности:

* **Числовые признаки и асимметрия**
  * Сильный правый перекос и экстремальные выбросы: например, `annual_income` (среднее `78 988`, медиана `65 300`, максимум `1.1e8`), `total_credit_revolving_bal` (среднее `16 654`, медиана `11 328`, максимум `2.9e6`), `monthly_payment` (максимум `1.7e3`).
  * Счётчики просрочек и запросов в основном нулевые (`25%` и `50%` равны `0` для `num_30+_delinq_in_2yrs`, `num_inq_in_6mths`, `num_derogatory_pub_rec`), но есть длинные хвосты до десятков.
  * Аномалия в `dept_paym_income_ratio`: минимум `-1.0` (отрицательное значение для отношения выплат к доходу требует проверки/очистки).
  * Временной охват: выдачи за `2007–2018` гг. (медиана `2016`), открытие первых линий с `1933` г. (медиана `2001`), сроки займов в основном `36` и `60` месяцев.
* **Пропуски в числовых полях**
  * Часть признаков заполнена не полностью: особенно заметно в `mths_since_recent_bankcard_delinq` (`496 141` непустых), `mths_since_recent_revol_delinq` (`705 752`), `mths_since_last_delinq` (`1 048 646`), а также в блоке новых счетов/активности (`~1.27–1.28 млн` записей).
* **Категориальные признаки**
  * Лидирующие моды: `grade` — `C1` (`137 970`), `home_ownership_status` — `MORTGAGE` (`1 031 398`), `loan_purpose` — `debt_consolidation` (`1 206 281`), `addr_state` — `CA` (`300 621`), `initial_list_status` — `W` (`1 432 446`), `disbursement_method` — `Cash` (`2 066 510`).
  * Высокая кардинальность у `emp_title` (`496 831` уникальных значений на выборке с пропусками; частый вариант — `Teacher`, `34 851`).
* **Утечка данных**
  * В таблице присутствует `paym_rec_for_tot_amt_fund` (фактические выплаты по займу), поэтому перед обучением скоринговой модели его нужно исключить[cite: 6, 9].

# =====================================================================
# Графики для 1.2: баланс классов, пропуски, топ-категории и аномалии
# =====================================================================
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# 1. Баланс целевого признака y
y_counts = y.value_counts().sort_index()
sns.barplot(x=y_counts.index.astype(str), y=y_counts.values, ax=axes[0, 0])
axes[0, 0].set_title("Баланс целевой переменной y")
axes[0, 0].set_xlabel("Класс")
axes[0, 0].set_ylabel("Число записей")
for i, v in enumerate(y_counts.values):
    axes[0, 0].text(i, v, f"{v:,} ({v/len(y)*100:.1f}%)", ha="center", va="bottom", fontsize=9)

# 2. Топ-15 признаков по доле пропусков
miss_top = (X.isna().mean() * 100).sort_values(ascending=False).head(15)
sns.barplot(x=miss_top.values, y=miss_top.index, ax=axes[0, 1])
axes[0, 1].set_title("Топ-15 признаков по доле пропусков (%)")
axes[0, 1].set_xlabel("Доля пропусков, %")

# 3. Распределение DTI (dept_paym_income_ratio) — видно аномалию < 0
if "dept_paym_income_ratio" in X.columns:
    sns.histplot(X["dept_paym_income_ratio"].dropna(), bins=60, ax=axes[1, 0])
    axes[1, 0].axvline(0, color="red", linestyle="--", linewidth=1.2, label="Граница 0")
    axes[1, 0].set_title("Распределение DTI до очистки (проверка < 0)")
    axes[1, 0].legend()

# 4. Топ-10 рейтингов grade
if "grade" in X.columns:
    grade_top = X["grade"].value_counts().head(10)
    sns.barplot(x=grade_top.index.astype(str), y=grade_top.values, ax=axes[1, 1])
    axes[1, 1].set_title("Топ-10 значений grade") 

    
    axes[1, 1].set_xlabel("grade")
    axes[1, 1].set_ylabel("Количество")

plt.tight_layout()
plt.show()

# =====================================================================
# Графики для 1.4: до и после очистки аномалий и выбросов (на сэмпле)
# =====================================================================
sample_n = min(100_000, len(X_train), len(X_train_proc))
tr_raw_s = X_train.sample(sample_n, random_state=RANDOM_STATE)
tr_proc_s = X_train_proc.sample(sample_n, random_state=RANDOM_STATE)

cols_to_compare = [c for c in ["dept_paym_income_ratio", "annual_income", "funded_amnt"] if c in tr_raw_s.columns and c in tr_proc_s.columns]
if cols_to_compare:
    fig, axes = plt.subplots(len(cols_to_compare), 2, figsize=(14, 4 * len(cols_to_compare)))
    if len(cols_to_compare) == 1:
        axes = np.array([axes])

    for row_idx, col in enumerate(cols_to_compare):
        sns.boxplot(x=tr_raw_s[col], ax=axes[row_idx, 0])
        axes[row_idx, 0].set_title(f"{col} — ДО обработки")

        sns.boxplot(x=tr_proc_s[col], ax=axes[row_idx, 1])
        axes[row_idx, 1].set_title(f"{col} — ПОСЛЕ обработки")

    plt.tight_layout()
    plt.show()


cols = ["funded_amnt", "interest_rate", "monthly_payment", "annual_income", "dept_paym_income_ratio"]
sample = X[cols].sample(min(100_000, len(X)), random_state=RANDOM_STATE)

fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 5))

for ax, col in zip(axes, cols):
    ax.boxplot(sample[col].dropna(), vert=True, showfliers=True)
    ax.set_title(col)

plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for ax, col in zip(axes, ["annual_income", "total_credit_revolving_bal"]):
    s = sample[col].dropna()
    s = s[s > 0]  # для log-шкалы нужны строго положительные значения
    ax.boxplot(np.log10(s), vert=True)
    ax.set_title(f"log10({col})")

plt.tight_layout()
plt.show()


from pathlib import Path
import zipfile

out_dir = Path("data_proc")
out_dir.mkdir(exist_ok=True)

# Сохраняем признаки и ответы
X_train_proc.to_csv(out_dir / "X_train.csv", index=False)
X_test_proc.to_csv(out_dir / "X_test.csv", index=False)
y_train_proc.to_csv(out_dir / "y_train.csv", index=False)
y_test.to_csv(out_dir / "y_test.csv", index=False)

# Если нужен архив для сдачи (например, A_N_data.zip)
with zipfile.ZipFile("A_N_data.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for f in out_dir.iterdir():
        zf.write(f, arcname=f.name)
