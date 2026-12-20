from pathlib import Path
import pandas as pd

# 1. Ищем файлы в текущей папке (удобно, если не уверены, labels.csv или target.csv)
data_dir = Path(".")
target_file = "labels.csv" if (data_dir / "labels.csv").exists() else "target.csv"

# 2. Загружаем
X = pd.read_csv(data_dir / "dataset.csv")
y_df = pd.read_csv(data_dir / target_file)

# 3. Приводим таргет к 1D Series (если там 1 колонка — берём её, иначе 'target')
y = y_df["target"] if "target" in y_df.columns else y_df.iloc[:, 0]

print("X:", X.shape)
print("y:", y.shape)
X.head()
