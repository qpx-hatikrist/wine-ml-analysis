"""
Анализ данных и простая ML-модель (классификация).
Датасет Wine из sklearn: признаки вина → сорт (3 класса).
Запуск: python ml_analysis.py
"""

import pandas as pd
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. Загрузка данных ---
wine = load_wine()
X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = pd.Series(wine.target, name="class")
target_names = wine.target_names

df = X.copy()
df["target"] = y

print("=" * 60)
print("1. ОБЗОР ДАННЫХ")
print("=" * 60)
print(f"Размер: {df.shape[0]} строк, {df.shape[1]} столбцов")
print(f"\nЦелевой признак (сорт вина): {list(target_names)}")
print("\nПервые строки:")
print(df.head())

# --- 2. Разведка (EDA) ---
print("\n" + "=" * 60)
print("2. СТАТИСТИКИ И ПРОПУСКИ")
print("=" * 60)
print(df.describe())
print(f"\nПропуски:\n{df.isna().sum()}")

corr_with_target = df.corr()["target"].drop("target").sort_values(key=abs, ascending=False)
print("\nКорреляция признаков с целевой переменной:")
print(corr_with_target)

# --- 3. Подготовка к обучению ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 4. Обучение модели ---
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

# --- 5. Оценка ---
print("\n" + "=" * 60)
print("3. РЕЗУЛЬТАТЫ МОДЕЛИ (Random Forest)")
print("=" * 60)
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=[str(t) for t in target_names]))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

cv_scores = cross_val_score(model, scaler.fit_transform(X), y, cv=5)
print(f"\nCross-validation (5-fold) accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")

importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nВажность признаков (топ-5):")
print(importance.head())

# --- 6. Визуализации ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.heatmap(
    confusion_matrix(y_test, y_pred),
    xticklabels=target_names,
    yticklabels=target_names,
    annot=True,
    fmt="d",
    cmap="Blues",
    ax=axes[0],
)
axes[0].set_title("Confusion Matrix")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("True")

importance.head(10).plot(kind="barh", ax=axes[1], color="steelblue")
axes[1].set_title("Feature importance (top 10)")
axes[1].set_xlabel("Importance")
plt.tight_layout()
plt.savefig("ml_analysis_results.png", dpi=120, bbox_inches="tight")
print("\nГрафики сохранены в ml_analysis_results.png")
plt.close()

print("\nГотово.")
