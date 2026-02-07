# Wine ML — классификация сортов вина

Небольшой проект: разведка данных (EDA) и классификация на датасете [Wine](https://scikit-learn.org/stable/datasets/toy_dataset.html#wine-dataset) из scikit-learn.  
Признаки вина (алкоголь, кислотность и др.) → предсказание одного из трёх классов.

## Что делает скрипт

- Загрузка датасета Wine (178 образцов, 13 признаков)
- EDA: статистики, пропуски, корреляции с целевой переменной
- Масштабирование (StandardScaler), разбиение на train/test
- Обучение Random Forest, вывод classification report и confusion matrix
- Cross-validation (5-fold), важность признаков
- Сохранение графиков в `ml_analysis_results.png` (confusion matrix + feature importance)

## Запуск

```bash
# Клонировать репозиторий (или перейти в папку проекта)
cd wine-ml-analysis

# Виртуальное окружение (рекомендуется)
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # macOS/Linux

# Зависимости
pip install -r requirements.txt

# Запуск
python ml_analysis.py
```

После запуска в консоли будет отчёт, в папке появится `ml_analysis_results.png`.

## Зависимости

- Python 3.8+
- pandas, scikit-learn, matplotlib, seaborn (см. `requirements.txt`)

## Лицензия

MIT
