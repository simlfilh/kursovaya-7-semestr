# -*- coding: utf-8 -*-
"""Похожие продукты по БЖУ (k-NN)

Конвертировано из ноутбука «module 1/food notes/1.ipynb».
Проект: «Курсовая», 7 семестр (СПбГЭУ) — система подбора рациона.

Модуль 1. Загрузка foods.csv, доли калорий из Б/Ж/У, log-признаки, StandardScaler + k-NN: поиск 5 продуктов, похожих по составу.
Именно эта логика (log1p + StandardScaler + NearestNeighbors) лежит в основе блока «Чем можно заменить?» в app.py.

Запуск:
    python "scripts/food_notes.py"

Скрипт читает данные из папки data в корне проекта.
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])


# Поиск похожих продуктов методом NearestNeighbours - алгоритмом k-ближайших соседей (kNN).


# Рекомендательная система
#
# Мы можем найти n продуктов, которые максимально похожи на выбранный нами продуктов Х.
#
# Это может пригодиться, например, для замены одного продукта другим (аллергия, диета, поиск более дешевого аналога) или для заполнения пропуска в данных.
#
# С помощью кластеризации (KMeans) мы посмотрели на все объекты (продукты) и разделили их на группы (кластеры).
#
# Методом ближайших соседей (kNN) мы возьмем один конкретный объект (продукт) и найдем, кто находится к нему ближе всего.


# Алгоритм kNN
#
# 1. Выбираем целевой продукт;
# 2. Алгоритм вычисляет расстояние от этого продукта до всех остальных продуктов в базе про признакам КБЖУ;
# 3. Сортируем расстояния от меньшего к большему;
# 4. Выбираем первые k продуктов - это и будут "ближайшие соседи".


import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors


# 1. Загрузка


df = pd.read_csv("data/foods.csv")


print(df)


num_cols = ["kcal", "protein", "fat", "carbs"]
df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")


print(df)


# Соль: пропуски в макронутриентах. Вариант — заполнить 0.


df[num_cols] = df[num_cols].fillna(0)


# 2. Признаки


kcal_safe = df["kcal"].replace(0, np.nan)


df["protein_kcal_share"] = (df["protein"] * 4 / kcal_safe).fillna(0.0).clip(0, 1)
df["fat_kcal_share"]     = (df["fat"] * 9 / kcal_safe).fillna(0.0).clip(0, 1)
df["carb_kcal_share"]    = (df["carbs"] * 4 / kcal_safe).fillna(0.0).clip(0, 1)


# Нормируем доли, чтобы сумма была 1


share_cols = ["protein_kcal_share", "fat_kcal_share", "carb_kcal_share"]
row_sum = df[share_cols].sum(axis=1).replace(0, np.nan)
df[share_cols] = df[share_cols].div(row_sum, axis=0).fillna(0.0)


# Логарифмируем абсолютные значения


df["log_kcal"]    = np.log1p(df["kcal"])
df["log_protein"] = np.log1p(df["protein"])
df["log_fat"]     = np.log1p(df["fat"])
df["log_carbs"]   = np.log1p(df["carbs"])


# Собираем все признаки вместе (4 логарифма + 3 доли)


feature_cols = ["log_kcal", "log_protein", "log_fat", "log_carbs"] + share_cols
X = df[feature_cols].values


# 3. Масштабирование


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# 4. Обучение модели k-NN
# n_neighbors=6, потому что первый сосед любого продукта — это он сам


knn = NearestNeighbors(n_neighbors=6, metric="euclidean")
knn.fit(X_scaled)


# 5. Функция поиска


def find_similar_products(product_name, n=5):
    # Находим индекс продукта в датафрейме
    try:
        idx = df[df["name"] == product_name].index[0]
    except IndexError:
        return f"Продукт '{product_name}' не найден!"
        
    # Берем вектор признаков этого продукта
    target_vector = X_scaled[idx].reshape(1, -1)
    
    # Ищем соседей (возвращает расстояния и индексы)
    distances, indices = knn.kneighbors(target_vector, n_neighbors=n+1)
    
    # Отбрасываем первый результат (это сам продукт)
    distances = distances[0][1:]
    indices = indices[0][1:]
    
    # Формируем красивую табличку для вывода (добавили БЖУ)
    result = pd.DataFrame({
        "Похожий продукт": df.iloc[indices]["name"].values,
        "Категория": df.iloc[indices]["category"].values,
        "Ккал": df.iloc[indices]["kcal"].values.round(1),
        "Белки": df.iloc[indices]["protein"].values.round(1),
        "Жиры": df.iloc[indices]["fat"].values.round(1),
        "Углеводы": df.iloc[indices]["carbs"].values.round(1),
        "Расстояние": distances.round(3)
    })
    
    print(f"\nИщем {n} похожих продуктов для: '{product_name}'\n")
    # print(result.to_string(index=False))
    
    return result


# 6. Проверяем на разных продуктах


print(find_similar_products("Alaska Pollock, raw", n=5))


print(find_similar_products("Almond milk, unsweetened, plain, refrigerated", n=5))


print(find_similar_products("Apples, fuji, with skin, raw", n=5))
