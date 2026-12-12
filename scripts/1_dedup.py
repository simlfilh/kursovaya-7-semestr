# -*- coding: utf-8 -*-
"""Очистка рецептов от дубликатов

Конвертировано из ноутбука «module 2/1.ipynb».
Проект: «Курсовая», 7 семестр (СПбГЭУ) — система подбора рациона.

Модуль 2. Удаление дубликатов по (recipe_title, ingredients), запись recipes_with_macros_clean.csv.

Запуск:
    python "scripts/1_dedup.py"

Скрипт читает данные из папки data в корне проекта.
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])


import pandas as pd

# 1. Загружаем наш "грязный" файл
df = pd.read_csv("data/recipes_with_macros.csv")
print(f"Строк до очистки: {len(df)}")

# 2. На всякий случай убираем лишние пробелы в названиях
# (иногда "Салат" и "Салат " считаются разными строками)
df["recipe_title"] = df["recipe_title"].str.strip()

# 3. Удаляем дубликаты
# Мы говорим pandas: "Считай строку дубликатом, если у нее совпадает Название и Ингредиенты"
df_clean = df.drop_duplicates(subset=["recipe_title", "ingredients"])

# Если вы хотите удалять дубликаты ТОЛЬКО по названию (даже если состав чуть отличается),
# замените строку выше на: df_clean = df.drop_duplicates(subset=["recipe_title"])

# 4. Сбрасываем индексы (чтобы нумерация строк шла 0, 1, 2...)
df_clean = df_clean.reset_index(drop=True)

print(f"Строк после очистки: {len(df_clean)}")
print(f"Удалено дубликатов: {len(df) - len(df_clean)}")

# 5. Сохраняем очищенный файл
df_clean.to_csv("data/recipes_with_macros_clean.csv", index=False)
print("✅ Файл успешно перезаписан!")
