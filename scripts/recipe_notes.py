# -*- coding: utf-8 -*-
"""Поиск похожих рецептов (состав / БЖУ)

Конвертировано из ноутбука «module 2/recipe notes.ipynb».
Проект: «Курсовая», 7 семестр (СПбГЭУ) — система подбора рациона.

Модуль 2. Две k-NN модели: TF-IDF по ингредиентам и StandardScaler по БЖУ, фильтр по кластеру, вывод 3 ближайших блюд.
Вход: data/recipes_clustered.csv (86 МБ, в поставку не входит — см. README).

Запуск:
    python "scripts/recipe_notes.py"

Скрипт читает данные из папки data в корне проекта.
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])


import pandas as pd
import numpy as np
import ast
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# 1. Загрузка данных
# ВАЖНО: Убедитесь, что вы сохранили датафрейм с кластерами!
# Если вы не сохраняли его, добавьте перед этим кодом:
# df.to_csv("data/recipes_clustered.csv", index=False)
if not Path("data/recipes_clustered.csv").exists():
    raise SystemExit(
        "Нет файла data/recipes_clustered.csv (86 МБ).\n"
        "Он не входит в поставку — см. README, раздел «Тяжёлые файлы»."
    )
df = pd.read_csv("data/recipes_clustered.csv")

# Если у вас в файле остались дубликаты, лучше их убрать
df = df.drop_duplicates(subset=["recipe_title"]).reset_index(drop=True)

# ====================================================
# ФУНКЦИЯ ОЧИСТКИ ИНГРЕДИЕНТОВ (из вашего ноутбука)
# ====================================================
def clean_ingredients(ingredients_str):
    try:
        ingredients_list = ast.literal_eval(ingredients_str)
        cleaned_text = []
        units_to_remove = [
            "cup", "cups", "teaspoon", "teaspoons", "tablespoon", "tablespoons",
            "tbsp", "tsp", "ounce", "ounces", "oz", "pound", "pounds", "lb", "lbs",
            "gram", "grams", "g", "kg", "ml", "liter", "liters",
            "chopped", "fresh", "sliced", "large", "medium", "small", "diced", "minced",
            "to", "taste", "or", "and", "ground", "white", "shredded", "powder",
            "all-purpose", "plus", "more", "as", "needed", "optional", "divided",
            "into", "for", "frying", "cooking", "spray", "pieces", "inch", "thick",
            "salt", "pepper", "water"
        ]
        for ing in ingredients_list:
            ing = str(ing).lower()
            ing = re.sub(r'[^\w\s]', ' ', ing)
            ing = re.sub(r'[\d]+', ' ', ing)
            ing = re.sub(r'[½¼¾]', ' ', ing)
            for word in units_to_remove:
                ing = re.sub(r'\b' + word + r'\b', ' ', ing)
            cleaned_text.append(ing)
        return " ".join(cleaned_text)
    except:
        return ""

df["clean_ingredients"] = df["ingredients"].apply(clean_ingredients)

# ----------------------------------------------------
# МОДЕЛЬ 1: ПОИСК ПО СОСТАВУ (ТЕКСТ) + ФИЛЬТР ПО КЛАСТЕРУ
# ----------------------------------------------------
tfidf = TfidfVectorizer(max_features=1000, stop_words="english", ngram_range=(1, 2), max_df=0.7, min_df=5)
X_text = tfidf.fit_transform(df["clean_ingredients"])

# Просим найти 20 соседей, чтобы потом было из чего выбрать
knn_text = NearestNeighbors(n_neighbors=20, metric="cosine") 
knn_text.fit(X_text)

def find_similar_by_composition(recipe_title):
    matches = df[df["recipe_title"].str.contains(recipe_title, case=False, na=False)]
    if matches.empty:
        return "Рецепт не найден."
    
    idx = matches.index[0]
    target_title = df.iloc[idx]['recipe_title']
    target_cluster = df.iloc[idx]['cluster_by_composition'] # Запоминаем кластер
    
    target_vector = X_text[idx]
    distances, indices = knn_text.kneighbors(target_vector)
    
    print(f"\n🍳 Похожие блюда по составу для: '{target_title}'")
    print(f"   [Кластер {target_cluster}]\n")
    
    count = 0
    for i in range(1, len(indices[0])):
        sim_idx = indices[0][i]
        sim_title = df.iloc[sim_idx]['recipe_title']
        sim_cluster = df.iloc[sim_idx]['cluster_by_composition']
        
        # ФИЛЬТР: Название не совпадает И кластер такой же
        if sim_title.lower() != target_title.lower() and sim_cluster == target_cluster:
            sim_score = 1 - distances[0][i]
            print(f"  {count+1}. {sim_title} (Схожесть: {sim_score:.2f})")
            count += 1
            if count == 3:
                break

# ----------------------------------------------------
# МОДЕЛЬ 2: ПОИСК ПО БЖУ (ЧИСЛА) + ФИЛЬТР ПО КЛАСТЕРУ
# ----------------------------------------------------
macro_features = ["kcal_per_100g", "protein_per_100g", "fat_per_100g", "carbs_per_100g"]
X_macros = df[macro_features].fillna(0)
scaler = StandardScaler()
X_macros_scaled = scaler.fit_transform(X_macros)

knn_macros = NearestNeighbors(n_neighbors=20, metric="euclidean")
knn_macros.fit(X_macros_scaled)

def find_similar_by_macros(recipe_title):
    matches = df[df["recipe_title"].str.contains(recipe_title, case=False, na=False)]
    if matches.empty:
        return "Рецепт не найден."
    
    idx = matches.index[0]
    target_title = df.iloc[idx]['recipe_title']
    target_cluster = df.iloc[idx]['cluster_by_macros'] # Запоминаем кластер по БЖУ
    
    target_vector = X_macros_scaled[idx].reshape(1, -1)
    distances, indices = knn_macros.kneighbors(target_vector)
    
    print(f"\n📊 Похожие блюда по БЖУ для: '{target_title}'")
    print(f"   КБЖУ: {df.iloc[idx]['kcal_per_100g']} ккал | Б: {df.iloc[idx]['protein_per_100g']} | Ж: {df.iloc[idx]['fat_per_100g']} | У: {df.iloc[idx]['carbs_per_100g']}")
    print(f"   [Кластер БЖУ: {target_cluster}]\n")
    
    count = 0
    for i in range(1, len(indices[0])):
        sim_idx = indices[0][i]
        sim_title = df.iloc[sim_idx]['recipe_title']
        sim_cluster = df.iloc[sim_idx]['cluster_by_macros']
        
        # ФИЛЬТР: Название не совпадает И кластер по БЖУ такой же
        if sim_title.lower() != target_title.lower() and sim_cluster == target_cluster:
            print(f"  {count+1}. {sim_title}")
            print(f"     КБЖУ: {df.iloc[sim_idx]['kcal_per_100g']} ккал | Б: {df.iloc[sim_idx]['protein_per_100g']} | Ж: {df.iloc[sim_idx]['fat_per_100g']} | У: {df.iloc[sim_idx]['carbs_per_100g']}")
            count += 1
            if count == 3:
                break

# ==========================================
# ТЕСТИРУЕМ
# ==========================================
test_recipe = "Air Fryer Mini Dark Chocolate Cake"

find_similar_by_composition(test_recipe)
find_similar_by_macros(test_recipe)
