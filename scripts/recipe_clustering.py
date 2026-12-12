# -*- coding: utf-8 -*-
"""Кластеризация рецептов по составу

Конвертировано из ноутбука «module 2/recipe clustering.ipynb».
Проект: «Курсовая», 7 семестр (СПбГЭУ) — система подбора рациона.

Модуль 2. Очистка списка ингредиентов, TF-IDF, KMeans (k=5) по составу, топ-слова кластеров.

Запуск:
    python "scripts/recipe_clustering.py"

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
from sklearn.cluster import KMeans
from collections import Counter


# 1. Загрузка данных
df = pd.read_csv("data/recipes_with_macros.csv")


def clean_ingredients(ingredients_str):
    """
    Очищает список ингредиентов от цифр, дробей, единиц измерения и мусорных слов.
    """
    try:
        ingredients_list = ast.literal_eval(ingredients_str)
        cleaned_text = []
        
        # Расширенный список мусора: единицы измерения, прилагательные и служебные слова
        stop_words = [
            "cup", "cups", "teaspoon", "teaspoons", "tablespoon", "tablespoons",
            "tbsp", "tsp", "ounce", "ounces", "oz", "pound", "pounds", "lb", "lbs",
            "gram", "grams", "g", "kg", "ml", "liter", "liters",
            "chopped", "fresh", "sliced", "large", "medium", "small", "diced", "minced",
            "to", "taste", "or", "and", "ground", "white", "shredded", "powder",
            "all-purpose", "plus", "more", "as", "needed", "optional", "divided",
            "into", "for", "frying", "cooking", "spray", "pieces", "inch", "thick",
            "salt", "pepper", "water" # соль, перец и вода есть почти везде, они не помогут кластеризации
        ]
        
        for ing in ingredients_list:
            ing = str(ing).lower()
            
            # Удаляем ВСЕ знаки препинания (скобки, запятые, точки)
            ing = re.sub(r'[^\w\s]', ' ', ing)
            
            # Удаляем все цифры и дроби
            ing = re.sub(r'[\d]+', ' ', ing)
            
            # Удаляем спецсимволы дробей (½, ¼, ¾)
            ing = re.sub(r'[½¼¾]', ' ', ing)
            
            # Удаляем стоп-слова
            for word in stop_words:
                ing = re.sub(r'\b' + word + r'\b', ' ', ing)
            
            cleaned_text.append(ing)
            
        return " ".join(cleaned_text)
    except:
        return ""


# Применяем очистку
df["clean_ingredients"] = df["ingredients"].apply(clean_ingredients)


# Векторизация (TF-IDF)
# Добавляем важные параметры для улучшения качества
tfidf = TfidfVectorizer(
    max_features=1000,       # Берем только 1000 самых важных слов
    stop_words="english",    # Убираем встроенные английские предлоги (the, a, in, etc)
    ngram_range=(1, 2),      # Ищем не только слова, но и словосочетания ("olive oil", "brown sugar")
    max_df=0.7,              # Игнорируем слова, которые встречаются в >70% рецептов (слишком частые)
    min_df=5                 # Игнорируем слова, которые встречаются менее 5 раз (слишком редкие)
)


X_text = tfidf.fit_transform(df["clean_ingredients"])


# Кластеризация (на 5 групп)
kmeans_text = KMeans(n_clusters=5, random_state=42, n_init=10)
df["cluster_by_composition"] = kmeans_text.fit_predict(X_text)


# Вывод результатов
for i in range(5):
    cluster_df = df[df["cluster_by_composition"] == i]
    if len(cluster_df) == 0: continue
    
    cluster_text = " ".join(cluster_df["clean_ingredients"]).split()
    top_words = [word for word, count in Counter(cluster_text).most_common(7) if word.strip()]
    
    print(f"\n--- Кластер {i} (Блюд: {len(cluster_df)}) ---")
    print(f"Главные ингредиенты: {', '.join(top_words)}")
    print(f"Примеры блюд: {', '.join(cluster_df['recipe_title'].head(3).tolist())}")
