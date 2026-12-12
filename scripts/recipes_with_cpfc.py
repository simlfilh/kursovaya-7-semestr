# -*- coding: utf-8 -*-
"""КБЖУ рецептов: расчёт из ингредиентов

Конвертировано из ноутбука «module 2/recipes with CPFC.ipynb».
Проект: «Курсовая», 7 семестр (СПбГЭУ) — система подбора рациона.

Модуль 2. Разбор ингредиентов (ast + regex + Fraction), нечёткий матчинг продуктов через rapidfuzz, пересчёт веса порций, расчёт total_kcal/БЖУ и БЖУ на 100 г. Сохраняет recipes_with_macros.csv.
Вход: data/recipe.csv (81 МБ, в поставку не входит — см. README).

Запуск:
    python "scripts/recipes_with_cpfc.py"

Скрипт читает данные из папки data в корне проекта.
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])


import pandas as pd
import numpy as np


# 1. Загрузка


df = pd.read_csv("data/recipe.csv")


print(df)


unique_categories = np.unique(df['category'], return_index=False, return_inverse=False, return_counts=True, axis=None, equal_nan=True, sorted=True)
count_dishes_in_unique_category = list(zip(unique_categories[0], unique_categories[1]))
count_dishes_in_unique_category


print(df['ingredients'][0])


# 2. Калькулятор БЖУ на основе food, portion, recipe


# %pip install rapidfuzz


import ast
import re
from fractions import Fraction
from rapidfuzz import process, fuzz


foods = pd.read_csv(Path("data/foods.csv"))
portions = pd.read_csv(Path("data/portions.csv"))
recipes = pd.read_csv("data/recipe.csv")


foods[["kcal", "protein", "fat", "carbs"]] = foods[["kcal", "protein", "fat", "carbs"]].fillna(0)


# Превращает '3/4' в 0.75, а '2' в 2.0


def parse_amount(amount_str):
    try:
        if '/' in amount_str:
            return float(Fraction(amount_str))
        return float(amount_str)
    except:
        return 1.0 # Если не смогли распознать (например, "по вкусу"), ставим 1


# Ищет вес ингредиента в граммах.
# Сначала ищет в portion.csv, если не находит — использует стандартные конвертации.


def extract_weight(ingredient_text, matched_fdc_id):
    # Популярные единицы измерения
    units_to_grams = {
        "cup": 240, "tablespoon": 15, "teaspoon": 5, 
        "oz": 28.35, "ounce": 28.35, "pound": 453.59, "lb": 453.59,
        "g": 1, "gram": 1, "ml": 1
    }
    
    # Ищем паттерн: [число] [единица измерения] [название продукта]
    # Пример: "3/4 cup ketchup" -> amount="3/4", unit="cup", name="ketchup"
    match = re.match(r'^([\d\./]+)\s+([a-zA-Z]+)\s+(.*)$', ingredient_text.lower())
    
    if match:
        amount_str, unit, food_name = match.groups()
        amount = parse_amount(amount_str)
        
        # 1. Ищем точный вес порции в portions.csv (например, для 1 cup ketchup)
        if unit in units_to_grams:
            # Ищем в порциях именно эту единицу для нашего продукта
            portion_match = portions[
                (portions['fdc_id'] == matched_fdc_id) & 
                (portions['portion'].str.lower().str.contains(unit, na=False))
            ]
            
            if not portion_match.empty:
                # Берем первый попавшийся вес (например, "1 cup" = 240г)
                unit_weight = portion_match.iloc[0]['gram_weight']
                return amount * unit_weight
            
            # Если в базе нет такой порции, берем стандартный вес (1 cup = 240г)
            return amount * units_to_grams[unit]
            
    # Если не нашли единицу (например, "2 baking potatoes"), пробуем найти штучную порцию
    portion_any = portions[portions['fdc_id'] == matched_fdc_id]
    if not portion_any.empty:
        # Берем средний вес штуки
        return 100.0 # Заглушка, если не смогли распознать
        
    return 100.0 # Если совсем ничего не поняли, считаем что это 100г


# Основная функция: берет список строк и считает общее БЖУ


def calculate_recipe_macros(recipe_ingredients_list):
    total_kcal, total_protein, total_fat, total_carbs = 0, 0, 0, 0
    
    # Список всех названий продуктов из foods.csv для нечеткого поиска
    food_names_list = foods['name'].tolist()
    
    for ingredient in recipe_ingredients_list:
        # Очищаем строку от лишних символов
        clean_ing = str(ingredient).strip()
        
        # 1. Пытаемся найти продукт в базе (Fuzzy Matching)
        # Мы ищем совпадение с порогом 60 (чтобы "ketchup" нашел "Ketchup, restaurant")
        match_result = process.extractOne(
            clean_ing, 
            food_names_list, 
            scorer=fuzz.partial_ratio # partial_ratio лучше находит "ketchup" в "3/4 cup ketchup"
        )
        
        if match_result:
            matched_name, score, idx = match_result
            
            # Если совпадение хорошее (больше 50%)
            if score > 50:
                food_row = foods.iloc[idx]
                fdc_id = food_row['fdc_id']
                
                # 2. Считаем вес ингредиента
                weight_grams = extract_weight(clean_ing, fdc_id)
                
                # 3. Считаем БЖУ (значения в базе на 100г)
                factor = weight_grams / 100.0
                total_kcal += food_row['kcal'] * factor
                total_protein += food_row['protein'] * factor
                total_fat += food_row['fat'] * factor
                total_carbs += food_row['carbs'] * factor
                
                print(f"  ✅ {clean_ing} -> {matched_name} ({weight_grams:.1f} г)")
            else:
                print(f"  ❌ Не найден продукт: {clean_ing}")
                
    return total_kcal, total_protein, total_fat, total_carbs


# Тестирование


# Берем первую строку из вашего recipe.csv
recipe_row = recipes.iloc[1] 
recipe_title = recipe_row['recipe_title']


# Безопасно превращаем строку с ингредиентами в список Python
ingredients_list = ast.literal_eval(recipe_row['ingredients'])


print(f"🍳 Рецепт: {recipe_title}\n")
print("Ингредиенты:")


# Считаем
kcal, protein, fat, carbs = calculate_recipe_macros(ingredients_list)


print("\n" + "="*30)
print(f"🔥 ИТОГО НА ВЕСЬ РЕЦЕПТ:")
print(f"Калории: {kcal:.1f} ккал")
print(f"Белки:   {protein:.1f} г")
print(f"Жиры:    {fat:.1f} г")
print(f"Углеводы:{carbs:.1f} г")
print("="*30)


# Счет КБЖУ для каждого блюда


import ast
import re
from fractions import Fraction
from rapidfuzz import process, fuzz
from tqdm import tqdm  # pip install tqdm (для полоски прогресса)


food_names_list = foods['name'].tolist() # Сохраняем список названий для быстрого поиска


def parse_amount(amount_str):
    try:
        if '/' in amount_str:
            return float(Fraction(amount_str))
        return float(amount_str)
    except:
        return 1.0


def extract_weight(ingredient_text, matched_fdc_id):
    units_to_grams = {
        "cup": 240, "tablespoon": 15, "teaspoon": 5, "tbsp": 15, "tsp": 5,
        "oz": 28.35, "ounce": 28.35, "pound": 453.59, "lb": 453.59,
        "g": 1, "gram": 1, "ml": 1, "clove": 3, "slice": 30
    }
    
    # Ищем паттерн: [число] [единица измерения] [название]
    match = re.match(r'^([\d\./]+)\s+([a-zA-Z]+)\s+(.*)$', ingredient_text.lower())
    
    if match:
        amount_str, unit, food_name = match.groups()
        amount = parse_amount(amount_str)
        
        # Проверяем в базе порций
        if unit in units_to_grams:
            portion_match = portions[
                (portions['fdc_id'] == matched_fdc_id) & 
                (portions['portion'].str.lower().str.contains(unit, na=False))
            ]
            if not portion_match.empty:
                return amount * portion_match.iloc[0]['gram_weight']
            return amount * units_to_grams[unit]
            
    # Если не смогли распознать (например, "2 potatoes"), ищем любую штучную порцию
    portion_any = portions[portions['fdc_id'] == matched_fdc_id]
    if not portion_any.empty:
        return 100.0 # Заглушка
        
    return 100.0 # По умолчанию считаем 100 грамм


def calculate_recipe_macros(ingredients_list):
    """Возвращает (ккал, белки, жиры, углеводы, общий_вес_в_граммах)"""
    total_kcal, total_protein, total_fat, total_carbs = 0.0, 0.0, 0.0, 0.0
    total_weight = 0.0
    
    if not isinstance(ingredients_list, list):
        return total_kcal, total_protein, total_fat, total_carbs, total_weight
    
    for ingredient in ingredients_list:
        clean_ing = str(ingredient).strip()
        
        # Ищем продукт в базе
        match_result = process.extractOne(
            clean_ing, food_names_list, scorer=fuzz.partial_ratio
        )
        
        if match_result:
            matched_name, score, idx = match_result
            if score > 50: # Порог схожести
                food_row = foods.iloc[idx]
                fdc_id = food_row['fdc_id']
                
                weight_grams = extract_weight(clean_ing, fdc_id)
                factor = weight_grams / 100.0
                
                total_kcal += food_row['kcal'] * factor
                total_protein += food_row['protein'] * factor
                total_fat += food_row['fat'] * factor
                total_carbs += food_row['carbs'] * factor
                total_weight += weight_grams
                
    return total_kcal, total_protein, total_fat, total_carbs, total_weight


# ОБРАБОТКА ВСЕГО ДАТАСЕТА


# Превращаем строки с ингредиентами в списки Python
recipes['ingredients_list'] = recipes['ingredients'].apply(
    lambda x: ast.literal_eval(x) if pd.notnull(x) else []
)


print("Считаем КБЖУ для всех рецептов. Пожалуйста, подождите...")
tqdm.pandas()


# Применяем функцию ко всем строкам
results = recipes['ingredients_list'].progress_apply(calculate_recipe_macros)


# Распаковываем результаты в новые колонки
recipes['total_kcal']    = [r[0] for r in results]
recipes['total_protein'] = [r[1] for r in results]
recipes['total_fat']     = [r[2] for r in results]
recipes['total_carbs']   = [r[3] for r in results]
recipes['total_weight']  = [r[4] for r in results]


# Считаем БЖУ на 100 грамм готового блюда (опционально, но очень полезно)
recipes['kcal_per_100g'] = (recipes['total_kcal'] / recipes['total_weight'] * 100).round(1)
recipes['protein_per_100g'] = (recipes['total_protein'] / recipes['total_weight'] * 100).round(1)
recipes['fat_per_100g'] = (recipes['total_fat'] / recipes['total_weight'] * 100).round(1)
recipes['carbs_per_100g'] = (recipes['total_carbs'] / recipes['total_weight'] * 100).round(1)


# СОХРАНЕНИЕ РЕЗУЛЬТАТА


# Удаляем колонку ingredients_list, она нам больше не нужна (чтобы не раздувать файл)
recipes = recipes.drop(columns=['ingredients_list'])


# Заменяем inf и NaN на 0 (если вес оказался 0)
recipes = recipes.replace([np.inf, -np.inf], 0).fillna(0)


# Сохраняем итоговый файл
output_filename = "data/recipes_with_macros.csv"
recipes.to_csv(output_filename, index=False)


print(f"\nГотово! Файл сохранен как: {output_filename}")
print(f"Обработано рецептов: {len(recipes)}")


df = pd.read_csv('data/recipes_with_macros.csv')
df
