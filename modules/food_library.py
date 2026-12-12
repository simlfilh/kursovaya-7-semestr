"""Food and recipe data used by the Streamlit pages."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parents[1] / "data"
NUTRIENTS = ["kcal", "protein", "fat", "carbs"]
RECIPE_NUTRIENTS = [name + "_per_100g" for name in NUTRIENTS]


@st.cache_data
def foods():
    return pd.read_csv(DATA / "foods_clustered_ABC.csv")


@st.cache_resource
def recipes():
    table = pd.read_csv(DATA / "recipes_with_macros.csv").dropna(subset=["recipe_title"])
    return table.drop_duplicates("recipe_title").reset_index(drop=True)


def list_items(value):
    if pd.isna(value):
        return []
    try:
        items = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return [str(value)]
    return items if isinstance(items, list) else [str(value)]


@st.cache_resource
def food_index():
    table = foods()
    shares = table[["protein_kcal_share", "fat_kcal_share", "carb_kcal_share"]]
    values = np.column_stack([np.log1p(table[NUTRIENTS]), shares])
    matrix = StandardScaler().fit_transform(np.nan_to_num(values))
    return matrix, NearestNeighbors(metric="euclidean").fit(matrix)


@st.cache_resource
def recipe_index(method):
    table = recipes()
    if method == "Ingredients":
        # Drop amounts and cooking terms before comparing the ingredient lists.
        units = r"\b(cups?|teaspoons?|tablespoons?|tsp|tbsp|ounces?|oz|pounds?|lbs?|grams?|kg|ml|chopped|sliced|large|small|medium|fresh|diced|minced|salt|pepper|water)\b"
        names = table["ingredients"].fillna("").str.lower().str.replace(units, " ", regex=True)
        names = names.str.replace(r"[\d_]+", " ", regex=True)
        vectorizer = TfidfVectorizer(max_features=1000, stop_words="english",
                                     ngram_range=(1, 2), max_df=0.7, min_df=5)
        matrix = vectorizer.fit_transform(names)
        metric = "cosine"
    else:
        matrix = StandardScaler().fit_transform(table[RECIPE_NUTRIENTS].fillna(0))
        metric = "euclidean"
    groups = KMeans(n_clusters=5, n_init=10, random_state=42).fit_predict(matrix)
    return matrix, groups, metric


def related_recipes(index, method):
    matrix, groups, metric = recipe_index(method)
    candidates = np.flatnonzero(groups == groups[index])
    candidates = candidates[candidates != index]
    if not len(candidates):
        return recipes().iloc[:0]
    neighbors = NearestNeighbors(metric=metric).fit(matrix[candidates])
    nearest = neighbors.kneighbors(matrix[index:index + 1], n_neighbors=min(3, len(candidates)),
                                    return_distance=False)[0]
    return recipes().iloc[candidates[nearest]]


@st.cache_data
def menu_pool(allergens=(), custom=()):
    from modules import menu

    return menu.build_pool(verbose=False, allergens=allergens, custom=custom)


@st.cache_data(show_spinner=False)
def daily_menu(kcal, protein, fat, carbs, *, allergens=(), custom=(),
               meal_shares=None, meal_tol=0.20):
    from modules import menu

    foods_pool, dishes = menu_pool(allergens, custom)
    if foods_pool.empty or dishes.empty:
        return pd.DataFrame(), None
    targets = dict(zip(NUTRIENTS, [kcal, protein, fat, carbs]))
    solver, _ = menu.get_solver()
    model, scale = menu.solve(foods_pool, dishes, solver, targets,
                              meal_shares=meal_shares, meal_tol=meal_tol)
    return menu_rows(foods_pool, dishes, model), scale


WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


@st.cache_data(show_spinner=False)
def weekly_menu(kcal, protein, fat, carbs, *, allergens=(), custom=(),
                meal_shares=None, meal_tol=0.20):
    from modules import menu

    foods_pool, dishes = menu_pool(allergens, custom)
    if foods_pool.empty or dishes.empty:
        return {}

    targets = dict(zip(NUTRIENTS, [kcal, protein, fat, carbs]))
    solver, _ = menu.get_solver()
    results, recipe_history, used = {}, [], set()
    for day in WEEKDAYS:
        recent = set().union(*recipe_history[-2:])
        for excluded in dict.fromkeys(map(frozenset, (used, recent, set()))):
            model, scale = menu.solve(
                foods_pool, dishes, solver, targets, meal_shares=meal_shares,
                meal_tol=meal_tol, excluded_recipes=sorted(excluded),
            )
            if model is not None:
                break
        if model is None:
            break

        selected = {
            recipe_id for recipe_id in model.RECIPES
            if any(model.w[recipe_id, meal].value > 0.5 for meal in model.MEALS)
        }
        results[day] = (menu_rows(foods_pool, dishes, model), scale, bool(used & selected))
        used.update(selected)
        recipe_history.append(selected)
    return results


def menu_rows(foods_pool, dishes, model):
    from modules import menu

    rows = []
    if model is not None:
        for meal in menu.MEALS:
            for table, amounts, unit in [(foods_pool, model.x, 1), (dishes, model.y, menu.PORTION_G)]:
                for i, item in table.iterrows():
                    grams = amounts[i, meal].value * unit
                    if grams > 0.5:
                        row = {"Meal": meal, "Item": item["name"], "Grams": grams}
                        for name in NUTRIENTS:
                            row[name] = grams * item[name] / 100
                        rows.append(row)
    return pd.DataFrame(rows)