# -*- coding: utf-8 -*-
"""Меню на день: MILP-оптимизация (Pyomo)

Конвертировано из ноутбука «module 3/1.ipynb».
Проект: «Курсовая», 7 семестр (СПбГЭУ) — система подбора рациона.

Модуль 3. Сборка пула продуктов (по кластерам из module 1) и блюд (recipes_with_macros.csv), MILP: коридоры по КБЖУ, распределение калорий по приёмам, структура тарелки, разнообразие по кластерам, штраф за лишние позиции.

Запуск:
    python -m modules.menu

Скрипт читает исходные таблицы из папки data в корне проекта.
"""
from pathlib import Path
import re

DATA = Path(__file__).resolve().parents[1] / "data"


# %pip install pyomo


import numpy as np
import pandas as pd
import pyomo.environ as pyo

# ============================================================
# 0. ПУТИ
# ============================================================
FOODS_CSV = DATA / "foods.csv"
CLUSTER_CSV = DATA / "foods_clustered_ABC.csv"
RECIPE_CSV = DATA / "recipes_with_macros.csv"

# ============================================================
# 1. ПАРАМЕТРЫ ЗАДАЧИ
# ============================================================
NUT = ["kcal", "protein", "fat", "carbs"]
CLUSTER_COL = "cluster_A"
CLUSTER_NAMES = {0: "белковые", 1: "овощи/фрукты", 2: "крупы/хлеб",
                 3: "жировые", 4: "смешанные/фастфуд"}

TARGETS = {"kcal": 2000.0, "protein": 120.0, "fat": 70.0, "carbs": 250.0}
# жёсткие коридоры (в исходнике были +-10/5/15 — при таком пуле они невыполнимы)
TOLERANCES = {"kcal": 120.0, "protein": 25.0, "fat": 18.0, "carbs": 45.0}
WEIGHTS = {"kcal": 1.0, "protein": 5.0, "fat": 3.0, "carbs": 2.0}
LAMBDA_ITEM = 0.01          # штраф за лишнюю позицию в меню

MEALS = ["Breakfast", "Lunch", "Dinner"]
MEAL_SHARES = {"Breakfast": 0.25, "Lunch": 0.45, "Dinner": 0.30}
MEAL_TOL = 0.20             # +-20 % ккал приёма, как в исходнике

N_FOOD_PER_CLUSTER, N_DISH_PER_CLUSTER = 14, 10
MIN_PER_CLUSTER, MAX_PER_CLUSTER = 1, 5
JUNK_CLUSTER, JUNK_SHARE = 4, 0.15

PORTION_G = 300             # 1 порция готового блюда = 300 г
Y_MIN, Y_MAX = 0.5, 1.0     # от половины до одной порции на приём

MEAL_OK = {
    "Breakfast Cereals": {"Breakfast"},
    "Baked Products": {"Breakfast"},
    "Soups, Sauces, and Gravies": {"Lunch", "Dinner"},
    "Cereal Grains and Pasta": {"Lunch", "Dinner"},
}

SKIP_CAT = {"Restaurant Foods", "Fast Foods", "Sweets", "Snacks", "Baby Foods",
            "American Indian/Alaska Native Foods", "Spices and Herbs", "Beverages"}
DESSERT = r"cake|pie|cookie|doughnut|sundae|ice cream|candy"
ALCO = (r"cocktail|beer|wine|vodka|rum|whiskey|whisky|margarita|martini|sangria|"
        r"liqueur|champagne|mojito|bourbon|tequila|brandy|schnapps|punch")
BAD_WORDS = (r"dried|dehydrated|\bdry\b|powder|concentrate|\bmix\b|unprepared|"
             r"extract|syrup|sauce|dressing|gravy|jam|preserve|seasoning|"
             r"infant formula|babyfood|flour|paste|fluid|whey|carob|topping|"
             r"granita|sherbet|pudding|frosting|glaze|nectar")

MIN_ITEMS_MEAL, MIN_ITEMS_DAY = 2, 8    # минимум позиций в приёме / за день
ITEM_SHARE = 0.60                        # доля калорий приёма, которую может занять одна позиция
GOOD_DISH = (r"beef|chicken|pork|lamb|turkey|fish|seafood|shrimp|main dish|dinner|lunch|"
             r"breakfast|brunch|pancake|salad|slaw|soup|stew|chili|pasta|rice|bean|"
             r"vegetable|vegetarian|pizza|burrito|taco|sandwich|burger|casserole|"
             r"omelet|frittata|egg|potato|fries|mushroom|granola|oatmeal|grits|polenta|"
             r"hummus|falafel|gyros|curry|stir|roast|corned|meatball|meatloaf|empanada|"
             r"dumpling|lasagna|quinoa|appetizer|snack")

CLUSTERS_REQUIRED = [0, 1, 2, 3]         # кластер 4 ("ограничить") не обязателен
PLANT_CLUSTERS = (1, 2)                  # овощи/фрукты и крупы — в каждом приёме
PLANT_MIN_SHARE, PROTEIN_MIN_SHARE = 0.15, 0.25
PROTEIN_CLUSTERS = (0, 3)                # белок и жиры — в каждом приёме
CAPS = {"Fats and Oils": (5, 30), "Vegetables and Vegetable Products": (50, 400),
        "Fruits and Fruit Juices": (50, 400), "Beverages": (100, 400),
        "Cereal Grains and Pasta": (30, 200), "Baked Products": (30, 200),
        "Breakfast Cereals": (30, 150), "Nut and Seed Products": (10, 60),
        "Legumes and Legume Products": (30, 250), "Dairy and Egg Products": (30, 300),
        "Finfish and Shellfish Products": (40, 250), "Poultry Products": (40, 250),
        "Beef Products": (40, 250), "Pork Products": (40, 250),
        "Lamb, Veal, and Game Products": (40, 250),
        "Sausages and Luncheon Meats": (20, 120),
        "Soups, Sauces, and Gravies": (50, 300),
        "Meals, Entrees, and Side Dishes": (80, 400)}
DEFAULT_CAP = (30, 300)


# ============================================================
# 2. ПОДГОТОВКА ДАННЫХ
# ============================================================
def _feat7(g, params=None):
    """7 признаков варианта A: log(граммы) + доли калорий из БЖУ."""
    logs = np.log1p(g[NUT].clip(lower=0).values)
    sh = g[["protein", "fat", "carbs"]].clip(lower=0).values * np.array([4.0, 9.0, 4.0])
    s = sh.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    sh = sh / s
    if params is None:
        med = np.median(logs, axis=0)
        iqr = np.percentile(logs, 75, axis=0) - np.percentile(logs, 25, axis=0)
        iqr[iqr == 0] = 1.0
        mu, sd = sh.mean(axis=0), sh.std(axis=0)
        sd[sd == 0] = 1.0
        params = (med, iqr, mu, sd)
    med, iqr, mu, sd = params
    return np.hstack([(logs - med) / iqr, (sh - mu) / sd]), params


def _pick(sub, Z, n, per_cat=3):
    """n самых типичных позиций кластера, по возможности из разных категорий."""
    d = np.linalg.norm(Z - Z.mean(axis=0), axis=1)
    out = []
    for cat in sub["category"].value_counts().index:
        idx = np.where(sub["category"].values == cat)[0]
        for j in idx[np.argsort(d[idx])][:per_cat]:
            if len(out) < n:
                out.append(j)
    for j in np.argsort(d):
        if len(out) >= n:
            break
        if j not in out:
            out.append(j)
    return sub.iloc[out]


ALLERGENS = {
    "Milk": r"milk|cheese|butter|buttermilk|cream|yogurt|yoghurt|dairy|"
                        r"whey|curd|kefir|ghee|casein|lactose|mozzarella|parmesan|cheddar",
    "Wheat and gluten": r"wheat|flour|bread|pasta|noodle|barley|rye|couscous|semolina|"
                        r"bulgur|cracker|biscuit|pretzel|bagel|bun|cake|pancake|waffle|"
                        r"dough|tortilla|stuffing|breadcrumb",
    "Eggs": r"\begg\b|eggs|mayonnaise|omelet|omelette|meringue|frittata|quiche",
    "Peanuts and tree nuts": r"\bnut\b|nuts|almond|cashew|walnut|pecan|pistachio|hazelnut|peanut|"
             r"macadamia|praline|marzipan",
    "Fish": r"fish|salmon|tuna|cod|trout|tilapia|halibut|sardine|anchov|mackerel|"
            r"pollock|herring|\bbass\b|catfish|haddock",
    "Shellfish": r"shrimp|prawn|crab|lobster|shellfish|scallop|mussel|clam|oyster|"
                    r"squid|octopus|crawfish",
    "Soy": r"soy|soya|tofu|edamame|tempeh|miso|soybean",
    "Sesame": r"sesame|tahini",
    "Mustard": r"mustard",
    "Celery": r"celery",
}

def allergen_pattern(allergens, custom):
    patterns = [ALLERGENS[name] for name in allergens]
    patterns.extend(r"(?<!\w)" + re.escape(term) + r"(?!\w)" for term in custom if term)
    return re.compile("|".join(patterns), re.IGNORECASE) if patterns else None


def build_pool(verbose=True, allergens=(), custom=()):
    pattern = allergen_pattern(allergens, custom)
    # ---------- продукты + кластеры из module 1 ----------
    fo = pd.read_csv(FOODS_CSV)
    cl = pd.read_csv(CLUSTER_CSV, usecols=["fdc_id", CLUSTER_COL])
    fo = fo.merge(cl, on="fdc_id", how="inner")
    fo[CLUSTER_COL] = fo[CLUSTER_COL].astype(int)

    bad = (fo["name"].str.contains("Alcoholic|" + DESSERT + "|" + BAD_WORDS, case=False, na=False)
           | (fo["kcal"] <= 0) | fo["category"].isin(SKIP_CAT)
           | (fo[NUT[1:]].sum(axis=1) <= 0))
    if pattern:
        bad |= fo['name'].str.contains(pattern, na=False) | fo['category'].str.contains(pattern, na=False)
    fo = fo[~bad].copy()
    if fo.empty:
        return pd.DataFrame(), pd.DataFrame()
    # одинаковый состав — оставляем самую короткую запись
    _key = (fo["kcal"].fillna(0).map("{:.1f}".format) + "|"
            + fo["protein"].fillna(0).map("{:.1f}".format) + "|"
            + fo["fat"].fillna(0).map("{:.1f}".format) + "|"
            + fo["carbs"].fillna(0).map("{:.1f}".format))
    fo = (fo.assign(_l=fo["name"].str.len(), _k=_key)
            .sort_values("_l").drop_duplicates("_k").drop(columns=["_l", "_k"])
            .reset_index(drop=True))

    Zf, params = _feat7(fo)
    parts = []
    for c in sorted(fo[CLUSTER_COL].unique()):
        m = (fo[CLUSTER_COL] == c).values
        parts.append(_pick(fo[m].reset_index(drop=True), Zf[m], N_FOOD_PER_CLUSTER))
    fo_sel = pd.concat(parts, ignore_index=True)

    # центроиды кластеров в том же 7-мерном пространстве
    cent = np.array([Zf[(fo[CLUSTER_COL] == c).values].mean(axis=0)
                     for c in sorted(fo[CLUSTER_COL].unique())])

    # ---------- готовые блюда ----------
    use = ["recipe_title", "category", "total_weight", "kcal_per_100g",
           "protein_per_100g", "fat_per_100g", "carbs_per_100g"]
    if pattern:
        use.append("ingredients")
    rc = pd.read_csv(RECIPE_CSV, usecols=use).dropna()
    if pattern:
        ingredients = rc["ingredients"].str.strip()
        has_ingredients = ~ingredients.str.lower().isin(["", "[]", "none", "null", "unknown"])
        matches = (
            ingredients.str.contains(pattern, na=False)
            | rc["recipe_title"].str.contains(pattern, na=False)
            | rc["category"].str.contains(pattern, na=False)
        )
        rc = rc[has_ingredients & ~matches]
    rc = rc.drop_duplicates("recipe_title")
    rc = rc[rc["kcal_per_100g"].between(90, 380)
            & rc["total_weight"].between(120, 700)
            & rc["category"].str.contains(GOOD_DISH, case=False, na=False)
            & ~rc["recipe_title"].str.contains(ALCO + "|" + BAD_WORDS + "|" + DESSERT,
                                               case=False, na=False)]
    rc = (rc.assign(_l=rc["recipe_title"].str.len())
            .sort_values("_l")
            .drop_duplicates(subset=["protein_per_100g", "fat_per_100g", "carbs_per_100g"])
            .drop(columns="_l").reset_index(drop=True))
    rc = rc.rename(columns={"protein_per_100g": "protein", "fat_per_100g": "fat",
                            "carbs_per_100g": "carbs", "kcal_per_100g": "kcal"})
    if rc.empty:
        return pd.DataFrame(), pd.DataFrame()
    Zr, _ = _feat7(rc, params)
    rc["cluster"] = np.argmin(((Zr[:, None, :] - cent[None]) ** 2).sum(2), axis=1)
    rc_sel = pd.concat([_pick(rc[(rc["cluster"] == c).values].reset_index(drop=True),
                              Zr[(rc["cluster"] == c).values], N_DISH_PER_CLUSTER)
                        for c in sorted(rc["cluster"].unique())], ignore_index=True)

    # ---------- единая таблица ----------
    cap = fo_sel["category"].map(CAPS)
    foods = pd.DataFrame({
        "name": fo_sel["name"].values,
        "category": fo_sel["category"].values,
        "cluster": fo_sel[CLUSTER_COL].values,
        "kcal": fo_sel["kcal"].values, "protein": fo_sel["protein"].values,
        "fat": fo_sel["fat"].values, "carbs": fo_sel["carbs"].values,
        "min_g": [c[0] if isinstance(c, tuple) else DEFAULT_CAP[0] for c in cap],
        "max_g": [c[1] if isinstance(c, tuple) else DEFAULT_CAP[1] for c in cap],
    }).reset_index(drop=True)

    recipes = pd.DataFrame({
        "name": rc_sel["recipe_title"].values,
        "category": rc_sel["category"].values,
        "cluster": rc_sel["cluster"].values,
        "kcal": rc_sel["kcal"].values, "protein": rc_sel["protein"].values,
        "fat": rc_sel["fat"].values, "carbs": rc_sel["carbs"].values,
    }).reset_index(drop=True)
    recipes["is_breakfast"] = recipes["name"].str.contains(
        "breakfast|pancake|waffle|egg|smoothie|oat|toast|muffin|porridge|cereal",
        case=False, na=False) | recipes["category"].str.contains(
        "breakfast|brunch", case=False, na=False)

    if verbose:
        print(f"пул: {len(foods)} продуктов + {len(recipes)} блюд")
        print("кластеры:", pd.concat([foods["cluster"], recipes["cluster"]
                                     ]).value_counts().sort_index().to_dict())
    return foods, recipes


# ============================================================
# 3. МОДЕЛЬ
# ============================================================
def build_model(foods, recipes, tol_scale=1.0, targets=None, *,
                meal_shares=None, meal_tol=MEAL_TOL):
    if targets is None:
        targets = TARGETS
    if meal_shares is None:
        meal_shares = MEAL_SHARES
    m = pyo.ConcreteModel()

    m.FOODS = pyo.Set(initialize=foods.index.tolist())
    m.RECIPES = pyo.Set(initialize=recipes.index.tolist())
    m.MEALS = pyo.Set(initialize=MEALS)
    m.CLUSTERS = pyo.Set(initialize=sorted({int(x) for x in
                                            list(foods["cluster"]) + list(recipes["cluster"])}))
    m.NUTRIENTS = pyo.Set(initialize=NUT)

    # --- параметры ---
    m.food_nutr = pyo.Param(m.FOODS, m.NUTRIENTS, initialize={
        (i, n): float(foods.at[i, n]) for i in m.FOODS for n in m.NUTRIENTS})
    m.food_min = pyo.Param(m.FOODS, initialize={i: float(foods.at[i, "min_g"]) for i in m.FOODS})
    m.food_max = pyo.Param(m.FOODS, initialize={i: float(foods.at[i, "max_g"]) for i in m.FOODS})
    # КБЖУ на одну порцию блюда (300 г)
    m.recipe_nutr = pyo.Param(m.RECIPES, m.NUTRIENTS, initialize={
        (j, n): float(recipes.at[j, n]) * PORTION_G / 100.0
        for j in m.RECIPES for n in m.NUTRIENTS})
    m.recipe_compat = pyo.Param(m.RECIPES, m.MEALS, initialize={
        (j, k): int(recipes.at[j, "is_breakfast"] if k == "Breakfast" else not recipes.at[j, "is_breakfast"])
        for j in m.RECIPES for k in m.MEALS})

    # --- переменные ---
    m.x = pyo.Var(m.FOODS, m.MEALS, domain=pyo.NonNegativeReals)     # граммы
    m.y = pyo.Var(m.RECIPES, m.MEALS, domain=pyo.NonNegativeReals)   # порции по 300 г
    m.z = pyo.Var(m.FOODS, m.MEALS, domain=pyo.Binary)               # продукт выбран
    m.w = pyo.Var(m.RECIPES, m.MEALS, domain=pyo.Binary)             # блюдо выбрано
    for i in m.FOODS:
        ok = MEAL_OK.get(foods.at[i, "category"])
        if ok:
            for k in m.MEALS:
                if k not in ok:
                    m.x[i, k].setub(0)
    m.one_fat_per_meal = pyo.Constraint(
        m.MEALS, rule=lambda m, k: sum(m.z[i, k] for i in m.FOODS
                                       if int(foods.at[i, "cluster"]) == 3) <= 1)
    m.dev = pyo.Var(m.NUTRIENTS, domain=pyo.NonNegativeReals)        # |отклонение|

    # --- нормы порций ---
    m.food_ub = pyo.Constraint(
        m.FOODS, m.MEALS, rule=lambda m, i, k: m.x[i, k] <= m.food_max[i] * m.z[i, k])
    m.food_lb = pyo.Constraint(
        m.FOODS, m.MEALS, rule=lambda m, i, k: m.x[i, k] >= m.food_min[i] * m.z[i, k])

    m.dish_ub = pyo.Constraint(
        m.RECIPES, m.MEALS, rule=lambda m, j, k: m.y[j, k] <= Y_MAX * m.w[j, k])
    m.dish_lb = pyo.Constraint(
        m.RECIPES, m.MEALS, rule=lambda m, j, k: m.y[j, k] >= Y_MIN * m.w[j, k])

        # --- не больше одной максимальной порции за день ---
    m.food_day = pyo.Constraint(
        m.FOODS, rule=lambda m, i: sum(m.x[i, k] for k in m.MEALS) <= m.food_max[i])
    m.dish_day = pyo.Constraint(
        m.RECIPES, rule=lambda m, j: sum(m.y[j, k] for k in m.MEALS) <= Y_MAX)

    # --- совместимость блюд и приёмов пищи ---
    m.dish_compat = pyo.Constraint(
        m.RECIPES, m.MEALS, rule=lambda m, j, k: m.y[j, k] <= Y_MAX * m.recipe_compat[j, k])

    # --- суммарное КБЖУ за день ---
    def total(m, n):
        return sum(m.food_nutr[i, n] * m.x[i, k] / 100.0 for i in m.FOODS for k in m.MEALS) + \
               sum(m.recipe_nutr[j, n] * m.y[j, k] for j in m.RECIPES for k in m.MEALS)

    # --- жёсткие коридоры (по каждому нутриенту отдельно!) ---
    if tol_scale is not None:
        m.nutr_lo = pyo.Constraint(
            m.NUTRIENTS, rule=lambda m, n: total(m, n) >= targets[n] - TOLERANCES[n] * tol_scale)
        m.nutr_hi = pyo.Constraint(
            m.NUTRIENTS, rule=lambda m, n: total(m, n) <= targets[n] + TOLERANCES[n] * tol_scale)

    # --- модуль отклонения для целевой функции ---
    m.dev_pos = pyo.Constraint(
        m.NUTRIENTS, rule=lambda m, n: total(m, n) - targets[n] <= m.dev[n])
    m.dev_neg = pyo.Constraint(
        m.NUTRIENTS, rule=lambda m, n: targets[n] - total(m, n) <= m.dev[n])

    # --- калории по приёмам пищи ---
    def meal_kcal(m, k):
        return sum(m.food_nutr[i, "kcal"] * m.x[i, k] / 100.0 for i in m.FOODS) + \
               sum(m.recipe_nutr[j, "kcal"] * m.y[j, k] for j in m.RECIPES)

    m.meal_lo = pyo.Constraint(
        m.MEALS, rule=lambda m, k: meal_kcal(m, k)
        >= targets["kcal"] * meal_shares[k] * (1 - meal_tol))
    m.meal_hi = pyo.Constraint(
        m.MEALS, rule=lambda m, k: meal_kcal(m, k)
        <= targets["kcal"] * meal_shares[k] * (1 + meal_tol))

        # --- одна позиция не занимает больше ITEM_SHARE калорий приёма ---
    m.item_cap_food = pyo.Constraint(
        m.FOODS, m.MEALS, rule=lambda m, i, k: m.food_nutr[i, "kcal"] * m.x[i, k] / 100.0
        <= ITEM_SHARE * targets["kcal"] * meal_shares[k])
    m.item_cap_dish = pyo.Constraint(
        m.RECIPES, m.MEALS, rule=lambda m, j, k: m.recipe_nutr[j, "kcal"] * m.y[j, k]
        <= ITEM_SHARE * targets["kcal"] * meal_shares[k])

    # --- минимум позиций в приёме и за день ---
    m.min_per_meal = pyo.Constraint(
        m.MEALS, rule=lambda m, k: sum(m.z[i, k] for i in m.FOODS)
        + sum(m.w[j, k] for j in m.RECIPES) >= MIN_ITEMS_MEAL)
    m.min_per_day = pyo.Constraint(
        rule=lambda m: sum(m.z[i, k] for i in m.FOODS for k in m.MEALS)
        + sum(m.w[j, k] for j in m.RECIPES for k in m.MEALS) >= MIN_ITEMS_DAY)

        # --- структура тарелки: в каждом приёме есть овощи/крупы и белок/жиры ---
        # --- структура тарелки: доля калорий приёма из овощей/круп и из белка ---
    def cluster_kcal(m, k, clusters):
        return (sum(m.food_nutr[i, "kcal"] * m.x[i, k] / 100.0
                    for i in m.FOODS if int(foods.at[i, "cluster"]) in clusters)
                + sum(m.recipe_nutr[j, "kcal"] * m.y[j, k]
                      for j in m.RECIPES if int(recipes.at[j, "cluster"]) in clusters))

    m.plate_plant = pyo.Constraint(
        m.MEALS, rule=lambda m, k: cluster_kcal(m, k, PLANT_CLUSTERS)
        >= PLANT_MIN_SHARE * targets["kcal"] * meal_shares[k])
    m.plate_prot = pyo.Constraint(
        m.MEALS, rule=lambda m, k: cluster_kcal(m, k, PROTEIN_CLUSTERS)
        >= PROTEIN_MIN_SHARE * targets["kcal"] * meal_shares[k])

    # --- разнообразие по кластерам ---
    def in_cluster(m, c):
        fi = [i for i in m.FOODS if int(foods.at[i, "cluster"]) == c]
        rj = [j for j in m.RECIPES if int(recipes.at[j, "cluster"]) == c]
        return fi, rj

    def div_lo(m, c):
        if c not in CLUSTERS_REQUIRED:
            return pyo.Constraint.Skip
        fi, rj = in_cluster(m, c)
        return sum(m.z[i, k] for i in fi for k in m.MEALS) + \
               sum(m.w[j, k] for j in rj for k in m.MEALS) >= MIN_PER_CLUSTER

    def div_hi(m, c):
        fi, rj = in_cluster(m, c)
        return sum(m.z[i, k] for i in fi for k in m.MEALS) + \
               sum(m.w[j, k] for j in rj for k in m.MEALS) <= MAX_PER_CLUSTER

    m.div_lo = pyo.Constraint(m.CLUSTERS, rule=div_lo)
    m.div_hi = pyo.Constraint(m.CLUSTERS, rule=div_hi)

    # --- лимит на "смешанные/фастфуд" ---
    junk_f = [i for i in m.FOODS if int(foods.at[i, "cluster"]) == JUNK_CLUSTER]
    junk_r = [j for j in m.RECIPES if int(recipes.at[j, "cluster"]) == JUNK_CLUSTER]

    def junk_rule(m):
        return (sum(m.food_nutr[i, "kcal"] * m.x[i, k] / 100.0 for i in junk_f for k in m.MEALS)
                + sum(m.recipe_nutr[j, "kcal"] * m.y[j, k] for j in junk_r for k in m.MEALS)
                <= JUNK_SHARE * targets["kcal"])

    m.junk = pyo.Constraint(rule=junk_rule)

    # --- цель ---
    m.obj = pyo.Objective(
        expr=sum(WEIGHTS[n] * m.dev[n] / targets[n] for n in m.NUTRIENTS)
             + LAMBDA_ITEM * (sum(m.z[i, k] for i in m.FOODS for k in m.MEALS)
                              + sum(m.w[j, k] for j in m.RECIPES for k in m.MEALS)),
        sense=pyo.minimize)
    return m


def get_solver():
    for name in ["appsi_highs", "cbc", "glpk", "highs"]:
        try:
            s = pyo.SolverFactory(name)
            if s.available(exception_flag=False):
                return s, name
        except Exception:
            pass
    raise RuntimeError("Нет MILP-решателя. Поставь: %pip install highspy")


# ============================================================
# 4. РЕШЕНИЕ И ОТЧЁТ
# ============================================================
def solve(foods, recipes, solver, targets=None, *, meal_shares=None, meal_tol=MEAL_TOL,
          excluded_recipes=()):
    for scale in (1.0, 1.5, 2.5, None):
        label = "без жёстких коридоров" if scale is None else f"допуски x{scale}"
        model = build_model(foods, recipes, tol_scale=scale, targets=targets,
                            meal_shares=meal_shares, meal_tol=meal_tol)
        for recipe_id in excluded_recipes:
            for meal in model.MEALS:
                model.w[recipe_id, meal].fix(0)
        res = solver.solve(model, tee=False, load_solutions=False)
        ok = str(res.solver.termination_condition) == "optimal"
        print(f"  {label}: {res.solver.termination_condition}")
        if ok:
            model.solutions.load_from(res)
            return model, scale
    return None, None


def report(foods, recipes, model, scale):
    rows = []
    for k in MEALS:
        for i in model.FOODS:
            g = pyo.value(model.x[i, k])
            if g and g > 0.5:
                rows.append([k, foods.at[i, "name"], CLUSTER_NAMES.get(int(foods.at[i, "cluster"]), "?"),
                             "продукт", round(g), round(g * foods.at[i, "kcal"] / 100)])
        for j in model.RECIPES:
            p = pyo.value(model.y[j, k])
            if p and p > 0.01:
                rows.append([k, recipes.at[j, "name"], CLUSTER_NAMES.get(int(recipes.at[j, "cluster"]), "?"),
                             "блюдо", round(p * PORTION_G), round(p * recipes.at[j, "kcal"] * PORTION_G / 100)])
    plan = pd.DataFrame(rows, columns=["Приём", "Позиция", "Кластер", "Тип", "Граммы", "ккал"])

    for k in MEALS:
        part = plan[plan["Приём"] == k]
        print(f"\n=== {k.upper()} — {part['ккал'].sum():.0f} ккал "
              f"(норма {TARGETS['kcal'] * MEAL_SHARES[k]:.0f}) ===")
        print(part.drop(columns=["Приём"]).to_string(index=False))

    print("\n=== ИТОГО ЗА ДЕНЬ ===")
    k_tol = 1.0 if scale is None else scale
    for n in NUT:
        v = sum(pyo.value(model.x[i, k]) * foods.at[i, n] / 100 for i in model.FOODS for k in model.MEALS) + \
            sum(pyo.value(model.y[j, k]) * recipes.at[j, n] * PORTION_G / 100
                for j in model.RECIPES for k in model.MEALS)
        lo, hi = TARGETS[n] - TOLERANCES[n] * k_tol, TARGETS[n] + TOLERANCES[n] * k_tol
        status = "OK" if lo <= v <= hi else ("коридор не задавался" if scale is None else "НАРУШЕН")
        print(f"  {n:8s} {v:7.1f} / {TARGETS[n]:6.0f}  "
              f"({v - TARGETS[n]:+6.1f})  коридор [{lo:.0f}; {hi:.0f}]  {status}")
    print(f"\nпозиций в меню: {len(plan)} | кластеры: {sorted(plan['Кластер'].unique())}")


if __name__ == "__main__":
    foods, recipes = build_pool()
    solver, solver_name = get_solver()
    print("решатель:", solver_name)
    model, scale = solve(foods, recipes, solver)
    if model is None:
        print("❌ нерешаемо даже без коридоров — сократи пул или ослабь TARGETS")
    else:
        if scale is None:
            print("⚠️ коридоры сняты: решение есть, но БЖУ только штрафуются в цели")
        elif scale != 1.0:
            print(f"⚠️ решение найдено после расширения допусков в {scale} раза")
        report(foods, recipes, model, scale)