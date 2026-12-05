# Структура репозитория:
#     app.py
#     requirements.txt
#     data/foods.csv
#     data/foods_clustered_ABC.csv
#     data/recipes_with_macros.csv

from pathlib import Path
import ast
import re

import numpy as np
import pandas as pd
import streamlit as st

# Пути к файлам
HERE = Path(__file__).resolve().parent


def _find(name, required=True):
    for c in (HERE / "data" / name, HERE / name, Path(name)):
        if c.exists():
            return c
    if required:
        raise FileNotFoundError(f"нет файла {name} (положи в папку data рядом с app.py)")
    return None


try:
    FOODS_CSV = _find("foods.csv")
    CLUSTER_CSV = _find("foods_clustered_ABC.csv")
    RECIPE_CSV = _find("recipes_with_macros.csv")
    DATA_ERR = None
except FileNotFoundError as e:
    FOODS_CSV = CLUSTER_CSV = RECIPE_CSV = None
    DATA_ERR = str(e)


def _find_all(pattern):
    out = []
    for base in (HERE / "data", HERE):
        if base.exists():
            out += sorted(base.glob(pattern))
    return out


DETAILS_CSVS = _find_all("recipes_details*.csv")


class DataError(Exception):
    """Файл найден, но это не тот CSV (битая шапка, другой разделитель, LFS-указатель)."""


def read_table(path, usecols, name, min_rows=50):
    size = path.stat().st_size / 1e6
    head = pd.read_csv(path, nrows=0)
    missing = [c for c in usecols if c not in head.columns]
    if missing:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            first = f.readline()[:140]
        raise DataError(
            f"**Файл `{name}` не похож на нужный.**\n\n"
            f"- путь: `{path}`\n"
            f"- размер: {size:.2f} МБ\n"
            f"- не найдены колонки: `{', '.join(missing)}`\n"
            f"- реальные колонки: `{', '.join(map(str, list(head.columns)[:8]))}`\n"
            f"- первая строка: `{first}`\n\n"
            f"Скорее всего файл повреждён (пересохранён в Excel), загружен как LFS-указатель "
            f"или это другой файл. Замени его на `recipes_with_macros.csv` из папки `data`."
        )
    df = pd.read_csv(path, usecols=usecols, on_bad_lines="skip")
    if len(df) < min_rows:
        raise DataError(
            f"**Файл `{name}` прочитался, но строк почти нет** ({len(df)}).\n\n"
            f"- путь: `{path}`\n"
            f"- размер: {size:.2f} МБ\n\n"
            f"Вероятно, другой разделитель (`;` вместо `,`) или файл обрезан."
        )
    return df


# Excel сохраняет числа с запятой - приводим такие колонки к float
def _num(df, cols):
    for c in cols:
        if c in df.columns and not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.to_numeric(
                df[c].astype(str).str.replace(",", ".", regex=False).str.strip(),
                errors="coerce")
    return df


@st.cache_data(show_spinner="Загружаю описания рецептов…")
# Описания, ингредиенты и шаги — читаются только при показе рецепта
def load_details(paths):
    if not paths:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    return df.drop_duplicates("recipe_title").set_index("recipe_title")

# Колонки ingredients/directions хранятся как строковое представление списка
def _as_list(value):
    try:
        v = ast.literal_eval(value)
        return v if isinstance(v, list) else [str(v)]
    except (ValueError, SyntaxError):
        return [str(value)]


def show_recipe(details, name):
    if details.empty or name not in details.index:
        st.info("Описание для этого блюда не загружено.")
        return
    rec = details.loc[name]
    sub = str(rec.get("subcategory", "") or "")
    kcal = float(rec.get("total_kcal", 0) or 0)
    st.caption(f"{sub} · {kcal:.0f} ккал на всё блюдо")

    desc = str(rec.get("description", "") or "").strip()
    if desc and desc.lower() != "nan":
        st.write(desc)

    st.markdown("**Ингредиенты**")
    for ing in _as_list(rec.get("ingredients", "")):
        st.markdown(f"- {ing}")

    st.markdown("**Приготовление**")
    for n, step in enumerate(_as_list(rec.get("directions", "")), 1):
        st.markdown(f"{n}. {step}")

NUT = ["kcal", "protein", "fat", "carbs"] # список нутриентов
CLUSTER_COL = "cluster_A"
CLUSTER_NAMES = {0: "белковые", 
                 1: "овощи/фрукты", 
                 2: "крупы/хлеб",
                 3: "жировые", 
                 4: "смешанные/фастфуд"}

SKIP_CAT = {"Restaurant Foods", 
            "Fast Foods", 
            "Sweets", 
            "Snacks", 
            "Baby Foods",
            "American Indian/Alaska Native Foods", 
            "Spices and Herbs", 
            "Beverages"}

DESSERT = r"cake|pie|cookie|doughnut|sundae|ice cream|candy"
ALCO = (r"cocktail|beer|wine|vodka|rum|whiskey|whisky|margarita|martini|sangria|"
        r"liqueur|champagne|mojito|bourbon|tequila|brandy|schnapps|punch")
BAD_WORDS = (r"dried|dehydrated|\bdry\b|powder|concentrate|\bmix\b|unprepared|"
             r"extract|syrup|sauce|dressing|gravy|jam|preserve|seasoning|"
             r"infant formula|babyfood|flour|paste|fluid|whey|carob|topping|"
             r"granita|sherbet|pudding|frosting|glaze|nectar")
GOOD_DISH = (r"beef|chicken|pork|lamb|turkey|fish|seafood|shrimp|main dish|dinner|lunch|"
             r"breakfast|brunch|pancake|salad|slaw|soup|stew|chili|pasta|rice|bean|"
             r"vegetable|vegetarian|pizza|burrito|taco|sandwich|burger|casserole|"
             r"omelet|frittata|egg|potato|fries|mushroom|granola|oatmeal|grits|polenta|"
             r"hummus|falafel|gyros|curry|stir|roast|corned|meatball|meatloaf|empanada|"
             r"dumpling|lasagna|quinoa|appetizer|snack")

CAPS = {"Fats and Oils": (5, 30), 
        "Vegetables and Vegetable Products": (50, 400),
        "Fruits and Fruit Juices": (50, 400),
        "Cereal Grains and Pasta": (30, 200), 
        "Baked Products": (30, 200),
        "Breakfast Cereals": (30, 150), 
        "Nut and Seed Products": (10, 60),
        "Legumes and Legume Products": (30, 250), 
        "Dairy and Egg Products": (30, 300),
        "Finfish and Shellfish Products": (40, 250), 
        "Poultry Products": (40, 250),
        "Beef Products": (40, 250), 
        "Pork Products": (40, 250),
        "Lamb, Veal, and Game Products": (40, 250),
        "Sausages and Luncheon Meats": (20, 120),
        "Soups, Sauces, and Gravies": (50, 300),
        "Meals, Entrees, and Side Dishes": (80, 400)}
DEFAULT_CAP = (30, 300)

WEEK = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]


# ============================================================
# АЛЛЕРГЕНЫ
# ============================================================
ALLERGENS = {
    "Молоко и лактоза": r"milk|cheese|butter|buttermilk|cream|yogurt|yoghurt|dairy|"
                        r"whey|curd|kefir|ghee|casein|lactose|mozzarella|parmesan|cheddar",
    "Глютен и пшеница": r"wheat|flour|bread|pasta|noodle|barley|rye|couscous|semolina|"
                        r"bulgur|cracker|biscuit|pretzel|bagel|bun|cake|pancake|waffle|"
                        r"dough|tortilla|stuffing|breadcrumb",
    "Яйца": r"\begg\b|eggs|mayonnaise|omelet|omelette|meringue|frittata|quiche",
    "Орехи": r"\bnut\b|nuts|almond|cashew|walnut|pecan|pistachio|hazelnut|peanut|"
             r"macadamia|praline|marzipan",
    "Рыба": r"fish|salmon|tuna|cod|trout|tilapia|halibut|sardine|anchov|mackerel|"
            r"pollock|herring|\bbass\b|catfish|haddock",
    "Морепродукты": r"shrimp|prawn|crab|lobster|shellfish|scallop|mussel|clam|oyster|"
                    r"squid|octopus|crawfish",
    "Соя": r"soy|soya|tofu|edamame|tempeh|miso|soybean",
    "Кунжут": r"sesame|tahini",
    "Горчица": r"mustard",
    "Сельдерей": r"celery",
}


def allergen_pattern(allergens=(), custom=()):
    """Регулярное выражение по выбранным аллергенам и произвольным словам."""
    parts = [ALLERGENS[a] for a in allergens if a in ALLERGENS]
    for word in custom:
        w = str(word).strip().lower()
        if w:
            parts.append(r"\b" + re.escape(w) + r"\b")
    return "|".join(parts) if parts else None


def hits(series, pattern):
    """True там, где в тексте встречается аллерген."""
    if not pattern:
        return pd.Series(False, index=series.index)
    return series.astype(str).str.contains(pattern, case=False, na=False, regex=True)


@st.cache_data(show_spinner="Проверяю аллергены в составе блюд…")
def banned_titles(paths=(), pattern=None):
    """Названия блюд, у которых аллерген есть в названии или в списке ингредиентов."""
    if not pattern or not paths:
        return ()
    bad = set()
    for p in paths:
        try:
            d = pd.read_csv(p, usecols=["recipe_title", "ingredients"])
        except Exception:
            continue
        text = d["recipe_title"].astype(str) + " " + d["ingredients"].astype(str)
        bad.update(d.loc[hits(text, pattern), "recipe_title"].astype(str))
    return tuple(sorted(bad))


# 1. ДАННЫЕ: ПУЛ КАНДИДАТОВ

# 7 признаков варианта A: log(граммы) + доли калорий из БЖУ.
def _feat7(g, params=None):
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

# n самых типичных позиций кластера, по возможности из разных категорий.
def _pick(sub, Z, n, per_cat=3):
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


@st.cache_data(show_spinner=False)
# Продукты (module 1, cluster_A) + блюда (module 2) → таблицы кандидатов.
def build_pool(n_food=14, n_dish=10, allergens=(), custom=()): # число продуктов (n_food=14), блюд (n_dish=10) из кластера
    # allergens/custom — выбранные аллергены: совпавшие позиции не попадают в пул
    pat = allergen_pattern(allergens, custom)

    fo = read_table(FOODS_CSV, ["fdc_id", "name", "category", "kcal", "protein", "fat", "carbs"], "foods.csv")
    cl = read_table(CLUSTER_CSV, ["fdc_id", CLUSTER_COL], "foods_clustered_ABC.csv")

    fo = _num(fo, ["kcal", "protein", "fat", "carbs"])
    cl = _num(cl, ["fdc_id", CLUSTER_COL])

    fo = fo.merge(cl, on="fdc_id", how="inner")
    fo[CLUSTER_COL] = fo[CLUSTER_COL].astype(int)

    bad = (fo["name"].str.contains("Alcoholic|" + DESSERT + "|" + BAD_WORDS,case=False, na=False)
           | (fo["kcal"] <= 0) 
           | fo["category"].isin(SKIP_CAT)
           | (fo[NUT[1:]].sum(axis=1) <= 0))
    fo = fo[~bad].copy()
    fo = fo[~hits(fo["name"], pat)].copy()          # аллергены в названии продукта
    if fo.empty:
        raise DataError("После фильтра по аллергенам не осталось ни одного продукта. "
                        "Снимите часть запретов.")

    key = (fo["kcal"].fillna(0).map("{:.1f}".format) + "|"
           + fo["protein"].fillna(0).map("{:.1f}".format) + "|"
           + fo["fat"].fillna(0).map("{:.1f}".format) + "|"
           + fo["carbs"].fillna(0).map("{:.1f}".format))
    fo = (fo.assign(_l=fo["name"].str.len(), _k=key)
            .sort_values("_l").drop_duplicates("_k")
            .drop(columns=["_l", "_k"]).reset_index(drop=True))

    Zf, params = _feat7(fo)
    clusters = sorted(fo[CLUSTER_COL].unique())
    fo_sel = pd.concat([
        _pick(fo[(fo[CLUSTER_COL] == c).values].reset_index(drop=True),
              Zf[(fo[CLUSTER_COL] == c).values], n_food) for c in clusters
    ], ignore_index=True)
    cent = np.array([Zf[(fo[CLUSTER_COL] == c).values].mean(axis=0) for c in clusters])

    use = ["recipe_title", "category", "total_weight", "kcal_per_100g",
           "protein_per_100g", "fat_per_100g", "carbs_per_100g"]
    rc = read_table(RECIPE_CSV, use, "recipes_with_macros.csv")
    rc = _num(rc, use[2:]).dropna().drop_duplicates("recipe_title")
    rc = rc[rc["kcal_per_100g"].between(90, 380)
            & rc["total_weight"].between(120, 700)
            & rc["category"].str.contains(GOOD_DISH, case=False, na=False)
            & ~rc["recipe_title"].str.contains(ALCO + "|" + BAD_WORDS + "|" + DESSERT,
                                               case=False, na=False)]
    # аллергены: по названию блюда и по составу (ingredients из recipes_details*.csv)
    ban = set(banned_titles(tuple(str(p) for p in DETAILS_CSVS), pat))
    rc = rc[~hits(rc["recipe_title"], pat) & ~rc["recipe_title"].astype(str).isin(ban)].copy()
    if rc.empty:
        raise DataError("После фильтра по аллергенам не осталось ни одного блюда. "
                        "Снимите часть запретов.")

    rc = (rc.assign(_l=rc["recipe_title"].str.len()).sort_values("_l")
            .drop_duplicates(subset=["protein_per_100g", "fat_per_100g", "carbs_per_100g"])
            .drop(columns="_l").reset_index(drop=True))
    rc = rc.rename(columns={"protein_per_100g": "protein", "fat_per_100g": "fat",
                            "carbs_per_100g": "carbs", "kcal_per_100g": "kcal"})
    Zr, _ = _feat7(rc, params)
    rc["cluster"] = np.argmin(((Zr[:, None, :] - cent[None]) ** 2).sum(2), axis=1)
    rc_sel = pd.concat([
        _pick(rc[(rc["cluster"] == c).values].reset_index(drop=True),
              Zr[(rc["cluster"] == c).values], n_dish)
        for c in sorted(rc["cluster"].unique())
    ], ignore_index=True)

    cap = fo_sel["category"].map(CAPS)
    foods = pd.DataFrame({
        "name": fo_sel["name"].values, "category": fo_sel["category"].values,
        "cluster": fo_sel[CLUSTER_COL].values,
        "kcal": fo_sel["kcal"].values, "protein": fo_sel["protein"].values,
        "fat": fo_sel["fat"].values, "carbs": fo_sel["carbs"].values,
        "min_g": [c[0] if isinstance(c, tuple) else DEFAULT_CAP[0] for c in cap],
        "max_g": [c[1] if isinstance(c, tuple) else DEFAULT_CAP[1] for c in cap],
    }).reset_index(drop=True)

    recipes = pd.DataFrame({
        "name": rc_sel["recipe_title"].values, "category": rc_sel["category"].values,
        "cluster": rc_sel["cluster"].values,
        "kcal": rc_sel["kcal"].values, "protein": rc_sel["protein"].values,
        "fat": rc_sel["fat"].values, "carbs": rc_sel["carbs"].values,
    }).reset_index(drop=True)
    recipes["is_breakfast"] = recipes["name"].str.contains(
        "breakfast|pancake|waffle|egg|smoothie|oat|toast|muffin|porridge|cereal",
        case=False, na=False) | recipes["category"].str.contains(
        "breakfast|brunch", case=False, na=False)
    return foods, recipes

# В реализации параметры задачи хранятся в словаре cfg и передаются в функцию build_model, 
# где становятся параметрами модели Pyomo: m.food_nutr, m.recipe_nutr, m.food_min, m.food_max. 
# Целевая функция записана в m.obj, ограничения — в объектах m.nutr_lo/…/m.junk.

# 2. МОДЕЛЬ MILP
def build_model(foods, recipes, cfg, tol_scale=1.0): # tol_scale=1.0 - коэффициент расширения коридора σ
    import pyomo.environ as pyo

    # tol для калорий вычисляется как процент от нормы, а для макронутриентов задаётся в граммах напрямую, 
    # поэтому Δ[kcal] и Δ[protein] имеют разную природу, хотя в модели используются одинаково.
    meals, targets, tol = cfg["meals"], cfg["targets"], cfg["tolerances"] # ..., T[n] (целевая норма нутриента), Δ[n] (допустимое отклонение)
    shares = cfg["meal_shares"] # s[k] (доля приема пищи по калориям)
    m = pyo.ConcreteModel()

    # 1.2. Множества и индексы
    m.FOODS = pyo.Set(initialize=foods.index.tolist())                                           # I (продукты)
    m.RECIPES = pyo.Set(initialize=recipes.index.tolist())                                       # J (готовые блюда)
    m.MEALS = pyo.Set(initialize=meals)                                                          # K (приемы пищи)
    m.CLUSTERS = pyo.Set(initialize=sorted({int(x) for x in
                                            list(foods["cluster"]) + list(recipes["cluster"])})) # C (кластеры продуктов)
    m.NUTRIENTS = pyo.Set(initialize=NUT)                                                        # N (нутриенты: КБЖУ)

    m.food_nutr = pyo.Param(m.FOODS, m.NUTRIENTS, initialize={
        (i, n): float(foods.at[i, n]) for i in m.FOODS for n in m.NUTRIENTS})                     # a[i, n] (нутриент n в 100 г продукта i)
    m.food_min = pyo.Param(m.FOODS, initialize={i: float(foods.at[i, "min_g"]) for i in m.FOODS}) # l[i] (минимальная масса продукта)
    m.food_max = pyo.Param(m.FOODS, initialize={i: float(foods.at[i, "max_g"]) for i in m.FOODS}) # u[i] (максимальная масса продукта)

    # m.recipe_nutr — это не на 100 г, а на одну порцию: значения из recipes уже умножены на portion_g / 100, 
    # тогда как m.food_nutr — на 100 г. Поэтому в ограничениях граммы продуктов делятся на 100, 
    # а порции блюд — нет.
    m.recipe_nutr = pyo.Param(m.RECIPES, m.NUTRIENTS, initialize={
        (j, n): float(recipes.at[j, n]) * cfg["portion_g"] / 100.0
        for j in m.RECIPES for n in m.NUTRIENTS})                                                  # b[j, n] (нутриент n в одной порции блюда j)
    m.recipe_compat = pyo.Param(m.RECIPES, m.MEALS, initialize={
        (j, k): int(recipes.at[j, "is_breakfast"] if k == "Завтрак"
                    else not recipes.at[j, "is_breakfast"])
        for j in m.RECIPES for k in m.MEALS})

    # 1.4. Переменные (ЧТО НАЙДЕТ РЕШАТЕЛЬ ПО ИТОГУ)
    # сколько граммов продукта i съесть в приём k
    m.x = pyo.Var(m.FOODS, m.MEALS, domain=pyo.NonNegativeReals)    # (граммы) x[i, k]
    # выбран ли продукт i в приём k
    m.z = pyo.Var(m.FOODS, m.MEALS, domain=pyo.Binary)              # z[i, k]

    # сколько порций блюда j съесть в приём k
    m.y = pyo.Var(m.RECIPES, m.MEALS, domain=pyo.NonNegativeReals)  # (порции) y[j, k]
    # выбрано ли блюдо j в приём k
    m.w = pyo.Var(m.RECIPES, m.MEALS, domain=pyo.Binary)            # w[j, k]

    # отклонение фактического количества нутриента от нормы
    m.dev = pyo.Var(m.NUTRIENTS, domain=pyo.NonNegativeReals)       # dev[n]

    y_min, y_max = cfg["y_min"], cfg["y_max"]

    # Зачем нужны пары «непрерывная + бинарная»: нам нужно, чтобы граммы были либо нулём, либо в разумном диапазоне. 
    # Без z модель положила бы по 0,3 г каждого из 70 продуктов — формально ограничения выполнены, но меню бессмысленное. 
    # Конструкция l·z ≤ x ≤ u·z называется semi-continuous variable: 
    # при z = 0 переменная жёстко равна нулю, 
    # при z = 1 — лежит в допустимом диапазоне. 
    # Это и есть причина, по которой задача целочисленная.

    # 1.5. Ограничения (№)

    # (1), (2) - Одновременно задают минимальную порцию (не 3 г масла) 
    # и максимальную (не 500 г мяса), а также обнуляют переменную, 
    # если позиция не выбрана.

    # (3), (4) - Один и тот же продукт нельзя «добрать» в двух приёмах 
    # пищи сверх дневного максимума; блюдо не может повториться в двух приёмах.

    # Связка "выбрано - значит в диапазоне" (1)
    m.food_ub = pyo.Constraint(
        m.FOODS, m.MEALS, rule=lambda m, i, k: m.x[i, k] <= m.food_max[i] * m.z[i, k]) # l[i] * z ≤ x ≤ u[i] * z
    m.food_lb = pyo.Constraint(
        m.FOODS, m.MEALS, rule=lambda m, i, k: m.x[i, k] >= m.food_min[i] * m.z[i, k]) # l[i] * z ≤ x ≤ u[i] * z
    
    # Не больше максимальной порции за день (3)
    m.food_day = pyo.Constraint(
        m.FOODS, rule=lambda m, i: sum(m.x[i, k] for k in m.MEALS) <= m.food_max[i]) # Σ_k x ≤ u[i] 
    
    # Связка "выбрано - значит в диапазоне" (2)
    m.dish_ub = pyo.Constraint(
        m.RECIPES, m.MEALS, rule=lambda m, j, k: m.y[j, k] <= y_max * m.w[j, k]) # y_min·w ≤ y ≤ y_max·w
    m.dish_lb = pyo.Constraint(
        m.RECIPES, m.MEALS, rule=lambda m, j, k: m.y[j, k] >= y_min * m.w[j, k]) # y_min·w ≤ y ≤ y_max·w
    
    # Не больше максимальной порции за день (4)
    m.dish_day = pyo.Constraint(
        m.RECIPES, rule=lambda m, j: sum(m.y[j, k] for k in m.MEALS) <= y_max) # Σ_k y ≤ y_max

    
    # Совместимость блюда с приёмом пищи (5)
    # compat — бинарный параметр: 1, если блюдо подходит к приёму, иначе 0. 
    # Завтрак допускает только «завтрачные» блюда (по названию и категории), 
    # обед и ужин — только «незавтрачные». 
    # Так из модели исчезают супы на завтрак и панкейки на ужин.
    m.dish_compat = pyo.Constraint(
        m.RECIPES, m.MEALS, rule=lambda m, j, k: m.y[j, k] <= y_max * m.recipe_compat[j, k]) # y[j, k] ≤ y_max · compat[j, k]

    # Блюдо не может стоять в двух приёмах одного дня (иначе 0.5 + 0.5 порции
    # выглядят как повтор блюда в меню)
    m.dish_once = pyo.Constraint(
        m.RECIPES, rule=lambda m, j: sum(m.w[j, k] for k in m.MEALS) <= 1)

    # Блюда, уже использованные в другие дни недели: w[j, k] = 0
    banned_names = set(cfg.get("banned_dishes") or ())
    banned_j = [j for j in m.RECIPES if str(recipes.at[j, "name"]) in banned_names]
    if banned_j:
        m.dish_ban = pyo.Constraint(
            banned_j, m.MEALS, rule=lambda m, j, k: m.w[j, k] == 0)

    # Минимум блюд в дневном меню
    if cfg.get("min_dishes_day", 0) > 0:
        m.dish_min_day = pyo.Constraint(
            rule=lambda m: sum(m.w[j, k] for j in m.RECIPES for k in m.MEALS)
            >= cfg["min_dishes_day"])

    # Коридор по нутриентам (жёсткое требование) (6)
    # T[n] − Δ[n]·σ ≤ Σ_i a[i,n]·x[i,k]/100 + Σ_j b[j,n]·y[j,k] ≤ T[n] + Δ[n]·σ
    def total(m, n):
               # Σ_i a[i,n]·x[i,k]/100 и  Σ_j b[j,n]·y[j,k]
        return sum(m.food_nutr[i, n] * m.x[i, k] / 100.0 for i in m.FOODS for k in m.MEALS) + \
               sum(m.recipe_nutr[j, n] * m.y[j, k] for j in m.RECIPES for k in m.MEALS)

    if tol_scale is not None:
        # T[n] − Δ[n]·σ ≤
        m.nutr_lo = pyo.Constraint(
            m.NUTRIENTS, rule=lambda m, n: total(m, n) >= targets[n] - tol[n] * tol_scale)
        # ≤ T[n] + Δ[n]·σ
        m.nutr_hi = pyo.Constraint(
            m.NUTRIENTS, rule=lambda m, n: total(m, n) <= targets[n] + tol[n] * tol_scale)

    # Отклонение от нормы (мягкое требование) (7)
    # Это линеаризация модуля. 
    # Мы не можем записать dev[n] = |факт − T[n]| — модуль нелинейный. 
    # Но две линейные неравенства дают dev[n] ≥ |факт − T[n]|, 
    # а поскольку dev стоит в цели с положительным весом и минимизируется, 
    # решатель всегда «прижмёт» его к точному значению модуля. 
    # Так работает стандартный приём: абсолютная величина в цели заменяется двумя неравенствами.
    m.dev_pos = pyo.Constraint(m.NUTRIENTS, rule=lambda m, n: total(m, n) - targets[n] <= m.dev[n]) # dev[n] ≥ Σ ... − T[n]
    m.dev_neg = pyo.Constraint(m.NUTRIENTS, rule=lambda m, n: targets[n] - total(m, n) <= m.dev[n]) # dev[n] ≥ T[n] − Σ ...

    def meal_kcal(m, k):
        return sum(m.food_nutr[i, "kcal"] * m.x[i, k] / 100.0 for i in m.FOODS) + \
               sum(m.recipe_nutr[j, "kcal"] * m.y[j, k] for j in m.RECIPES)

    # Энергетическая структура приёма (8)
    # Завтрак не может быть на 800 ккал при норме 475 — иначе модель «свалит» всё в один приём.
    # T_kcal·s[k]·(1−γ) ≤ калории приёма k ≤ T_kcal·s[k]·(1+γ)
    m.meal_lo = pyo.Constraint(
        m.MEALS, rule=lambda m, k: meal_kcal(m, k)
        >= targets["kcal"] * shares[k] * (1 - cfg["meal_tol"])) # T_kcal·s[k]·(1−γ) ≤ калории приёма k
    m.meal_hi = pyo.Constraint(
        m.MEALS, rule=lambda m, k: meal_kcal(m, k)
        <= targets["kcal"] * shares[k] * (1 + cfg["meal_tol"])) # калории приёма k ≤ T_kcal·s[k]·(1+γ)

    # Ограничение на размер одной позиции (9)
    # Одно блюдо не может занять больше 60 % калорий приёма. 
    # Без этого модель любит ставить один жирный продукт и добирать остальное зеленью.
    # калории позиции ≤ ρ · T_kcal · s[k]
    m.item_cap_food = pyo.Constraint(
        m.FOODS, m.MEALS, rule=lambda m, i, k: m.food_nutr[i, "kcal"] * m.x[i, k] / 100.0
        <= cfg["item_share"] * targets["kcal"] * shares[k])
    m.item_cap_dish = pyo.Constraint(
        m.RECIPES, m.MEALS, rule=lambda m, j, k: m.recipe_nutr[j, "kcal"] * m.y[j, k]
        <= cfg["item_share"] * targets["kcal"] * shares[k])

    # Минимум позиций (разнообразие) (10)
    # Не менее 2 позиций в приёме и 8 за день. 
    # 3Именно это ограничение делает меню «меню», а не «три продукта на день».
    m.min_per_meal = pyo.Constraint(
        m.MEALS, rule=lambda m, k: sum(m.z[i, k] for i in m.FOODS)
        + sum(m.w[j, k] for j in m.RECIPES) >= cfg["min_items_meal"]) # Σ_i z[i,k] + Σ_j w[j,k] ≥ m[k] (в каждом приёме)
    m.min_per_day = pyo.Constraint(
        rule=lambda m: sum(m.z[i, k] for i in m.FOODS for k in m.MEALS)
        + sum(m.w[j, k] for j in m.RECIPES for k in m.MEALS) >= cfg["min_items_day"]) # ΣΣ ... ≥ m_day (за день)

    def cluster_kcal(m, k, clusters):
        return (sum(m.food_nutr[i, "kcal"] * m.x[i, k] / 100.0
                    for i in m.FOODS if int(foods.at[i, "cluster"]) in clusters)
                + sum(m.recipe_nutr[j, "kcal"] * m.y[j, k]
                      for j in m.RECIPES if int(recipes.at[j, "cluster"]) in clusters))

    # Структура тарелки (11)
    # Σ_{c∈{1,2}} — сумма калорий только по продуктам кластеров «овощи/фрукты» и «крупы/хлеб»; 
    # Σ_{c∈{0,3}} — по «белковым» и «жировым». 
    # Это формализация принципа здоровой тарелки: 
    # в каждом приёме не менее 15 % калорий из растительной части 
    # и не менее 25 % из белково-жировой.
    m.plate_plant = pyo.Constraint(
        m.MEALS, rule=lambda m, k: cluster_kcal(m, k, cfg["plant_clusters"])
        >= cfg["plant_min_share"] * targets["kcal"] * shares[k]) # Σ_{c∈{1,2}} калории ≥ π · T_kcal · s[k] (овощи и фрукты)
    m.plate_prot = pyo.Constraint(
        m.MEALS, rule=lambda m, k: cluster_kcal(m, k, cfg["protein_clusters"])
        >= cfg["protein_min_share"] * targets["kcal"] * shares[k]) # Σ_{c∈{0,3}} калории ≥ β · T_kcal · s[k] (белковые и жировые)

    def in_cluster(m, c):
        fi = [i for i in m.FOODS if int(foods.at[i, "cluster"]) == c]
        rj = [j for j in m.RECIPES if int(recipes.at[j, "cluster"]) == c]
        return fi, rj

    # Разнообразие по кластерам (12-13)
    # 1 ≤ Σ_{c} (z + w) ≤ 5 для c ∈ {0,1,2,3}
    # Σ_{c=4} калории ≤ 0,15 · T_kcal
    # Каждый из четырёх «полезных» кластеров должен встретиться в дневном рационе хотя бы раз и не более пяти раз. 
    # Кластер 4 («смешанные/фастфуд») ограничен 15 % дневных калорий — это и есть механизм «продукты с меткой ограничение».
    # (12)
    def div_lo(m, c):
        if c not in cfg["clusters_required"]:
            return pyo.Constraint.Skip
        fi, rj = in_cluster(m, c)
        return sum(m.z[i, k] for i in fi for k in m.MEALS) + \
               sum(m.w[j, k] for j in rj for k in m.MEALS) >= cfg["min_per_cluster"]
    # (13)
    def div_hi(m, c):
        fi, rj = in_cluster(m, c)
        return sum(m.z[i, k] for i in fi for k in m.MEALS) + \
               sum(m.w[j, k] for j in rj for k in m.MEALS) <= cfg["max_per_cluster"]

    m.div_lo = pyo.Constraint(m.CLUSTERS, rule=div_lo)
    m.div_hi = pyo.Constraint(m.CLUSTERS, rule=div_hi)

    junk_f = [i for i in m.FOODS if int(foods.at[i, "cluster"]) == cfg["junk_cluster"]]
    junk_r = [j for j in m.RECIPES if int(recipes.at[j, "cluster"]) == cfg["junk_cluster"]]
    
    # доля "смешанных"
    m.junk = pyo.Constraint(
        rule=lambda m: sum(m.food_nutr[i, "kcal"] * m.x[i, k] / 100.0
                           for i in junk_f for k in m.MEALS)
        + sum(m.recipe_nutr[j, "kcal"] * m.y[j, k] for j in junk_r for k in m.MEALS)
        <= cfg["junk_share"] * targets["kcal"])

    # Целевая функция
    # min  Σ_n w[n] · dev[n]/T[n]  +  λ · (Σ z + Σ w) ((1) + (2))
    # (1) Взвешенное относительное отклонение. 
    # Деление на T[n] приводит все нутриенты к безразмерной шкале: 
    # 10 г белка и 10 ккал — совершенно разные величины, 
    # без нормировки граммы «перевесили» бы калории в сотни раз. 
    # Веса w = (1; 5; 3; 2) задают приоритеты: 
    # белку отклонение прощается в 5 раз дороже, чем калориям, жирам — в 3 раза, углеводам — в 2 раза. 
    # Это содержательное предпочтение: недобор белка хуже перебора калорий.
    # (2) Штраф за количество позиций. 
    # λ = 0,01 мал по сравнению с отклонениями: 
    # он работает как «тай-брейкер» — при равном отклонении выбирает меню из меньшего числа позиций. 
    # Без него решатель безразличен к тому, 8 позиций в меню или 20.
    m.obj = pyo.Objective(
        expr=sum(cfg["weights"][n] * m.dev[n] / targets[n] for n in m.NUTRIENTS)
             + cfg["lambda_item"] * (sum(m.z[i, k] for i in m.FOODS for k in m.MEALS)
                                     + sum(m.w[j, k] for j in m.RECIPES for k in m.MEALS)),
        sense=pyo.minimize)
    return m

# Обработка неразрешимости. Возвращает (модель, имя решателя, лог попыток, использованный масштаб допусков)
def solve_diet(foods, recipes, cfg):
    try:
        import pyomo.environ as pyo
    except ImportError:
        return None, None, [], None

    solver, sname = None, None
    for name in ["appsi_highs", "cbc", "glpk", "highs"]:
        try:
            s = pyo.SolverFactory(name)
            if s.available(exception_flag=False):
                solver, sname = s, name
                break
        except Exception:
            pass
    if solver is None:
        return None, None, [], None

    log = []
    # Если при заданных коридорах задача несовместна 
    # (например, минимум 8 позиций при узких коридорах),
    #  код не падает, а проходит «лестницу»
    for scale in (1.0, 1.5, 2.5, None):
        #То есть сначала пробует исходные коридоры, потом расширяет их в 1,5 и 2,5 раза, 
        # а на последнем шаге вообще снимает жёсткие коридоры и оставляет только штраф в цели. 
        # Это классическая идея эластичного программирования: жёсткое ограничение заменяется штрафом за его нарушение. 
        # Пользователю показывается, с каким коэффициентом удалось решить задачу.
        model = build_model(foods, recipes, cfg, tol_scale=scale)
        res = solver.solve(model, tee=False)
        cond = str(res.solver.termination_condition)
        log.append((scale, cond))
        if cond == "optimal":
            return model, sname, log, scale
    return None, sname, log, None


def plan_frame(foods, recipes, model, cfg, day=None):
    import pyomo.environ as pyo
    rows = []
    for k in cfg["meals"]:
        for i in model.FOODS:
            g = pyo.value(model.x[i, k])
            if g and g > 0.5:
                rows.append([day, k, foods.at[i, "name"], int(foods.at[i, "cluster"]),
                             CLUSTER_NAMES.get(int(foods.at[i, "cluster"]), "?"), "продукт",
                             round(g), round(g * foods.at[i, "kcal"] / 100, 1),
                             round(g * foods.at[i, "protein"] / 100, 1),
                             round(g * foods.at[i, "fat"] / 100, 1),
                             round(g * foods.at[i, "carbs"] / 100, 1)])
        for j in model.RECIPES:
            p = pyo.value(model.y[j, k])
            if p and p > 0.01:
                grams = p * cfg["portion_g"]
                rows.append([day, k, recipes.at[j, "name"], int(recipes.at[j, "cluster"]),
                             CLUSTER_NAMES.get(int(recipes.at[j, "cluster"]), "?"), "блюдо",
                             round(grams), round(grams * recipes.at[j, "kcal"] / 100, 1),
                             round(grams * recipes.at[j, "protein"] / 100, 1),
                             round(grams * recipes.at[j, "fat"] / 100, 1),
                             round(grams * recipes.at[j, "carbs"] / 100, 1)])
    return pd.DataFrame(rows, columns=["День", "Приём", "Позиция", "Кластер", "Группа", "Тип",
                                       "Граммы", "ккал", "Б", "Ж", "У"])


def solve_week(foods, recipes, cfg):
    """Меню на неделю: MILP решается последовательно по дням.

    Каждый день — отдельная задача build_model с теми же ограничениями,
    поэтому любой день недели сбалансирован сам по себе. Блюда, уже стоявшие
    в меню в другие дни, запрещаются через cfg["banned_dishes"] (w = 0),
    поэтому меню не повторяется. Если с запретом день не сходится, окно
    сужается: сначала запрещаем все блюда недели, потом только блюда двух
    последних дней, потом предыдущего. Повтор возможен лишь в крайнем случае
    и никогда не бывает подряд.
    """
    frames, logs, scales = [], [], []
    used_by_day = []
    sname_last = None

    for day in cfg["days"]:
        all_used = set().union(*used_by_day) if used_by_day else set()
        last_two = set().union(*used_by_day[-2:]) if used_by_day else set()
        last_one = set(used_by_day[-1]) if used_by_day else set()

        variants = []
        for ban in (all_used, last_two, last_one):
            if ban not in variants:
                variants.append(ban)

        chosen = None
        for ban in variants:
            cfg_day = dict(cfg, banned_dishes=sorted(ban))
            model, sname, log, scale = solve_diet(foods, recipes, cfg_day)
            sname_last = sname
            logs.append((day, log))
            if model is not None:
                chosen = (model, scale)
                break
        if chosen is None:
            return None, sname_last, logs, scales

        model, scale = chosen
        frame = plan_frame(foods, recipes, model, cfg, day)
        frames.append(frame)
        used_by_day.append(set(frame.loc[frame["Тип"] == "блюдо", "Позиция"].astype(str)))
        scales.append(scale)

    return pd.concat(frames, ignore_index=True), sname_last, logs, scales


# 3. СТРАНИЦА
def main():
    st.set_page_config(page_title="Рацион на неделю · MILP", page_icon="🥗", layout="wide")

    st.title("🥗 Рацион на неделю — оптимизация MILP")
    st.caption("Анкета и аллергии → пул кандидатов → MILP на каждый день недели "
               "→ меню по приёмам пищи")

    if DATA_ERR:
        st.error("Не найдены файлы данных. Положи их в папку `data` рядом с `app.py`:\n"
                 "`foods.csv`, `foods_clustered_ABC.csv`, `recipes_with_macros.csv`.\n\n"
                 + DATA_ERR)
        st.stop()

    with st.sidebar:
        st.header("Человек")
        c1, c2 = st.columns(2)
        sex = c1.selectbox("Пол", ["Ж", "М"])
        age = c2.number_input("Возраст", 14, 90, 22)
        height = c1.number_input("Рост, см", 120, 220, 168)
        weight = c2.number_input("Вес, кг", 35, 200, 60)
        activity = st.select_slider(
            "Активность", options=[1.2, 1.375, 1.55, 1.725], value=1.375,
            format_func=lambda x: {1.2: "сидячая", 1.375: "лёгкая",
                                   1.55: "средняя", 1.725: "высокая"}[x])
        goal = st.select_slider(
            "Цель", options=[-0.15, 0.0, 0.10], value=0.0,
            format_func=lambda x: {-0.15: "похудение", 0.0: "поддержание",
                                   0.10: "набор"}[x])

        bmr = (10 * weight + 6.25 * height - 5 * age + (5 if sex == "М" else -161))
        auto_kcal = bmr * activity * (1 + goal)

        st.divider()
        st.header("Аллергии и запреты")
        allergies = st.multiselect(
            "Аллергены",
            options=list(ALLERGENS),
            default=[],
            help="Продукты и блюда, у которых аллерген есть в названии или в составе, "
                 "в модель не попадают.")
        custom_text = st.text_input("Свои запреты через запятую",
                                    placeholder="например: mushroom, pork, shrimp")
        custom = tuple(w.strip().lower() for w in custom_text.split(",") if w.strip())
        if allergies or custom:
            st.caption("Исключено: " + ", ".join(list(allergies) + list(custom)))

        st.divider()
        st.header("Норма")
        manual = st.checkbox("Задать вручную", value=False)
        if manual:
            kcal = st.number_input("Калории, ккал", 1200.0, 4000.0,
                                   float(round(auto_kcal / 50) * 50))
            p_g = st.number_input("Белки, г", 40.0, 300.0, 120.0)
            f_g = st.number_input("Жиры, г", 20.0, 200.0, 70.0)
            c_g = st.number_input("Углеводы, г", 50.0, 600.0, 250.0)
        else:
            st.metric("Расчётная норма", f"{auto_kcal:.0f} ккал")
            sp = st.slider("Доля белка, %", 10, 35, 20)
            sf = st.slider("Доля жира, %", 15, 45, 30)
            sc = 100 - sp - sf
            st.caption(f"Углеводы: {sc} %")
            kcal = float(round(auto_kcal / 10) * 10)
            p_g, f_g, c_g = kcal * sp / 100 / 4, kcal * sf / 100 / 9, kcal * sc / 100 / 4

        st.divider()
        st.header("Коридоры")
        tol_kcal = st.slider("Калории, ±%", 2, 15, 6)
        tol_p = st.slider("Белки, ±г", 5, 50, 25)
        tol_f = st.slider("Жиры, ±г", 5, 40, 18)
        tol_c = st.slider("Углеводы, ±г", 10, 80, 45)

        with st.expander("Приёмы пищи"):
            sh_b = st.slider("Завтрак, %", 10, 40, 25)
            sh_l = st.slider("Обед, %", 20, 55, 45)
            sh_d = 100 - sh_b - sh_l
            st.caption(f"Ужин: {sh_d} %")
            meal_tol = st.slider("Отклонение приёма, ±%", 5, 30, 20)

        with st.expander("Ограничения модели"):
            min_meal = st.number_input("Мин. позиций в приёме", 1, 5, 2) # m[k] (минимум позиций в приеме...
            min_day = st.number_input("Мин. позиций за день", 3, 20, 8)  # m_day ...за день)
            min_dish = st.number_input("Мин. блюд в день", 1, 3, 1)     # блюда из module 2 в меню
            item_share = st.slider("Макс. доля одной позиции в приёме, %", 30, 90, 60)
            plant_share = st.slider("Растительная часть приёма, мин. %", 0, 40, 15)
            prot_share = st.slider("Белковая часть приёма, мин. %", 0, 50, 25)
            n_food = st.slider("Продуктов из кластера", 5, 20, 14)
            n_dish = st.slider("Блюд из кластера", 3, 15, 10)

    if sh_d < 0 or sh_d > 60:
        st.error("Доли приёмов пищи не сходятся: завтрак + обед > 100 %. Уменьши их.")
        st.stop()

    # 1.3. Параметры (входные данные модели, которые не меняются при решении)
    cfg = {
        "days": WEEK,                          # d (дни недели)
        "meals": ["Завтрак", "Обед", "Ужин"],
        "meal_shares": {"Завтрак": sh_b / 100, 
                        "Обед": sh_l / 100, 
                        "Ужин": sh_d / 100},
        "meal_tol": meal_tol / 100, # γ (допуск на калорийность приема)
        "targets": {"kcal": kcal, 
                    "protein": float(p_g),
                    "fat": float(f_g), 
                    "carbs": float(c_g)},
        "tolerances": {"kcal": kcal * tol_kcal / 100, 
                       "protein": float(tol_p),
                       "fat": float(tol_f), 
                       "carbs": float(tol_c)},
        "min_items_meal": int(min_meal), 
        "min_items_day": int(min_day),
        "min_dishes_day": int(min_dish),
        "item_share": item_share / 100,        # ρ (максимум доли одной позиции в приеме)
        "plant_min_share": plant_share / 100,  # π (минимум растительной части приема)
        "plant_clusters": (1, 2),              # кластеры для π
        "protein_min_share": prot_share / 100, # β (минимум белковой части приема)
        "protein_clusters": (0, 3),            # кластеры для β
        "clusters_required": [0, 1, 2, 3], # обязательные кластеры
        "junk_cluster": 4,  # кластер "ограничение"...
        "junk_share": 0.15, # ...и его доля
        "min_per_cluster": 1, # границы разнообразия...
        "max_per_cluster": 5, # ...по кластеру
        "portion_g": 300, 
        "y_min": 0.5, # y_min (границы числа...
        "y_max": 1.0, # y_max  ...порций блюда)
        "lambda_item": 0.01, # λ (штраф за лишнюю позицию)
        "weights": {"kcal": 1.0, 
                    "protein": 5.0, 
                    "fat": 3.0, 
                    "carbs": 2.0} # w[n] (веса нутриентов в цели)
    }

    if st.sidebar.button("Рассчитать меню на неделю", type="primary"):
        try:
            with st.spinner("Готовлю пул кандидатов и проверяю аллергены…"):
                foods, recipes = build_pool(n_food, n_dish, tuple(allergies), custom)
        except DataError as e:
            st.error(str(e))
            st.stop()
        with st.spinner(f"Решаю задачу MILP на {len(WEEK)} дней…"):
            plan, sname, logs, scales = solve_week(foods, recipes, cfg)

        if sname is None:
            st.error("Нет решателя. Добавь в `requirements.txt` пакеты `pyomo` и `highspy`.")
            st.stop()
        if plan is None:
            st.error("Решение не найдено. Расширь коридоры, уменьши минимальное "
                     "число позиций или сними часть запретов по аллергенам.")
            st.json([{"день": d, "допуски": f"x{s}" if s is not None else "без коридоров",
                      "статус": c} for d, log in logs for s, c in log])
            st.stop()

        st.session_state["plan"] = plan
        st.session_state["meta"] = {"solver": sname, "scales": scales,
                                    "targets": cfg["targets"], "meals": cfg["meals"],
                                    "shares": cfg["meal_shares"], "days": cfg["days"],
                                    "foods": len(foods), "recipes": len(recipes),
                                    "banned": list(allergies) + list(custom)}

    if "plan" not in st.session_state:
        st.info("Заполни анкету слева и нажми **Рассчитать меню на неделю**.")
        st.markdown("""
**Как это работает**

1. Продукты из `module 1` разложены на 5 кластеров (вариант A: логарифмы граммов + доли
   калорий из БЖУ), готовые блюда из `module 2` отнесены к тем же кластерам по ближайшему центроиду.
2. Выбранные аллергены вычищают пул: продукты проверяются по названию, блюда — по названию
   и по составу (`recipes_details*.csv`), так что модель физически не может их выбрать.
3. Из каждого кластера берутся самые типичные позиции — это пул кандидатов (сотня, а не 8000).
4. MILP решает, сколько граммов каждой позиции съесть в каждый приём пищи; задача решается
   по дням, а использованные блюда исключаются из следующих дней — неделя без повторов.
5. Ограничения: коридоры КБЖУ, размеры порций, минимум позиций, структура тарелки,
   разнообразие по кластерам. Цель — минимум отклонения от нормы.
        """)
        st.stop()

    plan = st.session_state["plan"]
    meta = st.session_state["meta"]
    targets, days = meta["targets"], meta["days"]
    details = load_details(DETAILS_CSVS)

    day_tot = plan.groupby("День")[["ккал", "Б", "Ж", "У"]].sum().reindex(days).fillna(0)
    avg = day_tot.mean()

    cols = st.columns(4)
    for col, label, fact, norm, unit in zip(
            cols,
            ["Калории", "Белки", "Жиры", "Углеводы"],
            [avg["ккал"], avg["Б"], avg["Ж"], avg["У"]],
            [targets["kcal"], targets["protein"], targets["fat"], targets["carbs"]],
            ["ккал", "г", "г", "г"]):
        col.metric(f"{label}, {unit} в день", f"{fact:.0f}", f"{fact - norm:+.0f} к норме")

    scale_txt = ", ".join(f"{d}: " + (f"x{s}" if s is not None else "без коридоров")
                          for d, s in zip(days, meta["scales"]))
    st.caption(f"решатель: {meta['solver']} · продуктов: {meta['foods']} · блюд: {meta['recipes']}"
               f" · допуски: {scale_txt}"
               + (f" · исключено: {', '.join(meta['banned'])}" if meta["banned"] else ""))

    tab1, tab2, tab3 = st.tabs(["Меню по дням", "Сводка за неделю", "О модели"])

    with tab1:
        day = st.selectbox("День недели", days)
        for meal in meta["meals"]:
            part = plan[(plan["День"] == day) & (plan["Приём"] == meal)]
            part = part.sort_values("ккал", ascending=False)
            norm = targets["kcal"] * meta["shares"][meal]
            st.subheader(f"{day} · {meal} — {part['ккал'].sum():.0f} ккал (норма {norm:.0f})")
            if part.empty:
                st.write("— пусто —")
            else:
                st.dataframe(part.drop(columns=["День", "Приём"]), hide_index=True)
                for _, row in part[part["Тип"] == "блюдо"].iterrows():
                    with st.expander(f"🍲 {row['Позиция']} — посмотреть рецепт"):
                        show_recipe(details, row["Позиция"])
        st.download_button("Скачать меню на неделю CSV",
                           plan.to_csv(index=False).encode("utf-8-sig"),
                           file_name="diet_plan_week.csv", mime="text/csv")

    with tab2:
        st.markdown("**КБЖУ по дням**")
        tbl = day_tot.round(1).copy()
        tbl["норма, ккал"] = targets["kcal"]
        tbl["Δ ккал"] = (tbl["ккал"] - targets["kcal"]).round(0)
        st.dataframe(tbl)
        st.bar_chart(day_tot[["ккал"]], height=260)

        st.markdown("**Повторяемость блюд за неделю**")
        dish = (plan[plan["Тип"] == "блюдо"].groupby("Позиция").size()
                .sort_values(ascending=False).to_frame("число включений"))
        st.dataframe(dish.head(10))

        st.markdown("**Вклад групп продуктов за неделю**")
        by_cluster = (plan.groupby("Группа")["ккал"].sum()
                      .sort_values(ascending=False).to_frame("ккал"))
        by_cluster["доля, %"] = (100 * by_cluster["ккал"] / by_cluster["ккал"].sum()).round(1)
        st.dataframe(by_cluster)

        if any(s is None for s in meta["scales"]):
            st.warning("На часть дней жёсткие коридоры сняты: КБЖУ только штрафуются в цели.")
        elif any(s != 1.0 for s in meta["scales"]):
            st.warning("На часть дней коридоры пришлось расширить — исходные слишком "
                       "узкие для этого пула.")

    with tab3:
        st.markdown(r"""
**Постановка задачи**

| Компонент | Содержание |
|---|---|
| Индексы | $i$ — продукт, $j$ — блюдо, $k$ — приём пищи, $d$ — день недели |
| Переменные | $x_{i,k}$ — граммы позиции $i$ в приём $k$; $z_{i,k}\in\{0,1\}$ — выбрана ли; $y_{j,k}$ — порции блюда |
| Цель | $\min \sum_n w_n \frac{dev_n}{T_n} + \lambda \sum z$ |
| Коридоры | $T_n \pm \Delta_n$ по калориям, белкам, жирам, углеводам — на каждый день |
| Порции | $min_i z_{i,k} \le x_{i,k} \le max_i z_{i,k}$, за день — не больше одной максимальной порции |
| Разнообразие | по кластеру от 1 до 5 позиций; кластер «смешанные/фастфуд» — не более 15 % калорий |
| Тарелка | растительная часть приёма ≥ 15 %, белковая ≥ 25 % калорий приёма |
| Аллергии | позиции с аллергеном в названии или в составе исключены из пула до решения задачи |

Неделя получается декомпозицией: модель решается для каждого дня отдельно, после дня
использованные блюда исключаются из пула следующих дней — поэтому блюда за неделю не повторяются,
а каждый день сбалансирован по КБЖУ. Все ограничения линейные, задача остаётся MILP
и решается HiGHS за секунды.

**Данные:** USDA FoodData Central (продукты, КБЖУ на 100 г), Allrecipes (блюда, КБЖУ на 100 г,
порция 300 г).
        """)


if __name__ == "__main__":
    main()
