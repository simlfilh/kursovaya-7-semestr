# Repository structure:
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

# File paths
HERE = Path(__file__).resolve().parent


def _find(name, required=True):
    for c in (HERE / "data" / name, HERE / name, Path(name)):
        if c.exists():
            return c
    if required:
        raise FileNotFoundError(f"file {name} not found (put it in the data folder next to app.py)")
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
    """File found but it is not the right CSV (broken header, wrong delimiter, LFS pointer)."""


def read_table(path, usecols, name, min_rows=50):
    size = path.stat().st_size / 1e6
    head = pd.read_csv(path, nrows=0)
    missing = [c for c in usecols if c not in head.columns]
    if missing:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            first = f.readline()[:140]
        raise DataError(
            f"**File `{name}` does not look like the expected one.**\n\n"
            f"- path: `{path}`\n"
            f"- size: {size:.2f} MB\n"
            f"- missing columns: `{', '.join(missing)}`\n"
            f"- actual columns: `{', '.join(map(str, list(head.columns)[:8]))}`\n"
            f"- first line: `{first}`\n\n"
            f"Most likely the file is corrupted (re-saved in Excel), uploaded as an LFS pointer, "
            f"or is a different file. Replace it with `recipes_with_macros.csv` from the `data` folder."
        )
    df = pd.read_csv(path, usecols=usecols, on_bad_lines="skip")
    if len(df) < min_rows:
        raise DataError(
            f"**File `{name}` was read but has almost no rows** ({len(df)}).\n\n"
            f"- path: `{path}`\n"
            f"- size: {size:.2f} MB\n\n"
            f"Probably a different delimiter (`;` instead of `,`) or the file is truncated."
        )
    return df


# Excel stores numbers with commas - convert such columns to float
def _num(df, cols):
    for c in cols:
        if c in df.columns and not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.to_numeric(
                df[c].astype(str).str.replace(",", ".", regex=False).str.strip(),
                errors="coerce")
    return df


@st.cache_data(show_spinner="Loading recipe descriptions…")
# Descriptions, ingredients and steps — read only when a recipe is shown
def load_details(paths):
    if not paths:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    return df.drop_duplicates("recipe_title").set_index("recipe_title")

# ingredients/directions columns are stored as a string representation of a list
def _as_list(value):
    try:
        v = ast.literal_eval(value)
        return v if isinstance(v, list) else [str(v)]
    except (ValueError, SyntaxError):
        return [str(value)]


def show_recipe(details, name):
    if details.empty or name not in details.index:
        st.info("No description loaded for this dish.")
        return
    rec = details.loc[name]
    sub = str(rec.get("subcategory", "") or "")
    kcal = float(rec.get("total_kcal", 0) or 0)
    st.caption(f"{sub} · {kcal:.0f} kcal total")

    desc = str(rec.get("description", "") or "").strip()
    if desc and desc.lower() != "nan":
        st.write(desc)

    st.markdown("**Ingredients**")
    for ing in _as_list(rec.get("ingredients", "")):
        st.markdown(f"- {ing}")

    st.markdown("**Directions**")
    for n, step in enumerate(_as_list(rec.get("directions", "")), 1):
        st.markdown(f"{n}. {step}")

NUT = ["kcal", "protein", "fat", "carbs"]  # list of nutrients
CLUSTER_COL = "cluster_A"
CLUSTER_NAMES = {0: "protein",
                 1: "vegetables/fruit",
                 2: "grains/bread",
                 3: "fats",
                 4: "mixed/fast food"}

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

WEEK = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# ALLERGENS
ALLERGENS = {
    "Milk and lactose": r"milk|cheese|butter|buttermilk|cream|yogurt|yoghurt|dairy|"
                        r"whey|curd|kefir|ghee|casein|lactose|mozzarella|parmesan|cheddar",
    "Gluten and wheat": r"wheat|flour|bread|pasta|noodle|barley|rye|couscous|semolina|"
                        r"bulgur|cracker|biscuit|pretzel|bagel|bun|cake|pancake|waffle|"
                        r"dough|tortilla|stuffing|breadcrumb",
    "Eggs": r"\begg\b|eggs|mayonnaise|omelet|omelette|meringue|frittata|quiche",
    "Nuts": r"\bnut\b|nuts|almond|cashew|walnut|pecan|pistachio|hazelnut|peanut|"
            r"macadamia|praline|marzipan",
    "Fish": r"fish|salmon|tuna|cod|trout|tilapia|halibut|sardine|anchov|mackerel|"
            r"pollock|herring|\bbass\b|catfish|haddock",
    "Seafood": r"shrimp|prawn|crab|lobster|shellfish|scallop|mussel|clam|oyster|"
               r"squid|octopus|crawfish",
    "Soy": r"soy|soya|tofu|edamame|tempeh|miso|soybean",
    "Sesame": r"sesame|tahini",
    "Mustard": r"mustard",
    "Celery": r"celery",
}

# Regex over selected allergens and custom words.
def allergen_pattern(allergens=(), custom=()):
    parts = [ALLERGENS[a] for a in allergens if a in ALLERGENS]
    for word in custom:
        w = str(word).strip().lower()
        if w:
            parts.append(r"\b" + re.escape(w) + r"\b")
    return "|".join(parts) if parts else None

# True where the text contains an allergen.
def hits(series, pattern):
    if not pattern:
        return pd.Series(False, index=series.index)
    return series.astype(str).str.contains(pattern, case=False, na=False, regex=True)


@st.cache_data(show_spinner="Checking allergens in dish ingredients…")
# Dish titles where the allergen appears in the title or ingredient list.
def banned_titles(paths=(), pattern=None):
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


# 1. DATA: CANDIDATE POOL

# 7 features of option A: log(grams) + shares of calories from protein/fat/carbs.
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

# n most typical items of a cluster, preferably from different categories.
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
# Foods (module 1, cluster_A) + dishes (module 2) → candidate tables.
def build_pool(n_food=14, n_dish=10, allergens=(), custom=()):  # number of foods (n_food=14), dishes (n_dish=10) per cluster
    # allergens/custom — selected allergens: matching items do not enter the pool
    pat = allergen_pattern(allergens, custom)

    fo = read_table(FOODS_CSV, ["fdc_id", "name", "category", "kcal", "protein", "fat", "carbs"], "foods.csv")
    cl = read_table(CLUSTER_CSV, ["fdc_id", CLUSTER_COL], "foods_clustered_ABC.csv")

    fo = _num(fo, ["kcal", "protein", "fat", "carbs"])
    cl = _num(cl, ["fdc_id", CLUSTER_COL])

    fo = fo.merge(cl, on="fdc_id", how="inner")
    fo[CLUSTER_COL] = fo[CLUSTER_COL].astype(int)

    bad = (fo["name"].str.contains("Alcoholic|" + DESSERT + "|" + BAD_WORDS, case=False, na=False)
           | (fo["kcal"] <= 0)
           | fo["category"].isin(SKIP_CAT)
           | (fo[NUT[1:]].sum(axis=1) <= 0))
    fo = fo[~bad].copy()
    fo = fo[~hits(fo["name"], pat)].copy()          # allergens in the food name
    if fo.empty:
        raise DataError("No food remained after the allergen filter. "
                        "Remove some of the exclusions.")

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
    # allergens: by dish title and by ingredients (ingredients from recipes_details*.csv)
    ban = set(banned_titles(tuple(str(p) for p in DETAILS_CSVS), pat))
    rc = rc[~hits(rc["recipe_title"], pat) & ~rc["recipe_title"].astype(str).isin(ban)].copy()
    if rc.empty:
        raise DataError("No dish remained after the allergen filter. "
                        "Remove some of the exclusions.")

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

# In this implementation the problem parameters are stored in the cfg dict and passed to build_model,
# where they become Pyomo model params: m.food_nutr, m.recipe_nutr, m.food_min, m.food_max.
# The objective is in m.obj, constraints are in m.nutr_lo/…/m.junk.

# 2. MILP MODEL
def build_model(foods, recipes, cfg, tol_scale=1.0):  # tol_scale=1.0 - corridor expansion factor σ
    import pyomo.environ as pyo

    # tol for calories is computed as a percentage of the target, while for macros it is set in grams directly,
    # so Δ[kcal] and Δ[protein] have a different nature even though the model uses them the same way.
    meals, targets, tol = cfg["meals"], cfg["targets"], cfg["tolerances"]  # ..., T[n] (target nutrient value), Δ[n] (allowed deviation)
    shares = cfg["meal_shares"]  # s[k] (meal share of calories)
    m = pyo.ConcreteModel()

    # 1.2. Sets and indices
    m.FOODS = pyo.Set(initialize=foods.index.tolist())                                           # I (foods)
    m.RECIPES = pyo.Set(initialize=recipes.index.tolist())                                       # J (ready dishes)
    m.MEALS = pyo.Set(initialize=meals)                                                          # K (meals)
    m.CLUSTERS = pyo.Set(initialize=sorted({int(x) for x in
                                            list(foods["cluster"]) + list(recipes["cluster"])}))  # C (food clusters)
    m.NUTRIENTS = pyo.Set(initialize=NUT)                                                        # N (nutrients: kcal/protein/fat/carbs)

    m.food_nutr = pyo.Param(m.FOODS, m.NUTRIENTS, initialize={
        (i, n): float(foods.at[i, n]) for i in m.FOODS for n in m.NUTRIENTS})                     # a[i, n] (nutrient n per 100 g of food i)
    m.food_min = pyo.Param(m.FOODS, initialize={i: float(foods.at[i, "min_g"]) for i in m.FOODS})  # l[i] (minimum food weight)
    m.food_max = pyo.Param(m.FOODS, initialize={i: float(foods.at[i, "max_g"]) for i in m.FOODS})  # u[i] (maximum food weight)

    # m.recipe_nutr is per serving, not per 100 g: values from recipes are already multiplied by portion_g / 100,
    # while m.food_nutr is per 100 g. That is why food grams are divided by 100 in the constraints,
    # but dish servings are not.
    m.recipe_nutr = pyo.Param(m.RECIPES, m.NUTRIENTS, initialize={
        (j, n): float(recipes.at[j, n]) * cfg["portion_g"] / 100.0
        for j in m.RECIPES for n in m.NUTRIENTS})                                                  # b[j, n] (nutrient n in one serving of dish j)
    m.recipe_compat = pyo.Param(m.RECIPES, m.MEALS, initialize={
        (j, k): int(recipes.at[j, "is_breakfast"] if k == "Breakfast"
                    else not recipes.at[j, "is_breakfast"])
        for j in m.RECIPES for k in m.MEALS})

    # 1.4. Variables (WHAT THE SOLVER WILL FIND)
    # grams of food i to eat at meal k
    m.x = pyo.Var(m.FOODS, m.MEALS, domain=pyo.NonNegativeReals)    # (grams) x[i, k]
    # whether food i is selected at meal k
    m.z = pyo.Var(m.FOODS, m.MEALS, domain=pyo.Binary)              # z[i, k]

    # servings of dish j to eat at meal k
    m.y = pyo.Var(m.RECIPES, m.MEALS, domain=pyo.NonNegativeReals)  # (servings) y[j, k]
    # whether dish j is selected at meal k
    m.w = pyo.Var(m.RECIPES, m.MEALS, domain=pyo.Binary)            # w[j, k]

    # deviation of the actual nutrient amount from the target
    m.dev = pyo.Var(m.NUTRIENTS, domain=pyo.NonNegativeReals)       # dev[n]

    y_min, y_max = cfg["y_min"], cfg["y_max"]

    # Why we need "continuous + binary" pairs: we want grams to be either zero or in a reasonable range.
    # Without z the model would put 0.3 g of each of 70 foods — formally the constraints are satisfied, but the menu is meaningless.
    # The construction l·z ≤ x ≤ u·z is called a semi-continuous variable:
    # at z = 0 the variable is forced to zero,
    # at z = 1 it lies in the allowed range.
    # This is exactly the reason the problem is integer.

    # 1.5. Constraints (№)

    # (1), (2) - Together they set the minimum portion (not 3 g of butter)
    # and the maximum one (not 500 g of meat), and also zero the variable
    # if the item is not selected.

    # (3), (4) - The same food cannot be "topped up" in two meals
    # beyond the daily maximum; a dish cannot repeat in two meals.

    # "Selected means within range" link (1)
    m.food_ub = pyo.Constraint(
        m.FOODS, m.MEALS, rule=lambda m, i, k: m.x[i, k] <= m.food_max[i] * m.z[i, k])  # l[i] * z ≤ x ≤ u[i] * z
    m.food_lb = pyo.Constraint(
        m.FOODS, m.MEALS, rule=lambda m, i, k: m.x[i, k] >= m.food_min[i] * m.z[i, k])  # l[i] * z ≤ x ≤ u[i] * z

    # No more than the maximum portion per day (3)
    m.food_day = pyo.Constraint(
        m.FOODS, rule=lambda m, i: sum(m.x[i, k] for k in m.MEALS) <= m.food_max[i])  # Σ_k x ≤ u[i]

    # "Selected means within range" link (2)
    m.dish_ub = pyo.Constraint(
        m.RECIPES, m.MEALS, rule=lambda m, j, k: m.y[j, k] <= y_max * m.w[j, k])  # y_min·w ≤ y ≤ y_max·w
    m.dish_lb = pyo.Constraint(
        m.RECIPES, m.MEALS, rule=lambda m, j, k: m.y[j, k] >= y_min * m.w[j, k])  # y_min·w ≤ y ≤ y_max·w

    # No more than the maximum portion per day (4)
    m.dish_day = pyo.Constraint(
        m.RECIPES, rule=lambda m, j: sum(m.y[j, k] for k in m.MEALS) <= y_max)  # Σ_k y ≤ y_max


    # Dish compatibility with a meal (5)
    # compat is a binary param: 1 if the dish fits the meal, otherwise 0.
    # Breakfast allows only "breakfast" dishes (by name and category),
    # lunch and dinner — only "non-breakfast" ones.
    # This removes soups for breakfast and pancakes for dinner from the model.
    m.dish_compat = pyo.Constraint(
        m.RECIPES, m.MEALS, rule=lambda m, j, k: m.y[j, k] <= y_max * m.recipe_compat[j, k])  # y[j, k] ≤ y_max · compat[j, k]

    # A dish cannot appear in two meals of the same day (otherwise 0.5 + 0.5 servings
    # look like a repeat of the dish in the menu)
    m.dish_once = pyo.Constraint(
        m.RECIPES, rule=lambda m, j: sum(m.w[j, k] for k in m.MEALS) <= 1)

    # Dishes already used on other days of the week: w[j, k] = 0
    banned_names = set(cfg.get("banned_dishes") or ())
    banned_j = [j for j in m.RECIPES if str(recipes.at[j, "name"]) in banned_names]
    if banned_j:
        m.dish_ban = pyo.Constraint(
            banned_j, m.MEALS, rule=lambda m, j, k: m.w[j, k] == 0)

    # Minimum dishes in the daily menu
    if cfg.get("min_dishes_day", 0) > 0:
        m.dish_min_day = pyo.Constraint(
            rule=lambda m: sum(m.w[j, k] for j in m.RECIPES for k in m.MEALS)
            >= cfg["min_dishes_day"])

    # Nutrient corridor (hard requirement) (6)
    # T[n] − Δ[n]·σ ≤ Σ_i a[i,n]·x[i,k]/100 + Σ_j b[j,n]·y[j,k] ≤ T[n] + Δ[n]·σ
    def total(m, n):
               # Σ_i a[i,n]·x[i,k]/100 and Σ_j b[j,n]·y[j,k]
        return sum(m.food_nutr[i, n] * m.x[i, k] / 100.0 for i in m.FOODS for k in m.MEALS) + \
               sum(m.recipe_nutr[j, n] * m.y[j, k] for j in m.RECIPES for k in m.MEALS)

    if tol_scale is not None:
        # T[n] − Δ[n]·σ ≤
        m.nutr_lo = pyo.Constraint(
            m.NUTRIENTS, rule=lambda m, n: total(m, n) >= targets[n] - tol[n] * tol_scale)
        # ≤ T[n] + Δ[n]·σ
        m.nutr_hi = pyo.Constraint(
            m.NUTRIENTS, rule=lambda m, n: total(m, n) <= targets[n] + tol[n] * tol_scale)

    # Deviation from the target (soft requirement) (7)
    # This is a linearization of the absolute value.
    # We cannot write dev[n] = |actual − T[n]| — the absolute value is nonlinear.
    # But two linear inequalities give dev[n] ≥ |actual − T[n]|,
    # and since dev appears in the objective with a positive weight and is minimized,
    # the solver always "presses" it to the exact absolute value.
    # This is the standard trick: the absolute value in the objective is replaced by two inequalities.
    m.dev_pos = pyo.Constraint(m.NUTRIENTS, rule=lambda m, n: total(m, n) - targets[n] <= m.dev[n])  # dev[n] ≥ Σ ... − T[n]
    m.dev_neg = pyo.Constraint(m.NUTRIENTS, rule=lambda m, n: targets[n] - total(m, n) <= m.dev[n])  # dev[n] ≥ T[n] − Σ ...

    def meal_kcal(m, k):
        return sum(m.food_nutr[i, "kcal"] * m.x[i, k] / 100.0 for i in m.FOODS) + \
               sum(m.recipe_nutr[j, "kcal"] * m.y[j, k] for j in m.RECIPES)

    # Meal energy structure (8)
    # Breakfast cannot be 800 kcal when the target is 475 — otherwise the model would dump everything into one meal.
    # T_kcal·s[k]·(1−γ) ≤ calories of meal k ≤ T_kcal·s[k]·(1+γ)
    m.meal_lo = pyo.Constraint(
        m.MEALS, rule=lambda m, k: meal_kcal(m, k)
        >= targets["kcal"] * shares[k] * (1 - cfg["meal_tol"]))  # T_kcal·s[k]·(1−γ) ≤ calories of meal k
    m.meal_hi = pyo.Constraint(
        m.MEALS, rule=lambda m, k: meal_kcal(m, k)
        <= targets["kcal"] * shares[k] * (1 + cfg["meal_tol"]))  # calories of meal k ≤ T_kcal·s[k]·(1+γ)

    # Limit on the size of a single item (9)
    # A single dish cannot take more than 60 % of a meal's calories.
    # Without this the model likes to put one fatty product and fill the rest with greens.
    # item calories ≤ ρ · T_kcal · s[k]
    m.item_cap_food = pyo.Constraint(
        m.FOODS, m.MEALS, rule=lambda m, i, k: m.food_nutr[i, "kcal"] * m.x[i, k] / 100.0
        <= cfg["item_share"] * targets["kcal"] * shares[k])
    m.item_cap_dish = pyo.Constraint(
        m.RECIPES, m.MEALS, rule=lambda m, j, k: m.recipe_nutr[j, "kcal"] * m.y[j, k]
        <= cfg["item_share"] * targets["kcal"] * shares[k])

    # Minimum items (variety) (10)
    # At least 2 items per meal and 8 per day.
    # This constraint is what makes a menu a "menu" rather than "three foods a day".
    m.min_per_meal = pyo.Constraint(
        m.MEALS, rule=lambda m, k: sum(m.z[i, k] for i in m.FOODS)
        + sum(m.w[j, k] for j in m.RECIPES) >= cfg["min_items_meal"])  # Σ_i z[i,k] + Σ_j w[j,k] ≥ m[k] (in each meal)
    m.min_per_day = pyo.Constraint(
        rule=lambda m: sum(m.z[i, k] for i in m.FOODS for k in m.MEALS)
        + sum(m.w[j, k] for j in m.RECIPES for k in m.MEALS) >= cfg["min_items_day"])  # ΣΣ ... ≥ m_day (per day)

    def cluster_kcal(m, k, clusters):
        return (sum(m.food_nutr[i, "kcal"] * m.x[i, k] / 100.0
                    for i in m.FOODS if int(foods.at[i, "cluster"]) in clusters)
                + sum(m.recipe_nutr[j, "kcal"] * m.y[j, k]
                      for j in m.RECIPES if int(recipes.at[j, "cluster"]) in clusters))

    # Plate structure (11)
    # Σ_{c∈{1,2}} — sum of calories only from foods of the "vegetables/fruit" and "grains/bread" clusters;
    # Σ_{c∈{0,3}} — from "protein" and "fat" ones.
    # This formalizes the healthy plate principle:
    # in each meal at least 15 % of calories from the plant part
    # and at least 25 % from the protein-fat part.
    m.plate_plant = pyo.Constraint(
        m.MEALS, rule=lambda m, k: cluster_kcal(m, k, cfg["plant_clusters"])
        >= cfg["plant_min_share"] * targets["kcal"] * shares[k])  # Σ_{c∈{1,2}} calories ≥ π · T_kcal · s[k] (vegetables and fruit)
    m.plate_prot = pyo.Constraint(
        m.MEALS, rule=lambda m, k: cluster_kcal(m, k, cfg["protein_clusters"])
        >= cfg["protein_min_share"] * targets["kcal"] * shares[k])  # Σ_{c∈{0,3}} calories ≥ β · T_kcal · s[k] (protein and fat)

    def in_cluster(m, c):
        fi = [i for i in m.FOODS if int(foods.at[i, "cluster"]) == c]
        rj = [j for j in m.RECIPES if int(recipes.at[j, "cluster"]) == c]
        return fi, rj

    # Variety across clusters (12-13)
    # 1 ≤ Σ_{c} (z + w) ≤ 5 for c ∈ {0,1,2,3}
    # Σ_{c=4} calories ≤ 0.15 · T_kcal
    # Each of the four "useful" clusters must appear in the daily diet at least once and at most five times.
    # Cluster 4 ("mixed/fast food") is capped at 15 % of daily calories — this is the "restricted items" mechanism.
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

    # share of "mixed"
    m.junk = pyo.Constraint(
        rule=lambda m: sum(m.food_nutr[i, "kcal"] * m.x[i, k] / 100.0
                           for i in junk_f for k in m.MEALS)
        + sum(m.recipe_nutr[j, "kcal"] * m.y[j, k] for j in junk_r for k in m.MEALS)
        <= cfg["junk_share"] * targets["kcal"])

    # Objective function
    # min  Σ_n w[n] · dev[n]/T[n]  +  λ · (Σ z + Σ w) ((1) + (2))
    # (1) Weighted relative deviation.
    # Dividing by T[n] puts all nutrients on a dimensionless scale:
    # 10 g of protein and 10 kcal are completely different magnitudes,
    # without normalization grams would "outweigh" calories hundreds of times.
    # Weights w = (1; 5; 3; 2) set priorities:
    # a deviation in protein is 5 times more expensive than in calories, in fat — 3 times, in carbs — 2 times.
    # This is a substantive preference: a protein shortfall is worse than excess calories.
    # (2) Penalty for the number of items.
    # λ = 0.01 is small compared to deviations:
    # it works as a tie-breaker — with equal deviation it chooses a menu with fewer items.
    # Without it the solver is indifferent to whether there are 8 items in the menu or 20.
    m.obj = pyo.Objective(
        expr=sum(cfg["weights"][n] * m.dev[n] / targets[n] for n in m.NUTRIENTS)
             + cfg["lambda_item"] * (sum(m.z[i, k] for i in m.FOODS for k in m.MEALS)
                                     + sum(m.w[j, k] for j in m.RECIPES for k in m.MEALS)),
        sense=pyo.minimize)
    return m

# Infeasibility handling. Returns (model, solver name, attempt log, tolerance scale used)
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
    # If the problem is infeasible with the given corridors
    # (e.g., at least 8 items with tight corridors),
    # the code does not crash but walks a "ladder"
    for scale in (1.0, 1.5, 2.5, None):
        # That is, it first tries the original corridors, then widens them 1.5x and 2.5x,
        # and on the last step drops hard corridors entirely, leaving only the penalty in the objective.
        # This is the classic idea of elastic programming: a hard constraint is replaced by a penalty for violating it.
        # The user is shown with what factor the problem was solved.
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
                             CLUSTER_NAMES.get(int(foods.at[i, "cluster"]), "?"), "food",
                             round(g), round(g * foods.at[i, "kcal"] / 100, 1),
                             round(g * foods.at[i, "protein"] / 100, 1),
                             round(g * foods.at[i, "fat"] / 100, 1),
                             round(g * foods.at[i, "carbs"] / 100, 1)])
        for j in model.RECIPES:
            p = pyo.value(model.y[j, k])
            if p and p > 0.01:
                grams = p * cfg["portion_g"]
                rows.append([day, k, recipes.at[j, "name"], int(recipes.at[j, "cluster"]),
                             CLUSTER_NAMES.get(int(recipes.at[j, "cluster"]), "?"), "dish",
                             round(grams), round(grams * recipes.at[j, "kcal"] / 100, 1),
                             round(grams * recipes.at[j, "protein"] / 100, 1),
                             round(grams * recipes.at[j, "fat"] / 100, 1),
                             round(grams * recipes.at[j, "carbs"] / 100, 1)])
    return pd.DataFrame(rows, columns=["Day", "Meal", "Item", "Cluster", "Group", "Type",
                                       "Grams", "kcal", "Protein", "Fat", "Carbs"])


def solve_week(foods, recipes, cfg):
    """Weekly menu: MILP is solved sequentially day by day.

    Each day is a separate build_model problem with the same constraints,
    so every day of the week is balanced on its own. Dishes already used
    on other days are banned via cfg["banned_dishes"] (w = 0),
    so the menu does not repeat. If a day cannot be solved with the ban, the window
    is narrowed: first all dishes of the week are banned, then only dishes of the
    last two days, then of the previous one. A repeat is possible only as a last resort
    and never back-to-back.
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
        used_by_day.append(set(frame.loc[frame["Type"] == "dish", "Item"].astype(str)))
        scales.append(scale)

    return pd.concat(frames, ignore_index=True), sname_last, logs, scales


# 3. PAGE
def main():
    st.set_page_config(page_title="Weekly diet · MILP", page_icon="🥗", layout="wide")

    st.title("🥗 Weekly diet — MILP optimization")
    st.caption("Profile and allergies → candidate pool → MILP for each day of the week "
               "→ menu by meal")

    if DATA_ERR:
        st.error("Data files not found. Put them in the `data` folder next to `app.py`:\n"
                 "`foods.csv`, `foods_clustered_ABC.csv`, `recipes_with_macros.csv`.\n\n"
                 + DATA_ERR)
        st.stop()

    with st.sidebar:
        st.header("Person")
        c1, c2 = st.columns(2)
        sex = c1.selectbox("Sex", ["F", "M"])
        age = c2.number_input("Age", 14, 90, 22)
        height = c1.number_input("Height, cm", 120, 220, 168)
        weight = c2.number_input("Weight, kg", 35, 200, 60)
        activity = st.select_slider(
            "Activity", options=[1.2, 1.375, 1.55, 1.725], value=1.375,
            format_func=lambda x: {1.2: "sedentary", 1.375: "light",
                                   1.55: "moderate", 1.725: "high"}[x])
        goal = st.select_slider(
            "Goal", options=[-0.15, 0.0, 0.10], value=0.0,
            format_func=lambda x: {-0.15: "lose weight", 0.0: "maintain",
                                   0.10: "gain"}[x])

        bmr = (10 * weight + 6.25 * height - 5 * age + (5 if sex == "M" else -161))
        auto_kcal = bmr * activity * (1 + goal)

        st.divider()
        st.header("Allergies and exclusions")
        allergies = st.multiselect(
            "Allergens",
            options=list(ALLERGENS),
            default=[],
            help="Foods and dishes that contain the allergen in the name or in the ingredients "
                 "do not enter the model.")
        custom_text = st.text_input("Custom exclusions, comma-separated",
                                    placeholder="e.g.: mushroom, pork, shrimp")
        custom = tuple(w.strip().lower() for w in custom_text.split(",") if w.strip())
        if allergies or custom:
            st.caption("Excluded: " + ", ".join(list(allergies) + list(custom)))

        st.divider()
        st.header("Targets")
        manual = st.checkbox("Set manually", value=False)
        if manual:
            kcal = st.number_input("Calories, kcal", 1200.0, 4000.0,
                                   float(round(auto_kcal / 50) * 50))
            p_g = st.number_input("Protein, g", 40.0, 300.0, 120.0)
            f_g = st.number_input("Fat, g", 20.0, 200.0, 70.0)
            c_g = st.number_input("Carbs, g", 50.0, 600.0, 250.0)
        else:
            st.metric("Estimated target", f"{auto_kcal:.0f} kcal")
            sp = st.slider("Protein share, %", 10, 35, 20)
            sf = st.slider("Fat share, %", 15, 45, 30)
            sc = 100 - sp - sf
            st.caption(f"Carbs: {sc} %")
            kcal = float(round(auto_kcal / 10) * 10)
            p_g, f_g, c_g = kcal * sp / 100 / 4, kcal * sf / 100 / 9, kcal * sc / 100 / 4

        st.divider()
        st.header("Tolerance corridors")
        tol_kcal = st.slider("Calories, ±%", 2, 15, 6)
        tol_p = st.slider("Protein, ±g", 5, 50, 25)
        tol_f = st.slider("Fat, ±g", 5, 40, 18)
        tol_c = st.slider("Carbs, ±g", 10, 80, 45)

        with st.expander("Meals"):
            sh_b = st.slider("Breakfast, %", 10, 40, 25)
            sh_l = st.slider("Lunch, %", 20, 55, 45)
            sh_d = 100 - sh_b - sh_l
            st.caption(f"Dinner: {sh_d} %")
            meal_tol = st.slider("Meal deviation, ±%", 5, 30, 20)

        with st.expander("Model constraints"):
            min_meal = st.number_input("Min items per meal", 1, 5, 2)  # m[k] (minimum items per meal...
            min_day = st.number_input("Min items per day", 3, 20, 8)   # m_day ...per day)
            min_dish = st.number_input("Min dishes per day", 1, 3, 1)  # dishes from module 2 in the menu
            item_share = st.slider("Max share of one item in a meal, %", 30, 90, 60)
            plant_share = st.slider("Plant portion of meal, min %", 0, 40, 15)
            prot_share = st.slider("Protein portion of meal, min %", 0, 50, 25)
            n_food = st.slider("Foods per cluster", 5, 20, 14)
            n_dish = st.slider("Dishes per cluster", 3, 15, 10)

    if sh_d < 0 or sh_d > 60:
        st.error("Meal shares do not add up: breakfast + lunch > 100 %. Reduce them.")
        st.stop()

    # 1.3. Parameters (model inputs that do not change during solving)
    cfg = {
        "days": WEEK,                          # d (days of the week)
        "meals": ["Breakfast", "Lunch", "Dinner"],
        "meal_shares": {"Breakfast": sh_b / 100,
                        "Lunch": sh_l / 100,
                        "Dinner": sh_d / 100},
        "meal_tol": meal_tol / 100,  # γ (allowed deviation of meal calories)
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
        "item_share": item_share / 100,        # ρ (max share of one item in a meal)
        "plant_min_share": plant_share / 100,  # π (min plant portion of a meal)
        "plant_clusters": (1, 2),              # clusters for π
        "protein_min_share": prot_share / 100, # β (min protein portion of a meal)
        "protein_clusters": (0, 3),            # clusters for β
        "clusters_required": [0, 1, 2, 3],     # required clusters
        "junk_cluster": 4,                     # "restricted" cluster...
        "junk_share": 0.15,                    # ...and its share
        "min_per_cluster": 1,                  # variety bounds...
        "max_per_cluster": 5,                  # ...per cluster
        "portion_g": 300,
        "y_min": 0.5,                          # y_min (bounds on the number...
        "y_max": 1.0,                          # y_max ...of dish servings)
        "lambda_item": 0.01,                   # λ (penalty for an extra item)
        "weights": {"kcal": 1.0,
                    "protein": 5.0,
                    "fat": 3.0,
                    "carbs": 2.0}              # w[n] (nutrient weights in the objective)
    }

    if st.sidebar.button("Build weekly menu", type="primary"):
        try:
            with st.spinner("Building the candidate pool and checking allergens…"):
                foods, recipes = build_pool(n_food, n_dish, tuple(allergies), custom)
        except DataError as e:
            st.error(str(e))
            st.stop()
        with st.spinner(f"Solving MILP for {len(WEEK)} days…"):
            plan, sname, logs, scales = solve_week(foods, recipes, cfg)

        if sname is None:
            st.error("No solver available. Add `pyomo` and `highspy` to `requirements.txt`.")
            st.stop()
        if plan is None:
            st.error("No solution found. Widen the corridors, lower the minimum "
                     "number of items, or remove some allergen exclusions.")
            st.json([{"day": d, "tolerances": f"x{s}" if s is not None else "no corridors",
                      "status": c} for d, log in logs for s, c in log])
            st.stop()

        st.session_state["plan"] = plan
        st.session_state["meta"] = {"solver": sname, "scales": scales,
                                    "targets": cfg["targets"], "meals": cfg["meals"],
                                    "shares": cfg["meal_shares"], "days": cfg["days"],
                                    "foods": len(foods), "recipes": len(recipes),
                                    "banned": list(allergies) + list(custom)}

    if "plan" not in st.session_state:
        st.info("Fill in the form on the left and click **Build weekly menu**.")
        st.markdown("""
**How it works**

1. Foods from `module 1` are split into 5 clusters (option A: log grams + shares of calories from
   protein/fat/carbs), ready dishes from `module 2` are assigned to the same clusters by the nearest centroid.
2. Selected allergens clean the pool: foods are checked by name, dishes — by name
   and ingredients (`recipes_details*.csv`), so the model physically cannot choose them.
3. The most typical items are taken from each cluster — this is the candidate pool (a hundred, not 8000).
4. MILP decides how many grams of each item to eat at each meal; the problem is solved
   day by day, and used dishes are excluded from the following days — a week without repeats.
5. Constraints: macro corridors, portion sizes, minimum number of items, plate structure,
   variety across clusters. Objective — minimum deviation from the target.
        """)
        st.stop()

    plan = st.session_state["plan"]
    meta = st.session_state["meta"]
    targets, days = meta["targets"], meta["days"]
    details = load_details(DETAILS_CSVS)

    day_tot = plan.groupby("Day")[["kcal", "Protein", "Fat", "Carbs"]].sum().reindex(days).fillna(0)
    avg = day_tot.mean()

    cols = st.columns(4)
    for col, label, fact, norm, unit in zip(
            cols,
            ["Calories", "Protein", "Fat", "Carbs"],
            [avg["kcal"], avg["Protein"], avg["Fat"], avg["Carbs"]],
            [targets["kcal"], targets["protein"], targets["fat"], targets["carbs"]],
            ["kcal", "g", "g", "g"]):
        col.metric(f"{label}, {unit} per day", f"{fact:.0f}", f"{fact - norm:+.0f} vs target")

    scale_txt = ", ".join(f"{d}: " + (f"x{s}" if s is not None else "no corridors")
                          for d, s in zip(days, meta["scales"]))
    st.caption(f"solver: {meta['solver']} · foods: {meta['foods']} · dishes: {meta['recipes']}"
               f" · tolerances: {scale_txt}"
               + (f" · excluded: {', '.join(meta['banned'])}" if meta["banned"] else ""))

    tab1, tab2, tab3 = st.tabs(["Menu by day", "Weekly summary", "About the model"])

    with tab1:
        day = st.selectbox("Day of week", days)
        for meal in meta["meals"]:
            part = plan[(plan["Day"] == day) & (plan["Meal"] == meal)]
            part = part.sort_values("kcal", ascending=False)
            norm = targets["kcal"] * meta["shares"][meal]
            st.subheader(f"{day} · {meal} — {part['kcal'].sum():.0f} kcal (target {norm:.0f})")
            if part.empty:
                st.write("— empty —")
            else:
                st.dataframe(part.drop(columns=["Day", "Meal"]), hide_index=True)
                for _, row in part[part["Type"] == "dish"].iterrows():
                    with st.expander(f"🍲 {row['Item']} — view recipe"):
                        show_recipe(details, row["Item"])
        st.download_button("Download weekly menu CSV",
                           plan.to_csv(index=False).encode("utf-8-sig"),
                           file_name="diet_plan_week.csv", mime="text/csv")

    with tab2:
        st.markdown("**Macros by day**")
        tbl = day_tot.round(1).copy()
        tbl["target, kcal"] = targets["kcal"]
        tbl["Δ kcal"] = (tbl["kcal"] - targets["kcal"]).round(0)
        st.dataframe(tbl)
        st.bar_chart(day_tot[["kcal"]], height=260)

        st.markdown("**Dish repetition over the week**")
        dish = (plan[plan["Type"] == "dish"].groupby("Item").size()
                .sort_values(ascending=False).to_frame("times included"))
        st.dataframe(dish.head(10))

        st.markdown("**Contribution by food group over the week**")
        by_cluster = (plan.groupby("Group")["kcal"].sum()
                      .sort_values(ascending=False).to_frame("kcal"))
        by_cluster["share, %"] = (100 * by_cluster["kcal"] / by_cluster["kcal"].sum()).round(1)
        st.dataframe(by_cluster)

        if any(s is None for s in meta["scales"]):
            st.warning("Hard corridors were dropped on some days: macros are only penalized in the objective.")
        elif any(s != 1.0 for s in meta["scales"]):
            st.warning("Corridors had to be widened on some days — the original ones were too "
                       "tight for this pool.")

    with tab3:
        st.markdown(r"""
**Problem statement**

| Component | Content |
|---|---|
| Indices | $i$ — food, $j$ — dish, $k$ — meal, $d$ — day of week |
| Variables | $x_{i,k}$ — grams of item $i$ in meal $k$; $z_{i,k}\in\{0,1\}$ — whether it is selected; $y_{j,k}$ — servings of dish |
| Objective | $\min \sum_n w_n \frac{dev_n}{T_n} + \lambda \sum z$ |
| Corridors | $T_n \pm \Delta_n$ for calories, protein, fat, carbs — per day |
| Portions | $min_i z_{i,k} \le x_{i,k} \le max_i z_{i,k}$, at most one maximum portion per day |
| Variety | 1 to 5 items per cluster; the "mixed/fast food" cluster — at most 15 % of calories |
| Plate | plant portion of a meal ≥ 15 %, protein portion ≥ 25 % of meal calories |
| Allergies | items with an allergen in the name or ingredients are excluded from the pool before solving |

The week is obtained by decomposition: the model is solved for each day separately; after the day,
used dishes are excluded from the pool of the following days — so dishes do not repeat during the week,
and each day is balanced in macros. All constraints are linear, the problem remains MILP
and is solved by HiGHS in seconds.

**Data:** USDA FoodData Central (foods, macros per 100 g), Allrecipes (dishes, macros per 100 g,
300 g portion).
        """)


if __name__ == "__main__":
    main()
