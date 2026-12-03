# -*- coding: utf-8 -*-
"""
Streamlit page "Daily diet" — MILP nutrition optimization.

Repository structure:
    app.py
    requirements.txt
    data/foods.csv
    data/foods_clustered_ABC.csv
    data/recipes_with_macros.csv

Run locally:   streamlit run app.py
"""
from pathlib import Path
import ast

import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# 0. PATHS
# ============================================================
HERE = Path(__file__).resolve().parent


def _find(name, required=True):
    for c in (HERE / "data" / name, HERE / name, Path(name)):
        if c.exists():
            return c
    if required:
        raise FileNotFoundError(f"missing file {name} (put it in the data folder next to app.py)")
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
    """All files matching the pattern — recipe details come in two parts."""
    out = []
    for base in (HERE / "data", HERE):
        if base.exists():
            out += sorted(base.glob(pattern))
    return out


DETAILS_CSVS = _find_all("recipes_details*.csv")


class DataError(Exception):
    """The file exists but it is not the right CSV (broken header, different delimiter, LFS pointer)."""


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
            f"Most likely the file is corrupted (re-saved in Excel), was uploaded as an LFS pointer, "
            f"or it is a different file. Replace it with `recipes_with_macros.csv` from the `data` folder."
        )
    df = pd.read_csv(path, usecols=usecols, on_bad_lines="skip")
    if len(df) < min_rows:
        raise DataError(
            f"**File `{name}` was read, but it has almost no rows** ({len(df)}).\n\n"
            f"- path: `{path}`\n"
            f"- size: {size:.2f} MB\n\n"
            f"Probably a different delimiter (`;` instead of `,`) or the file is truncated."
        )
    return df


def _num(df, cols):
    """Excel saves numbers with a comma — convert such columns to float."""
    for c in cols:
        if c in df.columns and not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.to_numeric(
                df[c].astype(str).str.replace(",", ".", regex=False).str.strip(),
                errors="coerce")
    return df


@st.cache_data(show_spinner="Loading recipe descriptions…")
def load_details(paths):
    """Descriptions, ingredients and steps — read only when a recipe is shown."""
    if not paths:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    return df.drop_duplicates("recipe_title").set_index("recipe_title")


def _as_list(value):
    """The ingredients/directions columns are stored as a string representation of a list."""
    try:
        v = ast.literal_eval(value)
        return v if isinstance(v, list) else [str(v)]
    except (ValueError, SyntaxError):
        return [str(value)]


def show_recipe(details, name):
    if details.empty or name not in details.index:
        st.info("No description has been loaded for this dish.")
        return
    rec = details.loc[name]
    sub = str(rec.get("subcategory", "") or "")
    kcal = float(rec.get("total_kcal", 0) or 0)
    st.caption(f"{sub} · {kcal:.0f} kcal for the whole dish")

    desc = str(rec.get("description", "") or "").strip()
    if desc and desc.lower() != "nan":
        st.write(desc)

    st.markdown("**Ingredients**")
    for ing in _as_list(rec.get("ingredients", "")):
        st.markdown(f"- {ing}")

    st.markdown("**Method**")
    for n, step in enumerate(_as_list(rec.get("directions", "")), 1):
        st.markdown(f"{n}. {step}")

NUT = ["kcal", "protein", "fat", "carbs"]
CLUSTER_COL = "cluster_A"
CLUSTER_NAMES = {0: "protein", 1: "vegetables/fruit", 2: "grains/bread",
                 3: "fats", 4: "mixed/fast food"}

SKIP_CAT = {"Restaurant Foods", "Fast Foods", "Sweets", "Snacks", "Baby Foods",
            "American Indian/Alaska Native Foods", "Spices and Herbs", "Beverages"}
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

CAPS = {"Fats and Oils": (5, 30), "Vegetables and Vegetable Products": (50, 400),
        "Fruits and Fruit Juices": (50, 400),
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
# 1. DATA: CANDIDATE POOL
# ============================================================
def _feat7(g, params=None):
    """7 features of variant A: log(grams) + calorie shares from protein/fat/carbs."""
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
    """The n most typical items of a cluster, from different categories when possible."""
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
def build_pool(n_food=14, n_dish=10):
    """Foods (module 1, cluster_A) + dishes (module 2) → candidate tables."""
    fo = read_table(FOODS_CSV,
                    ["fdc_id", "name", "category", "kcal", "protein", "fat", "carbs"],
                    "foods.csv")
    cl = read_table(CLUSTER_CSV, ["fdc_id", CLUSTER_COL], "foods_clustered_ABC.csv")
    fo = _num(fo, ["kcal", "protein", "fat", "carbs"])
    cl = _num(cl, ["fdc_id", CLUSTER_COL])
    fo = fo.merge(cl, on="fdc_id", how="inner")
    fo[CLUSTER_COL] = fo[CLUSTER_COL].astype(int)

    bad = (fo["name"].str.contains("Alcoholic|" + DESSERT + "|" + BAD_WORDS,
                                   case=False, na=False)
           | (fo["kcal"] <= 0) | fo["category"].isin(SKIP_CAT)
           | (fo[NUT[1:]].sum(axis=1) <= 0))
    fo = fo[~bad].copy()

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


# ============================================================
# 2. MILP MODEL
# ============================================================
def build_model(foods, recipes, cfg, tol_scale=1.0):
    import pyomo.environ as pyo

    meals, targets, tol = cfg["meals"], cfg["targets"], cfg["tolerances"]
    shares = cfg["meal_shares"]
    m = pyo.ConcreteModel()

    m.FOODS = pyo.Set(initialize=foods.index.tolist())
    m.RECIPES = pyo.Set(initialize=recipes.index.tolist())
    m.MEALS = pyo.Set(initialize=meals)
    m.CLUSTERS = pyo.Set(initialize=sorted({int(x) for x in
                                            list(foods["cluster"]) + list(recipes["cluster"])}))
    m.NUTRIENTS = pyo.Set(initialize=NUT)

    m.food_nutr = pyo.Param(m.FOODS, m.NUTRIENTS, initialize={
        (i, n): float(foods.at[i, n]) for i in m.FOODS for n in m.NUTRIENTS})
    m.food_min = pyo.Param(m.FOODS, initialize={i: float(foods.at[i, "min_g"]) for i in m.FOODS})
    m.food_max = pyo.Param(m.FOODS, initialize={i: float(foods.at[i, "max_g"]) for i in m.FOODS})
    m.recipe_nutr = pyo.Param(m.RECIPES, m.NUTRIENTS, initialize={
        (j, n): float(recipes.at[j, n]) * cfg["portion_g"] / 100.0
        for j in m.RECIPES for n in m.NUTRIENTS})
    m.recipe_compat = pyo.Param(m.RECIPES, m.MEALS, initialize={
        (j, k): int(recipes.at[j, "is_breakfast"] if k == "Breakfast"
                    else not recipes.at[j, "is_breakfast"])
        for j in m.RECIPES for k in m.MEALS})

    m.x = pyo.Var(m.FOODS, m.MEALS, domain=pyo.NonNegativeReals)   # grams
    m.y = pyo.Var(m.RECIPES, m.MEALS, domain=pyo.NonNegativeReals)  # portions
    m.z = pyo.Var(m.FOODS, m.MEALS, domain=pyo.Binary)
    m.w = pyo.Var(m.RECIPES, m.MEALS, domain=pyo.Binary)
    m.dev = pyo.Var(m.NUTRIENTS, domain=pyo.NonNegativeReals)

    y_min, y_max = cfg["y_min"], cfg["y_max"]
    m.food_ub = pyo.Constraint(
        m.FOODS, m.MEALS, rule=lambda m, i, k: m.x[i, k] <= m.food_max[i] * m.z[i, k])
    m.food_lb = pyo.Constraint(
        m.FOODS, m.MEALS, rule=lambda m, i, k: m.x[i, k] >= m.food_min[i] * m.z[i, k])
    m.food_day = pyo.Constraint(
        m.FOODS, rule=lambda m, i: sum(m.x[i, k] for k in m.MEALS) <= m.food_max[i])
    m.dish_ub = pyo.Constraint(
        m.RECIPES, m.MEALS, rule=lambda m, j, k: m.y[j, k] <= y_max * m.w[j, k])
    m.dish_lb = pyo.Constraint(
        m.RECIPES, m.MEALS, rule=lambda m, j, k: m.y[j, k] >= y_min * m.w[j, k])
    m.dish_day = pyo.Constraint(
        m.RECIPES, rule=lambda m, j: sum(m.y[j, k] for k in m.MEALS) <= y_max)
    m.dish_compat = pyo.Constraint(
        m.RECIPES, m.MEALS, rule=lambda m, j, k: m.y[j, k] <= y_max * m.recipe_compat[j, k])

    def total(m, n):
        return sum(m.food_nutr[i, n] * m.x[i, k] / 100.0 for i in m.FOODS for k in m.MEALS) + \
               sum(m.recipe_nutr[j, n] * m.y[j, k] for j in m.RECIPES for k in m.MEALS)

    if tol_scale is not None:
        m.nutr_lo = pyo.Constraint(
            m.NUTRIENTS, rule=lambda m, n: total(m, n) >= targets[n] - tol[n] * tol_scale)
        m.nutr_hi = pyo.Constraint(
            m.NUTRIENTS, rule=lambda m, n: total(m, n) <= targets[n] + tol[n] * tol_scale)

    m.dev_pos = pyo.Constraint(m.NUTRIENTS, rule=lambda m, n: total(m, n) - targets[n] <= m.dev[n])
    m.dev_neg = pyo.Constraint(m.NUTRIENTS, rule=lambda m, n: targets[n] - total(m, n) <= m.dev[n])

    def meal_kcal(m, k):
        return sum(m.food_nutr[i, "kcal"] * m.x[i, k] / 100.0 for i in m.FOODS) + \
               sum(m.recipe_nutr[j, "kcal"] * m.y[j, k] for j in m.RECIPES)

    m.meal_lo = pyo.Constraint(
        m.MEALS, rule=lambda m, k: meal_kcal(m, k)
        >= targets["kcal"] * shares[k] * (1 - cfg["meal_tol"]))
    m.meal_hi = pyo.Constraint(
        m.MEALS, rule=lambda m, k: meal_kcal(m, k)
        <= targets["kcal"] * shares[k] * (1 + cfg["meal_tol"]))

    m.item_cap_food = pyo.Constraint(
        m.FOODS, m.MEALS, rule=lambda m, i, k: m.food_nutr[i, "kcal"] * m.x[i, k] / 100.0
        <= cfg["item_share"] * targets["kcal"] * shares[k])
    m.item_cap_dish = pyo.Constraint(
        m.RECIPES, m.MEALS, rule=lambda m, j, k: m.recipe_nutr[j, "kcal"] * m.y[j, k]
        <= cfg["item_share"] * targets["kcal"] * shares[k])

    m.min_per_meal = pyo.Constraint(
        m.MEALS, rule=lambda m, k: sum(m.z[i, k] for i in m.FOODS)
        + sum(m.w[j, k] for j in m.RECIPES) >= cfg["min_items_meal"])
    m.min_per_day = pyo.Constraint(
        rule=lambda m: sum(m.z[i, k] for i in m.FOODS for k in m.MEALS)
        + sum(m.w[j, k] for j in m.RECIPES for k in m.MEALS) >= cfg["min_items_day"])

    def cluster_kcal(m, k, clusters):
        return (sum(m.food_nutr[i, "kcal"] * m.x[i, k] / 100.0
                    for i in m.FOODS if int(foods.at[i, "cluster"]) in clusters)
                + sum(m.recipe_nutr[j, "kcal"] * m.y[j, k]
                      for j in m.RECIPES if int(recipes.at[j, "cluster"]) in clusters))

    m.plate_plant = pyo.Constraint(
        m.MEALS, rule=lambda m, k: cluster_kcal(m, k, cfg["plant_clusters"])
        >= cfg["plant_min_share"] * targets["kcal"] * shares[k])
    m.plate_prot = pyo.Constraint(
        m.MEALS, rule=lambda m, k: cluster_kcal(m, k, cfg["protein_clusters"])
        >= cfg["protein_min_share"] * targets["kcal"] * shares[k])

    def in_cluster(m, c):
        fi = [i for i in m.FOODS if int(foods.at[i, "cluster"]) == c]
        rj = [j for j in m.RECIPES if int(recipes.at[j, "cluster"]) == c]
        return fi, rj

    def div_lo(m, c):
        if c not in cfg["clusters_required"]:
            return pyo.Constraint.Skip
        fi, rj = in_cluster(m, c)
        return sum(m.z[i, k] for i in fi for k in m.MEALS) + \
               sum(m.w[j, k] for j in rj for k in m.MEALS) >= cfg["min_per_cluster"]

    def div_hi(m, c):
        fi, rj = in_cluster(m, c)
        return sum(m.z[i, k] for i in fi for k in m.MEALS) + \
               sum(m.w[j, k] for j in rj for k in m.MEALS) <= cfg["max_per_cluster"]

    m.div_lo = pyo.Constraint(m.CLUSTERS, rule=div_lo)
    m.div_hi = pyo.Constraint(m.CLUSTERS, rule=div_hi)

    junk_f = [i for i in m.FOODS if int(foods.at[i, "cluster"]) == cfg["junk_cluster"]]
    junk_r = [j for j in m.RECIPES if int(recipes.at[j, "cluster"]) == cfg["junk_cluster"]]
    m.junk = pyo.Constraint(
        rule=lambda m: sum(m.food_nutr[i, "kcal"] * m.x[i, k] / 100.0
                           for i in junk_f for k in m.MEALS)
        + sum(m.recipe_nutr[j, "kcal"] * m.y[j, k] for j in junk_r for k in m.MEALS)
        <= cfg["junk_share"] * targets["kcal"])

    m.obj = pyo.Objective(
        expr=sum(cfg["weights"][n] * m.dev[n] / targets[n] for n in m.NUTRIENTS)
             + cfg["lambda_item"] * (sum(m.z[i, k] for i in m.FOODS for k in m.MEALS)
                                     + sum(m.w[j, k] for j in m.RECIPES for k in m.MEALS)),
        sense=pyo.minimize)
    return m


def solve_diet(foods, recipes, cfg):
    """Returns (model, solver name, attempt log, tolerance scale used)."""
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
    for scale in (1.0, 1.5, 2.5, None):
        model = build_model(foods, recipes, cfg, tol_scale=scale)
        res = solver.solve(model, tee=False)
        cond = str(res.solver.termination_condition)
        log.append((scale, cond))
        if cond == "optimal":
            return model, sname, log, scale
    return None, sname, log, None


def plan_frame(foods, recipes, model, cfg):
    import pyomo.environ as pyo
    rows = []
    for k in cfg["meals"]:
        for i in model.FOODS:
            g = pyo.value(model.x[i, k])
            if g and g > 0.5:
                rows.append([k, foods.at[i, "name"], int(foods.at[i, "cluster"]),
                             CLUSTER_NAMES.get(int(foods.at[i, "cluster"]), "?"), "food",
                             round(g), round(g * foods.at[i, "kcal"] / 100, 1),
                             round(g * foods.at[i, "protein"] / 100, 1),
                             round(g * foods.at[i, "fat"] / 100, 1),
                             round(g * foods.at[i, "carbs"] / 100, 1)])
        for j in model.RECIPES:
            p = pyo.value(model.y[j, k])
            if p and p > 0.01:
                grams = p * cfg["portion_g"]
                rows.append([k, recipes.at[j, "name"], int(recipes.at[j, "cluster"]),
                             CLUSTER_NAMES.get(int(recipes.at[j, "cluster"]), "?"), "dish",
                             round(grams), round(grams * recipes.at[j, "kcal"] / 100, 1),
                             round(grams * recipes.at[j, "protein"] / 100, 1),
                             round(grams * recipes.at[j, "fat"] / 100, 1),
                             round(grams * recipes.at[j, "carbs"] / 100, 1)])
    return pd.DataFrame(rows, columns=["Meal", "Item", "Cluster", "Group", "Type",
                                       "Grams", "kcal", "Protein", "Fat", "Carbs"])


# ============================================================
# 3. PAGE
# ============================================================
def main():
    st.set_page_config(page_title="Daily diet · MILP", page_icon="🥗", layout="wide")

    st.title("🥗 Daily diet — MILP optimization")
    st.caption("Food clustering → integer linear programming problem "
               "→ menu by meal")

    if DATA_ERR:
        st.error("Data files not found. Put them in the `data` folder next to `app.py`:\n"
                 "`foods.csv`, `foods_clustered_ABC.csv`, `recipes_with_macros.csv`.\n\n"
                 + DATA_ERR)
        st.stop()

    # ---------- sidebar ----------
    with st.sidebar:
        st.header("Person")
        c1, c2 = st.columns(2)
        sex = c1.selectbox("Sex", ["Female", "Male"])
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

        bmr = (10 * weight + 6.25 * height - 5 * age + (5 if sex == "Male" else -161))
        auto_kcal = bmr * activity * (1 + goal)

        st.divider()
        st.header("Target")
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
        st.header("Tolerances")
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
            min_meal = st.number_input("Min items per meal", 1, 5, 2)
            min_day = st.number_input("Min items per day", 3, 20, 8)
            item_share = st.slider("Max share of one item per meal, %", 30, 90, 60)
            plant_share = st.slider("Plant part of meal, min %", 0, 40, 15)
            prot_share = st.slider("Protein part of meal, min %", 0, 50, 25)
            n_food = st.slider("Foods per cluster", 5, 20, 14)
            n_dish = st.slider("Dishes per cluster", 3, 15, 10)

    if sh_d < 0 or sh_d > 60:
        st.error("Meal shares do not add up: breakfast + lunch > 100 %. Reduce them.")
        st.stop()

    cfg = {
        "meals": ["Breakfast", "Lunch", "Dinner"],
        "meal_shares": {"Breakfast": sh_b / 100, "Lunch": sh_l / 100, "Dinner": sh_d / 100},
        "meal_tol": meal_tol / 100,
        "targets": {"kcal": kcal, "protein": float(p_g),
                    "fat": float(f_g), "carbs": float(c_g)},
        "tolerances": {"kcal": kcal * tol_kcal / 100, "protein": float(tol_p),
                       "fat": float(tol_f), "carbs": float(tol_c)},
        "min_items_meal": int(min_meal), "min_items_day": int(min_day),
        "item_share": item_share / 100,
        "plant_clusters": (1, 2), "protein_clusters": (0, 3),
        "plant_min_share": plant_share / 100, "protein_min_share": prot_share / 100,
        "clusters_required": [0, 1, 2, 3],
        "junk_cluster": 4, "junk_share": 0.15,
        "min_per_cluster": 1, "max_per_cluster": 5,
        "portion_g": 300, "y_min": 0.5, "y_max": 1.0,
        "lambda_item": 0.01,
        "weights": {"kcal": 1.0, "protein": 5.0, "fat": 3.0, "carbs": 2.0},
    }

    # ---------- computation ----------
    if st.sidebar.button("Build the diet", type="primary"):
        try:
            with st.spinner("Building the candidate pool…"):
                foods, recipes = build_pool(n_food, n_dish)
        except DataError as e:
            st.error(str(e))
            st.stop()
        with st.spinner("Solving the MILP…"):
            model, sname, log, scale = solve_diet(foods, recipes, cfg)

        if sname is None:
            st.error("No solver available. Add the `pyomo` and `highspy` packages to `requirements.txt`.")
            st.stop()
        if model is None:
            st.error("No solution found. Widen the tolerances or reduce the minimum "
                     "number of items.")
            st.json([{"tolerance_scale": f"x{s}", "status": c} for s, c in log])
            st.stop()

        st.session_state["plan"] = plan_frame(foods, recipes, model, cfg)
        st.session_state["meta"] = {"solver": sname, "scale": scale,
                                    "targets": cfg["targets"], "meals": cfg["meals"],
                                    "shares": cfg["meal_shares"]}

    if "plan" not in st.session_state:
        st.info("Set the parameters on the left and click **Build the diet**.")
        st.markdown("""
**How it works**

1. Foods from `module 1` are split into 5 clusters (variant A: log grams + calorie
   shares from protein/fat/carbs), and ready-made dishes from `module 2` are assigned
   to the same clusters by the nearest centroid.
2. The most typical items from each cluster form the candidate pool (about a hundred
   instead of 8000: otherwise the problem becomes unsolvable).
3. MILP decides how many grams of each item to eat at each meal.
4. Constraints: macro tolerance corridors, portion sizes, minimum number of items,
   plate structure, diversity by cluster. The objective is the minimum deviation from the target.
        """)
        st.stop()

    plan = st.session_state["plan"]
    meta = st.session_state["meta"]
    targets = meta["targets"]
    details = load_details(DETAILS_CSVS)

    tot = plan[["kcal", "Protein", "Fat", "Carbs"]].sum()
    cols = st.columns(4)
    for col, label, fact, norm, unit in zip(
            cols,
            ["Calories", "Protein", "Fat", "Carbs"],
            [tot["kcal"], tot["Protein"], tot["Fat"], tot["Carbs"]],
            [targets["kcal"], targets["protein"], targets["fat"], targets["carbs"]],
            ["kcal", "g", "g", "g"]):
        col.metric(f"{label}, {unit}", f"{fact:.0f}", f"{fact - norm:+.0f} vs target")

    st.caption(f"solver: {meta['solver']} · tolerances: x{meta['scale']} · "
               f"items: {len(plan)} · groups: {', '.join(sorted(plan['Group'].unique()))}")

    tab1, tab2, tab3 = st.tabs(["Menu by meal", "Balance", "About the model"])

    with tab1:
        for meal in meta["meals"]:
            part = plan[plan["Meal"] == meal].sort_values("kcal", ascending=False)
            norm = targets["kcal"] * meta["shares"][meal]
            st.subheader(f"{meal} — {part['kcal'].sum():.0f} kcal (target {norm:.0f})")
            if part.empty:
                st.write("— empty —")
            else:
                st.dataframe(part.drop(columns=["Meal"]), hide_index=True)
                for _, row in part[part["Type"] == "dish"].iterrows():
                    with st.expander(f"🍲 {row['Item']} — view recipe"):
                        show_recipe(details, row["Item"])
        st.download_button("Download menu CSV",
                           plan.to_csv(index=False).encode("utf-8-sig"),
                           file_name="diet_plan.csv", mime="text/csv")

    with tab2:
        chart = pd.DataFrame({
            "target": [targets["kcal"] * meta["shares"][m] for m in meta["meals"]],
            "actual": [plan.loc[plan["Meal"] == m, "kcal"].sum() for m in meta["meals"]],
        }, index=meta["meals"])
        st.bar_chart(chart)

        st.markdown("**Macros by meal**")
        by_meal = plan.groupby("Meal")[["kcal", "Protein", "Fat", "Carbs"]].sum().reindex(meta["meals"])
        by_meal.loc["Total"] = by_meal.sum(numeric_only=True)
        st.dataframe(by_meal.round(1))

        st.markdown("**Contribution of food groups**")
        by_cluster = (plan.groupby("Group")["kcal"].sum()
                      .sort_values(ascending=False).to_frame("kcal"))
        by_cluster["share, %"] = (100 * by_cluster["kcal"] / by_cluster["kcal"].sum()).round(1)
        st.dataframe(by_cluster)

        if meta["scale"] is None:
            st.warning("Hard tolerance corridors are disabled: macros are only penalized in the objective.")
        elif meta["scale"] != 1.0:
            st.warning(f"The corridors had to be widened {meta['scale']} times — "
                       f"the original ones are too narrow for this pool.")

    with tab3:
        st.markdown(r"""
**Problem formulation**

| Component | Content |
|---|---|
| Variables | $x_{i,k}$ — grams of item $i$ in meal $k$; $z_{i,k}\in\{0,1\}$ — whether it is selected; $y_{j,k}$ — dish portions |
| Objective | $\min \sum_n w_n \frac{dev_n}{T_n} + \lambda \sum z$ |
| Corridors | $T_n \pm \Delta_n$ for calories, protein, fat, carbs |
| Portions | $min_i z_{i,k} \le x_{i,k} \le max_i z_{i,k}$; per day — no more than one maximum portion |
| Diversity | 1 to 5 items per cluster; the "mixed/fast food" cluster — no more than 15 % of calories |
| Plate | plant part of a meal ≥ 15 %, protein part ≥ 25 % of meal calories |

All constraints are linear, so the problem remains a MILP and HiGHS solves it in seconds.

**Data:** USDA FoodData Central (foods, macros per 100 g) and Allrecipes (dishes, macros per 100 g,
portion 300 g).
        """)


if __name__ == "__main__":
    main()
