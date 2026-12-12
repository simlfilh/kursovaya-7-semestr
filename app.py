"""Run with: python -m streamlit run app.py"""
import base64
import logging
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from modules import food_library as library
from modules import norm, training
from modules.menu import ALLERGENS

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SEX = {"Female": "ж", "Male": "м"}
GOAL = {"Maintain weight": "поддержание", "Lose weight": "снижение", "Gain weight": "набор"}
ACTIVITY = {"Mostly seated": "I", "Light physical work": "II",
            "Moderate physical work": "III", "Heavy physical work": "IV"}
LEVEL = {"Beginner": "новичок", "Intermediate": "средний"}
EQUIPMENT = {"At home, no equipment": "дома без инвентаря", "At home, dumbbells": "дома с гантелями",
             "At the gym": "в зале"}
DAYS = {"Пн": "Monday", "Вт": "Tuesday", "Ср": "Wednesday", "Чт": "Thursday",
        "Пт": "Friday", "Сб": "Saturday"}
GROUPS = {"ноги": "Legs", "спина": "Back", "грудь": "Chest", "плечи": "Shoulders",
          "руки": "Arms", "пресс": "Core"}
PAGES = ["Overview", "Food & recipes", "Photo scan", "Training", "Profile"]
LABELS = ["Energy", "Protein", "Fat", "Carbs"]

st.set_page_config(page_title="Girl's POWER", page_icon="🌿", layout="wide")
st.html("<style>" + (ROOT / "assets" / "style.css").read_text(encoding="utf-8") + "</style>")
st.html('<div class="brand"><span aria-hidden="true">❧</span> Girl's POWER</div>')


@st.cache_data
def hero_image(filename):
    return base64.b64encode((ROOT / "assets" / "examples" / filename).read_bytes()).decode()


def hero(title, description, photo="tomat_ex.jpeg"):
    st.html(f'<div class="hero"><div class="hero-copy"><h1>{escape(title)}</h1>'
            f'<p>{escape(description)}</p></div>'
            f'<img alt="" src="data:image/jpeg;base64,{hero_image(photo)}"></div>')


def metrics(values):
    for col, label, value, unit in zip(st.columns(4), LABELS, values, ["kcal", "g", "g", "g"]):
        col.metric(label, f"{value:,.0f} {unit}")


@st.cache_data
def exercise_data():
    cardio = training.load_cardio(DATA / "activities.csv").set_index("code", drop=False)
    return cardio, training.load_exercises(DATA / "exercises.json")


def profile_form(old):
    hero("Your profile" if old else "Make yourself at home.",
         "Your details set the energy target for your meals and the starting point for your weekly training plan.")
    cardio, _ = exercise_data()
    defaults = {"name": "", "sex": "Female", "age": 21, "height": 165, "weight": 60.0,
                "activity": "Mostly seated", "goal": "Maintain weight", "days": 3,
                "level": "Beginner", "equipment": "At home, dumbbells", "cardio": "17200",
                "include_training": False}
    p = {**defaults, **old}
    with st.form("profile_form"):
        st.subheader("About you")
        first, second = st.columns(2)
        name = first.text_input("First name", p["name"], max_chars=50)
        sex = second.selectbox("Sex used in the energy calculation", SEX.keys(), index=list(SEX).index(p["sex"]))
        a, b, c = st.columns(3)
        age = a.number_input("Age (years)", 18, 100, p["age"])
        height = b.number_input("Height (cm)", 120, 230, p["height"])
        weight = c.number_input("Weight (kg)", 30.0, 250.0, p["weight"], step=0.5)
        a, b = st.columns(2)
        activity = a.selectbox("Usual activity outside workouts", list(ACTIVITY), index=list(ACTIVITY).index(p["activity"]))
        goal = b.selectbox("Your goal", list(GOAL), index=list(GOAL).index(p["goal"]))
        with st.expander("Training preferences", expanded=bool(old)):
            a, b = st.columns(2)
            level = a.selectbox("Experience", list(LEVEL), index=list(LEVEL).index(p["level"]))
            equipment = b.selectbox("Where you train", list(EQUIPMENT), index=list(EQUIPMENT).index(p["equipment"]))
            days = st.select_slider("Training days per week", [3, 4, 5, 6], value=p["days"])
            code = st.selectbox("Cardio activity", list(cardio.index), index=list(cardio.index).index(p["cardio"]),
                                format_func=lambda key: cardio.at[key, "description"])
            include = st.checkbox("Include planned workouts in my daily energy target", value=p["include_training"])
        with st.expander("Meal preferences"):
            allergens = st.multiselect("Food allergies", list(ALLERGENS), default=p.get("allergens", ()))
            custom = st.text_input("Other ingredients to exclude (comma-separated, in English)",
                                   value=", ".join(p.get("custom_exclusions", ())))
            breakfast = st.slider("Breakfast share (%)", 10, 40, p.get("breakfast_share", 25))
            lunch = st.slider("Lunch share (%)", 20, 55, p.get("lunch_share", 45))
            meal_tol = st.slider("Calorie tolerance per meal (%)", 5, 30, p.get("meal_tolerance", 20))
        save = st.form_submit_button("Save changes" if old else "Create my plan", type="primary")
    if save:
        if not name.strip():
            st.error("Enter your first name to continue.")
            return
        st.session_state.profile = dict(name=name.strip(), sex=sex, age=age, height=height, weight=weight,
                                        activity=activity, goal=goal, level=level, equipment=equipment,
                                        days=days, cardio=code, include_training=include,
                                        allergens=tuple(allergens),
                                        custom_exclusions=tuple(dict.fromkeys(
                                            word.strip().lower() for word in custom.split(",") if word.strip())),
                                        breakfast_share=breakfast, lunch_share=lunch, meal_tolerance=meal_tol)
        st.session_state.pop("weekly_menu_result", None)
        st.session_state.pop("swaps", None)
        st.session_state.next_page = "Overview"
        st.rerun()


def overview(p, result, values, summary):
    hero(f"Hello, {p['name']}.", "Here is your daily nutrition target and the week of training you planned.",
         "apple_ex2.jpg")
    st.subheader("Daily nutrition target")
    metrics(values)
    a, b = st.columns(2)
    with a.container(border=True):
        st.subheader("Your energy needs")
        st.write(f"Resting energy · **{result['основной обмен']:,} kcal/day**")
        st.write(f"Estimated maintenance · **{result['поддержание']:,} kcal/day**")
        st.write(f"Body mass index · **{norm.bmi(p['weight'], p['height']):.1f}**")
        st.button("Plan my meals", on_click=go, args=("Food & recipes",))
    with b.container(border=True):
        st.subheader("Your training week")
        st.write(f"{p['days']} training days · {p['level']}")
        st.write(f"{summary['кардио, мин в неделю']} minutes of cardio")
        st.write(p["equipment"])
        st.button("See my workouts", on_click=go, args=("Training",))
    with st.expander("More nutrition targets"):
        st.write(f"Fibre · {result['клетчатка, г']} g per day")
        st.write(f"Added sugar · up to {result['добавленный сахар, г (не более)']} g per day")
        st.write(f"Saturated fat · up to {result['насыщенные жиры, г (не более)']} g per day")


def go(page):
    st.session_state.next_page = page


def meal_planner(values, profile):
    st.subheader("Weekly menu")
    metrics(values)
    breakfast = profile.get("breakfast_share", 25)
    lunch = profile.get("lunch_share", 45)
    dinner = 100 - breakfast - lunch
    tolerance = profile.get("meal_tolerance", 20)
    meal_shares = {"Breakfast": breakfast / 100, "Lunch": lunch / 100, "Dinner": dinner / 100}
    for meal, share in meal_shares.items():
        target = values[0] * share
        low, high = target * (1 - tolerance / 100), target * (1 + tolerance / 100)
        st.caption(f"{meal} ({share:.0%}) · {low:,.0f}–{high:,.0f} kcal")
    allergens = profile.get("allergens", ())
    custom = profile.get("custom_exclusions", ())
    if allergens or custom:
        st.caption("Exclusions: " + ", ".join((*allergens, *custom)))
        st.warning("The planner checks available names and recipe ingredients. "
                   "Verify full ingredient lists and cross-contact information before eating.")
    if st.button("Build my weekly menu", type="primary"):
        with st.spinner("Finding meals for your daily targets…"):
            st.session_state.weekly_menu_result = library.weekly_menu(
                *values, allergens=allergens, custom=custom,
                meal_shares=meal_shares, meal_tol=tolerance / 100,
            )
    if "weekly_menu_result" not in st.session_state:
        return
    week = st.session_state.weekly_menu_result
    if not week:
        st.info("The planner could not find a menu for these targets and exclusions.")
        return
    if len(week) < len(library.WEEKDAYS):
        st.info(f"The planner found menus for {len(week)} of {len(library.WEEKDAYS)} days.")
    day = st.selectbox("Day of the week", list(week))
    menu, scale, repeats = week[day]
    if repeats:
        st.caption("This day includes a dish from earlier in the week.")
    if scale != 1:
        st.caption("The planner used wider nutrient ranges to find this menu." if scale else
                   "These meals are the closest match found with the daily nutrient limits relaxed.")
    for meal, portion in menu.groupby("Meal", sort=False):
        with st.container(border=True):
            st.subheader(f"{meal} · {portion['kcal'].sum():,.0f} kcal")
            display_table = (
                portion[["Item", "Grams", *library.NUTRIENTS]]
                .round({"Grams": 0, "kcal": 0, "protein": 1, "fat": 1, "carbs": 1})
                .rename(columns={"kcal": "Energy (kcal)", "protein": "Protein (g)",
                                 "fat": "Fat (g)", "carbs": "Carbs (g)"})
            )
            st.dataframe(display_table, hide_index=True)
    st.subheader(f"{day} totals")
    metrics(menu[library.NUTRIENTS].sum())


def food_browser():
    foods = library.foods()
    categories = sorted(foods["category"].dropna().unique())
    category = st.selectbox("Food category", categories)
    options = foods.index[foods["category"] == category].tolist()
    index = st.selectbox("Food", options, format_func=lambda i: foods.at[i, "name"])
    grams = st.number_input("Serving weight (g)", min_value=1, value=100, step=1,
                            key="food_library_serving_weight")
    st.caption(f"Nutrients for {grams} g")
    metrics(foods.loc[index, library.NUTRIENTS] * (grams / 100))
    st.subheader("Foods with similar nutrition")
    matrix, model = library.food_index()
    neighbors = model.kneighbors(matrix[index:index + 1], n_neighbors=6, return_distance=False)[0]
    matches = foods.iloc[[i for i in neighbors if i != index][:5]]
    st.dataframe(matches[["name", *library.NUTRIENTS]].round(1).rename(columns={
        "name": "Food", "kcal": "kcal / 100 g", "protein": "Protein (g)", "fat": "Fat (g)", "carbs": "Carbs (g)"}),
        hide_index=True)


def recipe_browser():
    table = library.recipes()
    category = st.selectbox("Recipe category", sorted(table["category"].dropna().unique()))
    options = table.index[table["category"] == category].tolist()
    index = st.selectbox("Recipe", options, format_func=lambda i: table.at[i, "recipe_title"])
    row = table.loc[index]
    st.subheader(row["recipe_title"])
    if pd.notna(row["description"]):
        st.write(row["description"])
    grams = st.number_input("Serving weight (g)", 1, 2000, 100)
    metrics(row[library.RECIPE_NUTRIENTS] * grams / 100)
    with st.expander("Ingredients and method"):
        for item in library.list_items(row["ingredients"]):
            st.write("• " + item)
        for n, step in enumerate(library.list_items(row["directions"]), 1):
            st.write(f"{n}. {step}")
    st.subheader("Similar recipes")
    method = st.radio("Match by", ["Ingredients", "Nutrition"], horizontal=True)
    if st.button("Find similar recipes"):
        with st.spinner("Comparing recipes…"):
            matches = library.related_recipes(index, method)
        for _, other in matches.iterrows():
            st.write(f"**{other['recipe_title']}** · {other['kcal_per_100g']:.0f} kcal per 100 g")


@st.cache_resource
def photo_model():
    from modules import fruit_model
    return fruit_model.load()


@st.cache_data(max_entries=20, ttl=600)
def scan_example(filename):
    return scan(Image.open(ROOT / "assets" / "examples" / filename))


def scan(image):
    from modules import fruit_model
    resnet, model, classes = photo_model()
    scores = fruit_model.predict(image, resnet, model)
    return [(classes[i], float(scores[i])) for i in scores.topk(3).indices.tolist()]


def photo_page():
    hero("Photo scan", "Identify a fruit or vegetable, then choose a portion to estimate its nutrients.", "apple_ex1.jpg")
    mode = st.radio("Image source", ["Upload a photo", "Try an example"], horizontal=True)
    if mode == "Upload a photo":
        file = st.file_uploader("Choose a fruit or vegetable photo", type=["jpg", "jpeg", "png"])
        if file is None:
            return
        try:
            image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
            st.error("This image could not be opened. Try a JPG or PNG file.")
            return
        photo_key = file.file_id
    else:
        samples = {"Tomato": "tomat_ex.jpeg", "Banana": "baban_ex.jpg", "Apple": "apple_ex1.jpg"}
        name = st.selectbox("Sample photo", list(samples))
        photo_key = samples[name]
        image = Image.open(ROOT / "assets" / "examples" / photo_key)
    left, right = st.columns([1, 2])
    left.image(image, width=260)
    with right:
        if st.session_state.get("last_photo") != photo_key:
            with st.spinner("Recognising the photo…"):
                try:
                    predictions = scan_example(photo_key) if mode == "Try an example" else scan(image)
                except (ImportError, OSError, RuntimeError):
                    logging.exception("Photo model failed to load")
                    st.error("The image model could not start. Check the PyTorch installation and the ResNet18 weights.")
                    return
            st.session_state.predictions = predictions
            st.session_state.last_photo = photo_key
        choices = dict(st.session_state.predictions)
        choice = st.radio("Choose the closest match", list(choices),
                          format_func=lambda c: f"{c.replace('_', ' ').title()} · {choices[c]:.0%}", key=f"match_{photo_key}")
        products = pd.read_csv(DATA / "class_food.csv", index_col="class")
        row = products.loc[choice]
        units = ["Grams", "Items"] if pd.notna(row["item_weight"]) else ["Grams"]
        unit = st.radio("Measure portion in", units, horizontal=True)
        if unit == "Grams":
            grams = st.number_input("Portion weight (g)", 1, 5000, 100)
        else:
            grams = st.number_input("Number of items", 1, 50, 1) * row["item_weight"]
        st.caption(f"{row['usda_name']} · {grams:.0f} g")
    metrics(row[library.NUTRIENTS] * grams / 100)


@st.cache_resource
def exercise_index():
    return training.fit_knn(exercise_data()[1])


def training_page(p, plan, workouts, summary, exercises):
    hero("Training week", f"{p['days']} sessions · {p['level']} · {p['equipment']}", "apple_ex1.jpg")
    a, b, c = st.columns(3)
    a.metric("Cardio this week", f"{summary['кардио, мин в неделю']} min")
    b.metric("Strength sessions", len(workouts))
    c.metric("Estimated weekly burn", f"{summary['ккал в неделю']:,} kcal")
    day = st.radio("Training day", list(plan["день"]), format_func=DAYS.get, horizontal=True)
    cardio = exercise_data()[0].loc[p["cardio"]]
    minutes = summary["кардио, мин в неделю"] // p["days"]
    st.subheader(f"{DAYS[day]} · {minutes} min of cardio")
    st.write(cardio["description"])
    if day not in workouts:
        return
    st.subheader(f"Strength · {training.STRENGTH_MINUTES} min")
    swaps = st.session_state.setdefault("swaps", {})
    workout = workouts[day].copy()
    for i, row in workout.iterrows():
        replacement = swaps.get((day, row["упражнение"]))
        if replacement:
            workout.at[i, "упражнение"] = replacement
            workout.at[i, "оборудование"] = exercises.loc[exercises.name == replacement, "equipment"].iloc[0]
    workout["группа"] = workout["группа"].map(GROUPS)
    st.dataframe(workout.rename(columns={"группа": "Muscle group", "упражнение": "Exercise",
                                         "подходы × повторы": "Sets × reps", "оборудование": "Equipment"}),
                 hide_index=True)
    slot = st.selectbox("Exercise to explore or replace", list(workout.index),
                        format_func=lambda i: workout.at[i, "упражнение"], key=f"slot_{day}")
    original = workouts[day].at[slot, "упражнение"]
    name = workout.at[slot, "упражнение"]
    ex = exercises.loc[exercises["name"] == name].iloc[0]
    with st.expander("Exercise instructions"):
        for i, step in enumerate(ex["instructions"], 1):
            st.write(f"{i}. {step}")
    model, matrix = exercise_index()
    alternatives = training.similar(name, exercises, model, matrix, training.EQUIPMENT[EQUIPMENT[p["equipment"]]],
                                    k=len(exercises))
    allowed = training.LEVELS[LEVEL[p["level"]]]["levels"]
    alternatives = alternatives[alternatives.level.isin(allowed) & ~alternatives.name.isin(workout["упражнение"])]
    alternatives = alternatives[alternatives.muscle.map(lambda m: m in training.MUSCLE_GROUPS[workouts[day].at[slot, "группа"]])]
    if not alternatives.empty:
        choice = st.selectbox("Suggested replacement", alternatives.name.head(5).tolist())
        if st.button("Use this exercise"):
            swaps[day, original] = choice
            st.rerun()
    else:
        st.caption("No replacement matches this muscle group, level and equipment.")
    if (day, original) in swaps and st.button("Restore original exercise"):
        del swaps[day, original]
        st.rerun()


profile = st.session_state.get("profile", {})
if not profile:
    profile_form({})
    st.stop()
if "next_page" in st.session_state:
    st.session_state.page = st.session_state.pop("next_page")
page = st.radio("Navigate", PAGES, horizontal=True, key="page", label_visibility="collapsed")
if page == "Profile":
    profile_form(profile)
    st.stop()

cardio, exercises = exercise_data()
plan, workouts, summary = training.week_plan(cardio.loc[profile["cardio"]], exercises, profile["weight"],
                                            profile["days"], LEVEL[profile["level"]], EQUIPMENT[profile["equipment"]],
                                            GOAL[profile["goal"]])
extra = summary["ккал в неделю"] / 7 if profile["include_training"] else 0
result = norm.daily_norm(SEX[profile["sex"]], profile["age"], profile["height"], profile["weight"],
                         ACTIVITY[profile["activity"]], GOAL[profile["goal"]], extra)
values = [result[key] for key in ["ккал", "белки, г", "жиры, г", "углеводы, г"]]

if page == "Overview":
    overview(profile, result, values, summary)
elif page == "Food & recipes":
    hero("Food & recipes", "Build a weekly menu, explore ingredients and find recipes that suit your plan.")
    section = st.radio("Explore", ["Meal planner", "Recipe book", "Food library"], horizontal=True)
    if section == "Meal planner":
        meal_planner(values, profile)
    elif section == "Recipe book":
        recipe_browser()
    else:
        food_browser()
elif page == "Photo scan":
    photo_page()
elif page == "Training":
    training_page(profile, plan, workouts, summary, exercises)
