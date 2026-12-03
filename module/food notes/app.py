import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# --- 1. PAGE SETUP ---
st.set_page_config(page_title="Food Nutrition Calculator", page_icon="🥦", layout="wide")
st.title("🥦 Macro Calculator & Analog Finder")
st.markdown("Pick a food, specify the weight (or a portion) and see its nutritional value. And if that food doesn't suit you — we'll find a replacement!")

# --- 2. DATA LOADING (cached for speed) ---
@st.cache_data
def load_data():
    # Load the main file
    foods = pd.read_csv("module/data/foods.csv")  # Set your own path
    foods[["kcal", "protein", "fat", "carbs"]] = foods[["kcal", "protein", "fat", "carbs"]].fillna(0.0)

    # Load portions
    portions = pd.read_csv("module/data/portions.csv")  # Set your own path
    portions["gram_weight"] = pd.to_numeric(portions["gram_weight"], errors="coerce")
    return foods, portions

foods, portions = load_data()

# --- 3. KNN TRAINING (for finding analogs) ---
@st.cache_resource
def train_knn(df):
    # Use the same features as in our notes
    features = ["kcal", "protein", "fat", "carbs"]
    X = df[features].copy()

    # Log-transform to smooth out outliers
    X = np.log1p(X)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    knn = NearestNeighbors(n_neighbors=4, metric="euclidean")
    knn.fit(X_scaled)
    return knn, X_scaled

knn_model, X_scaled = train_knn(foods)

# --- 4. USER INTERFACE ---
# Sidebar for input
st.sidebar.header("Calculation parameters")

# Food search
search_query = st.sidebar.text_input("Enter a food name (in English):", "Alaska Pollock")
filtered_foods = foods[foods["name"].str.contains(search_query, case=False, na=False)]

if filtered_foods.empty:
    st.sidebar.warning("No food found. Try changing your query.")
    st.stop()

# Pick a specific food from the matches
selected_name = st.sidebar.selectbox("Select the food:", filtered_foods["name"].unique())
food_row = filtered_foods[filtered_foods["name"] == selected_name].iloc[0]
fdc_id = food_row["fdc_id"]

# Check whether portions exist for this food
food_portions = portions[portions["fdc_id"] == fdc_id]
portion_options = ["Custom grams (enter manually)"]
if not food_portions.empty:
    portion_options += food_portions["portion"].tolist()

selected_portion = st.sidebar.selectbox("How to measure?", portion_options)

# Weight calculation logic
if selected_portion == "Custom grams (enter manually)":
    weight = st.sidebar.number_input("Weight (in grams):", min_value=1.0, max_value=5000.0, value=100.0, step=10.0)
else:
    portion_row = food_portions[food_portions["portion"] == selected_portion].iloc[0]
    weight = portion_row["gram_weight"]
    st.sidebar.info(f"Weight of this portion: **{weight} g**")

# --- 5. RESULTS ---
st.header(f"You selected: {selected_name}")

# Calculate macros for the selected weight
factor = weight / 100.0

kcal = food_row["kcal"] * factor
protein = food_row["protein"] * factor
fat = food_row["fat"] * factor
carbs = food_row["carbs"] * factor

# Nice metric cards
col1, col2, col3, col4 = st.columns(4)
col1.metric("🔥 Calories", f"{kcal:.1f} kcal")
col2.metric("🥩 Protein", f"{protein:.1f} g")
col3.metric("🧈 Fat", f"{fat:.1f} g")
col4.metric("🍞 Carbs", f"{carbs:.1f} g")

st.caption(f"Calculated for weight: **{weight} g** (per 100 g: {food_row['kcal']} kcal)")

st.divider()

# --- 6. KNN BLOCK: SIMILAR FOODS ---
st.subheader("🔄 What can I substitute?")
st.markdown("If you don't have this food, here are the 3 closest matches by chemical composition:")

# Find the index of the selected food in the whole dataframe
idx = foods[foods["fdc_id"] == fdc_id].index[0]
target_vector = X_scaled[idx].reshape(1, -1)

# Find the neighbors
distances, indices = knn_model.kneighbors(target_vector, n_neighbors=4)

# Show them in columns
cols = st.columns(3)
for i in range(1, 4):  # Skip 0 (the food itself)
    sim_idx = indices[0][i]
    sim_food = foods.iloc[sim_idx]

    with cols[i-1]:
        st.info(f"**{sim_food['name']}**")
        st.write(f"🔥 {sim_food['kcal']:.0f} kcal")
        st.write(f"P: {sim_food['protein']:.1f} | F: {sim_food['fat']:.1f} | C: {sim_food['carbs']:.1f}")
        st.caption(f"Similarity: {1 - distances[0][i]:.2f}")
