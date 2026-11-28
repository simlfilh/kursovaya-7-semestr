import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# --- 1. НАСТРОЙКА СТРАНИЦЫ ---
st.set_page_config(page_title="Food Nutrition Calculator", page_icon="🥦", layout="wide")
st.title("🥦 Калькулятор БЖУ и Поиск Аналогов")
st.markdown("Выберите продукт, укажите вес (или порцию) и узнайте его пищевую ценность. А если продукт не подходит — мы найдем вам замену!")

# --- 2. ЗАГРУЗКА ДАННЫХ (с кэшированием для скорости) ---
@st.cache_data
def load_data():
    # Загружаем основной файл
    foods = pd.read_csv("module/data/foods.csv") # Укажите свой путь
    foods[["kcal", "protein", "fat", "carbs"]] = foods[["kcal", "protein", "fat", "carbs"]].fillna(0.0)
    
    # Загружаем порции
    portions = pd.read_csv("module/data/portions.csv") # Укажите свой путь
    portions["gram_weight"] = pd.to_numeric(portions["gram_weight"], errors="coerce")
    return foods, portions

foods, portions = load_data()

# --- 3. ОБУЧЕНИЕ KNN (для поиска аналогов) ---
@st.cache_resource
def train_knn(df):
    # Берем те же признаки, что и в наших заметках
    features = ["kcal", "protein", "fat", "carbs"]
    X = df[features].copy()
    
    # Логарифмируем для сглаживания выбросов
    X = np.log1p(X)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    knn = NearestNeighbors(n_neighbors=4, metric="euclidean")
    knn.fit(X_scaled)
    return knn, X_scaled

knn_model, X_scaled = train_knn(foods)

# --- 4. ИНТЕРФЕЙС ПОЛЬЗОВАТЕЛЯ ---
# Боковая панель для ввода
st.sidebar.header("Параметры расчета")

# Поиск продукта
search_query = st.sidebar.text_input("Введите название продукта (на англ.):", "Alaska Pollock")
filtered_foods = foods[foods["name"].str.contains(search_query, case=False, na=False)]

if filtered_foods.empty:
    st.sidebar.warning("Продукт не найден. Попробуйте изменить запрос.")
    st.stop()

# Выбор конкретного продукта из найденных
selected_name = st.sidebar.selectbox("Уточните продукт:", filtered_foods["name"].unique())
food_row = filtered_foods[filtered_foods["name"] == selected_name].iloc[0]
fdc_id = food_row["fdc_id"]

# Проверяем, есть ли для этого продукта порции
food_portions = portions[portions["fdc_id"] == fdc_id]
portion_options = ["Свои граммы (ввести вручную)"]
if not food_portions.empty:
    portion_options += food_portions["portion"].tolist()

selected_portion = st.sidebar.selectbox("Как отмерить?", portion_options)

# Логика расчета веса
if selected_portion == "Свои граммы (ввести вручную)":
    weight = st.sidebar.number_input("Вес (в граммах):", min_value=1.0, max_value=5000.0, value=100.0, step=10.0)
else:
    portion_row = food_portions[food_portions["portion"] == selected_portion].iloc[0]
    weight = portion_row["gram_weight"]
    st.sidebar.info(f"Вес этой порции: **{weight} г**")

# --- 5. ВЫВОД РЕЗУЛЬТАТОВ ---
st.header(f"Вы выбрали: {selected_name}")

# Считаем БЖУ на выбранный вес
factor = weight / 100.0

kcal = food_row["kcal"] * factor
protein = food_row["protein"] * factor
fat = food_row["fat"] * factor
carbs = food_row["carbs"] * factor

# Красивые плашки (метрики)
col1, col2, col3, col4 = st.columns(4)
col1.metric("🔥 Калории", f"{kcal:.1f} ккал")
col2.metric("🥩 Белки", f"{protein:.1f} г")
col3.metric("🧈 Жиры", f"{fat:.1f} г")
col4.metric("🍞 Углеводы", f"{carbs:.1f} г")

st.caption(f"Расчет для веса: **{weight} г** (на 100 г: {food_row['kcal']} ккал)")

st.divider()

# --- 6. БЛОК KNN: ПОХОЖИЕ ПРОДУКТЫ ---
st.subheader("🔄 Чем можно заменить?")
st.markdown("Если у вас нет этого продукта, вот 3 самых похожих по химическому составу:")

# Находим индекс выбранного продукта в общем датафрейме
idx = foods[foods["fdc_id"] == fdc_id].index[0]
target_vector = X_scaled[idx].reshape(1, -1)

# Ищем соседей
distances, indices = knn_model.kneighbors(target_vector, n_neighbors=4)

# Выводим их в колонках
cols = st.columns(3)
for i in range(1, 4): # Пропускаем 0 (сам продукт)
    sim_idx = indices[0][i]
    sim_food = foods.iloc[sim_idx]
    
    with cols[i-1]:
        st.info(f"**{sim_food['name']}**")
        st.write(f"🔥 {sim_food['kcal']:.0f} ккал")
        st.write(f"Б: {sim_food['protein']:.1f} | Ж: {sim_food['fat']:.1f} | У: {sim_food['carbs']:.1f}")
        st.caption(f"Схожесть: {1 - distances[0][i]:.2f}")
