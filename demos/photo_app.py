import pandas as pd
import streamlit as st
from PIL import Image

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules import fruit_model

@st.cache_resource        
def load():
    return fruit_model.load()

resnet, model, classes = load()
products = pd.read_csv(ROOT / 'data/class_food.csv', index_col='class')

st.title('Calories from photo')

photo = st.file_uploader('Load the photo', type=['jpg', 'jpeg', 'png'])
if photo is None:
    st.stop()

img = Image.open(photo)
st.image(img, width=300)

probs = fruit_model.predict(img, resnet, model)
top = probs.topk(3).indices.tolist()

i = st.radio('Choose the fruit/vegetables', top, format_func=lambda i: f'{classes[i]} ({probs[i]:.0%})')
row = products.loc[classes[i]]

j = st.radio('Portion', ['Grams', 'Counts'], horizontal=True)

if j == 'Grams' or pd.isna(row['item_weight']):
    grams = st.number_input('Grams', min_value=1, value=100)
else:
    count = st.number_input('How many', min_value=1, value=1)
    grams = count * row['item_weight']

k = grams / 100
st.write(f'**{row["usda_name"]}, {grams:.0f} g:** {row["kcal"] * k:.0f} kcal, '
         f'protein {row["protein"] * k:.1f} г, fat {row["fat"] * k:.1f} g, carbs {row["carbs"] * k:.1f} g')
