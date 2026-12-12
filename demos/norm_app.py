import pandas as pd
import streamlit as st

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules import norm

st.title('Норма калорий')

sex = st.radio('Пол', ['ж', 'м'], horizontal=True)
age = st.number_input('Возраст', min_value=18, max_value=100, value=21)
height = st.number_input('Рост, см', min_value=120, max_value=230, value=165)
weight = st.number_input('Вес, кг', min_value=30, max_value=250, value=60)

group = st.selectbox('Активность в обычной жизни', list(norm.ACTIVITY_GROUPS),
                     format_func=lambda g: f'{g} — {norm.ACTIVITY_GROUPS[g]["text"]}')

b = norm.bmi(weight, height)
st.write(f'ИМТ: **{b:.1f}** — {norm.bmi_status(b)}')
goal = st.selectbox('Цель', norm.GOALS, index=norm.GOALS.index(norm.suggest_goal(b)))

activities = pd.read_csv(ROOT / 'data/activities.csv', dtype={'code': str})
training = 0
if st.checkbox('Есть регулярные тренировки'):
    name = st.selectbox('Тренировка', activities['description'])
    minutes = st.number_input('Минут за раз', min_value=5, max_value=300, value=30)
    times = st.number_input('Раз в неделю', min_value=1, max_value=14, value=3)
    met = activities.loc[activities['description'] == name, 'met'].iloc[0]
    training = norm.training_kcal(met, weight, minutes, times)
    st.caption(f'MET = {met}, в среднем {training:.0f} ккал в день')

result = norm.daily_norm(sex, age, height, weight, group, goal, training)

st.subheader(f'{result["ккал"]} ккал в сутки')
c1, c2, c3 = st.columns(3)
c1.metric('Белки, г', result['белки, г'])
c2.metric('Жиры, г', result['жиры, г'])
c3.metric('Углеводы, г', result['углеводы, г'])

st.write(f'Основной обмен: {result["основной обмен"]} ккал, КФА = {result["КФА"]}, '
         f'поддержание: {result["поддержание"]} ккал')
low, high = norm.bmr_reference(sex, age)
st.caption(f'Основной обмен по таблице 5 МР для вашего пола и возраста: {low}–{high} ккал')
st.write(f'Клетчатка: {result["клетчатка, г"]} г, добавленный сахар — не более {result["добавленный сахар, г (не более)"]} г, '
         f'насыщенные жиры — не более {result["насыщенные жиры, г (не более)"]} г')
