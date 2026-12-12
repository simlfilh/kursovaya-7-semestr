import pandas as pd
import streamlit as st

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules import training

IMAGES = 'https://raw.githubusercontent.com/yuhonas/free-exercise-db/main/exercises/'


@st.cache_data
def load():
    return training.load_cardio(), training.load_exercises()


@st.cache_resource
def load_knn(_exercises):               
    return training.fit_knn(_exercises)


cardio, exercises = load()
knn, X = load_knn(exercises)

st.title('Программа тренировок')

weight = st.number_input('Вес, кг', min_value=30, max_value=250, value=60)
level = st.radio('Уровень', list(training.LEVELS), horizontal=True)
equipment = st.radio('Где тренируетесь', list(training.EQUIPMENT), horizontal=True)
days = st.slider('Тренировок в неделю', 3, 6, 3)
goal = st.selectbox('Цель', ['поддержание', 'снижение', 'набор'])

default = int(cardio.index[cardio['code'] == '17200'][0])          # быстрая ходьба
cardio_name = st.selectbox('Кардио', cardio['description'], index=default)
cardio_row = cardio[cardio['description'] == cardio_name].iloc[0]
st.caption(f'MET = {cardio_row["met"]}, нагрузка {cardio_row["intensity"]}')

plan, workouts, summary = training.week_plan(cardio_row, exercises, weight, days, level, equipment, goal)

st.subheader('План на неделю')
st.dataframe(plan, hide_index=True)
st.write(f'Кардио: {summary["кардио, мин в неделю"]} мин в неделю '
         f'(в пересчёте на умеренную — {summary["в пересчёте на умеренную, мин (ВОЗ: 150–300)"]}, ВОЗ: 150–300), '
         f'силовых дней: {summary["силовых дней (ВОЗ: не меньше 2)"]}, всего {summary["ккал в неделю"]} ккал')
if summary['нет упражнений для групп']:
    st.warning('Для такого оборудования нет упражнений на: ' + ', '.join(summary['нет упражнений для групп']))

for day, workout in workouts.items():
    st.write(f'**{day} — силовая**')
    st.dataframe(workout, hide_index=True)

st.subheader('Заменить упражнение')
names = pd.concat(workouts.values())['упражнение'].tolist()
name = st.selectbox('Упражнение', names)
similar = training.similar(name, exercises, knn, X, equipment=training.EQUIPMENT[equipment])
st.dataframe(similar, hide_index=True)

new = st.selectbox('Посмотреть упражнение', similar['name'])
ex = exercises[exercises['name'] == new].iloc[0]
st.image(IMAGES + ex['images'][0], width=300)
for i, step in enumerate(ex['instructions'], 1):
    st.write(f'{i}. {step}')
