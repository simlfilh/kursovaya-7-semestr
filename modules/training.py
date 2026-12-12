from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MultiLabelBinarizer

DATA = Path(__file__).resolve().parents[1] / "data"

MUSCLE_GROUPS = {
    'ноги':  ['quadriceps', 'hamstrings', 'glutes', 'calves', 'adductors', 'abductors'],
    'спина': ['lats', 'middle back', 'lower back', 'traps'],
    'грудь': ['chest'],
    'плечи': ['shoulders'],
    'руки':  ['biceps', 'triceps', 'forearms'],
    'пресс': ['abdominals'],
}

EQUIPMENT = {
    'дома без инвентаря': ['body only'],
    'дома с гантелями':   ['body only', 'dumbbell'],
    'в зале':             ['body only', 'dumbbell', 'barbell', 'cable', 'machine', 'kettlebells', 'e-z curl bar'],
}

LEVELS = {
    'новичок': {'levels': ['beginner'],                 'sets': '2 × 12'},
    'средний': {'levels': ['beginner', 'intermediate'], 'sets': '3 × 10'},
}

CARDIO_HEADINGS = ['Walking', 'Running', 'Bicycling', 'Water Activities', 'Conditioning Exercise', 'Dancing']
STRENGTH_MET = 3.5        # Compendium, код 02054
STRENGTH_MINUTES = 40
WEEKDAYS = {3: ['Пн', 'Ср', 'Пт'], 4: ['Пн', 'Вт', 'Чт', 'Пт'],
            5: ['Пн', 'Вт', 'Ср', 'Пт', 'Сб'], 6: ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб']}


def load_cardio(path=DATA / 'activities.csv'):
    a = pd.read_csv(path, dtype={'code': str})
    cardio = a[a['heading'].isin(CARDIO_HEADINGS) & (a['met'] >= 3)].copy()
    cardio['intensity'] = np.where(cardio['met'] >= 6, 'интенсивная', 'умеренная')
    return cardio.reset_index(drop=True)


def load_exercises(path=DATA / 'exercises.json'):
    ex = pd.read_json(path)
    ex = ex[ex['category'] == 'strength'].copy()
    ex['muscle'] = ex['primaryMuscles'].str[0]
    group_of = {m: g for g, muscles in MUSCLE_GROUPS.items() for m in muscles}
    ex['group'] = ex['muscle'].map(group_of)
    for col in ['equipment', 'mechanic', 'force']:
        ex[col] = ex[col].fillna('none')
    return ex.dropna(subset=['group']).reset_index(drop=True)


def session_kcal(met, weight, minutes): # расход на одну тренировку
    return (met - 1) * 3.5 * weight / 200 * minutes


def cardio_minutes(met, goal): # сколько заложить минут кардио в неделю
    if met >= 6:
        return 150 if goal == 'снижение' else 75
    return 300 if goal == 'снижение' else 150


def strength_day(exercises, level, equipment, seed, used): # упражнения на один силовой день
    pool = exercises[exercises['level'].isin(LEVELS[level]['levels'])
                     & exercises['equipment'].isin(EQUIPMENT[equipment])
                     & ~exercises['name'].isin(used)]
    rows = []
    for group in MUSCLE_GROUPS:
        candidates = pool[pool['group'] == group]
        if len(candidates) > 0:
            ex = candidates.sample(1, random_state=seed).iloc[0]
            rows.append({'группа': group, 'упражнение': ex['name'],
                         'подходы × повторы': LEVELS[level]['sets'], 'оборудование': ex['equipment']})
    return pd.DataFrame(rows)


def week_plan(cardio_row, exercises, weight, days=3, level='новичок', equipment='дома с гантелями', goal='поддержание'):
    weekdays = WEEKDAYS[days]
    minutes = int(np.ceil(cardio_minutes(cardio_row['met'], goal) / days / 5) * 5)
    n_strength = 2 if days <= 3 else 3
    strength_days = weekdays[::2][:n_strength]

    plan, workouts, used = [], {}, []
    for i, day in enumerate(weekdays):
        kcal = session_kcal(cardio_row['met'], weight, minutes)
        what = f'{cardio_row["description"]}, {minutes} мин'
        if day in strength_days:
            workout = strength_day(exercises, level, equipment, seed=i, used=used)
            used += workout['упражнение'].tolist()
            workouts[day] = workout
            kcal += session_kcal(STRENGTH_MET, weight, STRENGTH_MINUTES)
            what += f' + силовая ({len(workout)} упр., {STRENGTH_MINUTES} мин)'
        plan.append({'день': day, 'тренировка': what, 'ккал': round(kcal)})
    plan = pd.DataFrame(plan)

    factor = 2 if cardio_row['met'] >= 6 else 1
    first = next(iter(workouts.values()))
    summary = {
        'кардио, мин в неделю': minutes * days,
        'в пересчёте на умеренную, мин (ВОЗ: 150–300)': minutes * days * factor,
        'силовых дней (ВОЗ: не меньше 2)': n_strength,
        'нет упражнений для групп': [g for g in MUSCLE_GROUPS if g not in first['группа'].values],
        'ккал в неделю': int(plan['ккал'].sum()),
    }
    return plan, workouts, summary


def exercise_features(exercises): # основная мышца 2, вспомогательная мышца 1, остальное 0 и 1
    primary = MultiLabelBinarizer().fit(exercises['primaryMuscles'])
    secondary = MultiLabelBinarizer().fit(exercises['secondaryMuscles'])
    X = pd.concat([
        pd.DataFrame(primary.transform(exercises['primaryMuscles']) * 2,     
                     columns='primary_' + primary.classes_),
        pd.DataFrame(secondary.transform(exercises['secondaryMuscles']),
                     columns='secondary_' + secondary.classes_),
        pd.get_dummies(exercises[['equipment', 'mechanic', 'force', 'level']]).astype(int),
    ], axis=1)
    return X


def fit_knn(exercises): # поиск ближайших соседей
    X = exercise_features(exercises)
    knn = NearestNeighbors(metric='cosine').fit(X)
    return knn, X


def similar(name, exercises, knn, X, equipment=None, k=5): # подбираем замену
    i = exercises.index[exercises['name'] == name][0]
    dist, idx = knn.kneighbors(X.iloc[[i]], n_neighbors=len(exercises))
    result = exercises.iloc[idx[0]].assign(similarity=(1 - dist[0]).round(2))
    result = result[result['name'] != name]
    if equipment is not None:
        result = result[result['equipment'].isin(equipment)]
    return result[['name', 'muscle', 'equipment', 'level', 'similarity']].head(k)
