ACTIVITY_GROUPS = {
    'I':   {'kfa': 1.4, 'protein': 0.14,  'text': 'очень низкая: умственный труд, сидячий образ жизни'},
    'II':  {'kfa': 1.6, 'protein': 0.13,  'text': 'низкая: лёгкий физический труд'},
    'III': {'kfa': 1.9, 'protein': 0.125, 'text': 'средняя: физический труд средней тяжести'},
    'IV':  {'kfa': 2.2, 'protein': 0.12,  'text': 'высокая: тяжёлый физический труд'},
}
KFA_65 = 1.7          
PROTEIN_65 = 0.14

BMI_TABLE = [
    (18.5, 'дефицит массы тела'),
    (25.0, 'нормальная масса тела'),
    (30.0, 'избыточная масса тела'),
    (35.0, 'ожирение I степени'),
    (40.0, 'ожирение II степени'),
    (999,  'ожирение III степени'),
]

BMR_TABLE = {
    29: ((1692, 1746), (1337, 1392)),
    44: ((1615, 1684), (1269, 1338)),
    64: ((1490, 1583), (1166, 1259)),
    74: ((1405, 1449), (1091, 1136)),
    200: ((0, 1362), (0, 1045)),          
}

GOALS = ['снижение', 'поддержание', 'набор']
DEFICIT = 500       
SURPLUS = 0.10    


def bmr(sex, weight, height, age):
    value = 10 * weight + 6.25 * height - 5 * age
    return value + 5 if sex == 'м' else value - 161


def bmr_reference(sex, age):
    for max_age, (men, women) in BMR_TABLE.items():
        if age <= max_age:
            return men if sex == 'м' else women


def bmi(weight, height):
    return weight / (height / 100) ** 2


def bmi_status(value):
    for upper, status in BMI_TABLE:
        if value < upper:
            return status


def suggest_goal(value):
    if value < 18.5:
        return 'набор'
    if value >= 25:
        return 'снижение'
    return 'поддержание'


def training_kcal(met, weight, minutes, times_per_week):
    per_session = (met - 1) * 3.5 * weight / 200 * minutes
    return per_session * times_per_week / 7


def daily_norm(sex, age, height, weight, group, goal, training=0):
    base = bmr(sex, weight, height, age)

    if age >= 65:
        kfa, protein_share = KFA_65, PROTEIN_65
    else:
        kfa = ACTIVITY_GROUPS[group]['kfa']
        protein_share = ACTIVITY_GROUPS[group]['protein']

    maintenance = base * kfa + training
    if goal == 'снижение':
        kcal = max(maintenance - DEFICIT, base)              
    elif goal == 'набор':
        kcal = maintenance * (1 + SURPLUS)
    else:
        kcal = maintenance

    fat_share = 0.30   
    protein_share = max(protein_share, 0.15)
    carbs_share = 1 - protein_share - fat_share              
    sugar_share = 0.05 if bmi(weight, height) >= 25 else 0.10

    return {
        'основной обмен': round(base),
        'КФА': kfa,
        'тренировки': round(training),
        'поддержание': round(maintenance),
        'ккал': round(kcal),
        'белки, г': round(kcal * protein_share / 4),
        'жиры, г': round(kcal * fat_share / 9),
        'углеводы, г': round(kcal * carbs_share / 4),
        'клетчатка, г': '20–25',
        'добавленный сахар, г (не более)': round(kcal * sugar_share / 4),
        'насыщенные жиры, г (не более)': round(kcal * 0.10 / 9),
    }
