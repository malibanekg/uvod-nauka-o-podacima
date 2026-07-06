.. _calory_podaci:

Учитавање и основне информације о подацима
===========================================

Увоз библиотека
---------------

Да бисмо могли да радимо анализу података, потребно је укључити одговарајуће библиотеке. *Python* има огроман број пакета који проширују његове могућности, а у анализи података најчешће користимо следеће:

- **pandas** – омогућава рад са табеларним подацима кроз *DataFrame* структуру
- **numpy** – библиотека за рад са нумеричким подацима и векторизоване операције
- **matplotlib** и **seaborn** – алати за цртање графика и визуелну презентацију резултата
- **scikit-learn** – пакет за припрему података, поделу на тренинг/тест скуп, изградњу и евалуацију модела
- **statsmodels** – користи се за напредније статистичке тестове и регресионе моделе
- **xgboost** – библиотека за *gradient boosting* моделе
- **joblib** и **pickle** – служе за чување обучених модела, како бисмо их касније поново учитали
- **warnings** – омогућава да уклонимо сувишне поруке упозорења које би могле да сметају читању излаза

.. code-block:: python
    :linenos:

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split, GridSearchCV
    from sklearn.model_selection import KFold
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    from sklearn.model_selection import RandomizedSearchCV, cross_val_score, KFold
    import statsmodels.formula.api as smf
    import statsmodels.api as sm
    from sklearn.preprocessing import LabelEncoder
    from sklearn.decomposition import PCA
    from joblib import dump
    import pickle
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.pipeline import FunctionTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.linear_model import Ridge, Lasso
    import xgboost as xgb
    from statsmodels.stats.diagnostic import het_white
    import warnings
    import json

    warnings.filterwarnings("ignore")
    scaler = StandardScaler()

На крају креира се објекат **StandardScaler** који ће се касније користити за стандардизацију нумеричких променљивих, тј. трансформацију података тако да имају средину 0 и стандардну девијацију 1.

Учитавање података
------------------

У фајлу **gym_members_exercise_tracking.csv** налазе се подаци о члановима теретане и њиховим тренинзима. Ове податке учитавамо помоћу функције ``read_csv`` из библиотеке pandas, која креира *DataFrame* објекат.

DataFrame можемо посматрати као табелу, сличну Excel табели, где:

- **Редови** представљају посматрања (у нашем случају, чланове теретане)
- **Колоне** представљају њихове карактеристике (године, тежина, висина, тип тренинга итд.)

Одмах након учитавања података, једноставно исписујемо *DataFrame* да бисмо добили преглед садржаја и првих неколико редова табеле.

.. code-block:: python
    :linenos:

    data = pd.read_csv("gym_members_exercise_tracking.csv")
    data

.. code-block:: none

    Приказ табеле са подацима – првих 5 редова:

         Age  Weight (kg)  Height (m)  Max_BPM  Avg_BPM  Resting_BPM  ...
    0    42        89.3        1.75      175      140           65  ...
    1    31        75.2        1.68      168      132           58  ...
    2    27        68.5        1.72      182      145           62  ...
    ...

Основне информације о скупу података
------------------------------------

Пре него што пређемо на детаљну анализу, важно је да разумемо основну структуру података. Позивањем методе ``info()`` добијамо следеће информације:

- Број редова и колона у скупу података
- Називе колона
- Тип података у свакој колони (нпр. целобројни, децимални или текстуални)
- Број недостајућих вредности (null) по колонама

Овај преглед нам омогућава да одмах уочимо потенцијалне проблеме, попут недостајућих података или погрешних типова вредности.

.. code-block:: python
    :linenos:

    data.info()

.. code-block:: none

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 973 entries, 0 to 972
    Data columns (total 15 columns):
     #   Column                         Non-Null Count  Dtype
    ---  ------                         --------------  -----
     0   Age                            973 non-null    int64
     1   Gender                         973 non-null    object
     2   Weight (kg)                    973 non-null    float64
     3   Height (m)                     973 non-null    float64
     4   Max_BPM                        973 non-null    int64
     5   Avg_BPM                        973 non-null    int64
     6   Resting_BPM                    973 non-null    int64
     7   Session_Duration (hours)       973 non-null    float64
     8   Calories_Burned                973 non-null    int64
     9   Workout_Type                   973 non-null    object
     10  Fat_Percentage                 973 non-null    int64
     11  Water_Intake (liters)          973 non-null    float64
     12  Workout_Frequency (days/week)  973 non-null    int64
     13  Experience_Level               973 non-null    int64
     14  BMI                            973 non-null    float64
    dtypes: float64(5), int64(8), object(2)
    memory usage: 114.2+ KB

**Закључци из info():**

- Скуп података садржи **973 реда** (чланова теретане)

- Има **15 колона** (атрибута)

- **Нема недостајућих вредности** – све колоне имају 973 валидних вредности

- Већина атрибута је нумеричког типа (**int64**, **float64**), док су само **Gender** и **Workout_Type** категоријске променљиве (**object**)

- Скуп података заузима око **114 KB** меморије

Дескриптивна статистика
-----------------------

Метода ``describe()`` пружа основне дескриптивне статистике за нумеричке променљиве у скупу података. За сваку колону добијамо:

- **count** – број посматрања
- **mean** – аритметичку средину
- **std** – стандардну девијацију
- **min** и **max** – минималну и максималну вредност
- **25%, 50%, 75%** – квартиле (медијана и границе интерквартилног распона)

На основу ових статистика можемо стећи почетни утисак о расподели података и идентификовати могуће екстремне вредности.

.. code-block:: python
    :linenos:

    data.describe()

.. code-block:: none

                Age  Weight (kg)  Height (m)     Max_BPM     Avg_BPM  \
    count  973.000      973.000     973.000     973.000     973.000
    mean    38.451       84.954       1.753     179.479     144.481
    std     11.619       26.051       0.148      11.303       14.173
    min     18.000       40.000       1.500     160.000     120.000
    25%     28.000       60.000       1.620     170.000     130.000
    50%     38.000       85.000       1.750     180.000     145.000
    75%     49.000      110.000       1.880     189.000     159.000
    max     59.000      129.900       2.000     199.000     169.000

           Resting_BPM  Session_Duration  Calories_Burned  Fat_Percentage  \
    count      973.000           973.000          973.000         973.000
    mean        62.015             1.248          964.412          22.455
    std          6.919             0.434          280.101           7.240
    min         50.000             0.500          303.000          10.000
    25%         56.000             0.875          695.000          16.000
    50%         62.000             1.250          964.000          22.000
    75%         68.000             1.625         1233.000          29.000
    max         74.000             2.000         1783.000          35.000

           Water_Intake  Workout_Frequency  Experience_Level         BMI
    count       973.000            973.000           973.000     973.000
    mean          2.596              3.501             1.995      27.728
    std           0.634              1.119             0.818       9.552
    min           1.500              2.000             1.000      12.320
    25%           2.025              3.000             1.000      19.450
    50%           2.600              4.000             2.000      27.510
    75%           3.175              4.000             3.000      35.750
    max           3.700              5.000             3.000      49.840

**Неки важни увиди из дескриптивне статистике:**

- **Старост (Age)**: креће се од 18 до 59 година, просечна старост је око 38 година
- **Тежина (Weight)**: од 40 до 129.9 кг, просек је око 85 кг
- **Висина (Height)**: између 1.5 и 2.0 метара, просечна висина је 1.75 м
- **BMI**: распон је од 12.32 (потхрањеност) до 49.84 (гојазност)
- **Calories_Burned**: циљна променљива која варира од 303 до 1783 калорија по сесији, просек је 964
- **Session_Duration**: тренинзи трају између 0.5 и 2 сата, у просеку 1.25 сат
- **Experience_Level**: нивои искуства су 1, 2 и 3 (почетник, средњи, напредни)
- **Workout_Frequency**: чланови тренирају између 2 и 5 дана недељно

Промена назива колона
---------------------

Да би код био прегледнији и лакши за читање, уклањамо јединице мере из назива колона. На пример, уместо ``Weight (kg)`` користимо само ``Weight``.

.. code-block:: python
    :linenos:

    data = data.rename(columns={
        "Weight (kg)": "Weight",
        "Height (m)": "Height",
        "Session_Duration (hours)": "Session_Duration",
        "Water_Intake (liters)": "Water_Intake",
        "Workout_Frequency (days/week)": "Workout_Frequency"
    })

Овим смо завршили иницијално учитавање и преглед података. У наредним поглављима детаљније ћемо анализирати сваки атрибут, њихове везе и припремити податке за изградњу предиктивних модела.
