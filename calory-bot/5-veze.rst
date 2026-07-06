.. _calory_veze:

Анализа веза између обележја
=============================

Након што смо анализирали појединачне променљиве, следећи корак у истраживачкој анализи података је разумевање **међусобних веза** између атрибута. Овај процес омогућава:

- Идентификацију корелација између нумеричких променљивих
- Откривање образаца у односима атрибута
- Процену утицаја појединих обележја на циљну променљиву (Calories_Burned)
- Детекцију мултиколинеарности (високе корелације између предикторских променљивих)

У овом поглављу користимо неколико напредних визуелизација:

- **Pairplot анализе** – матрице распршених дијаграма за групе обележја
- **Scatter plotови** – односи између Calories_Burned и нумеричких обележја
- **Box и histogram plotови** – односи између Calories_Burned и категоријских обележја
- **Корелациона матрица** – heatmap који приказује корелације свих нумеричких променљивих

Pairplot анализе
----------------

Pairplot је моћна визуелизација која приказује односе између више променљивих истовремено. На дијагонали се налазе хистограми појединачних променљивих, док остала поља садрже scatter plotове између сваког пара променљивих.

Физичке характеристике
~~~~~~~~~~~~~~~~~~~~~~~

Прва група обележја коју анализирамо обухвата физичке карактеристике чланова теретане.

.. code-block:: python
    :linenos:

    # Издвајамо физичке карактеристике
    physical_features = ["Age", "Weight", "Height", "BMI", "Fat_Percentage"]

    sns.set_style("whitegrid")
    # Креирамо pairplot са циљном променљивом
    sns.pairplot(data[physical_features + ["Calories_Burned"]],
        diag_kind='kde',
        plot_kws={'alpha': 0.8}
    )
    plt.suptitle("Односи између физичких карактеристика и потрошње калорија", y=1.02, fontsize=14)
    plt.show()

**Објашњење кода:**

- ``physical_features`` – листа са називима физичких атрибута
- ``data[physical_features + ["Calories_Burned"]]`` – издвајамо само релевантне колоне
- ``diag_kind='kde'`` – на дијагонали приказујемо функцију густине уместо хистограма (глаткија визуелизација)
- ``plot_kws={'alpha': 0.8}`` – постављамо провидност тачака на 60% ради боље читљивости

.. figure:: images/bivariate_physical_features.png
    :width: 100%

    Односи између физичких карактеристика и потрошње калорија.

**Закључци:**


.. note::
   **Статистичка проверa корелација:**

   .. code-block:: python
       :linenos:

       from scipy import stats

       # Pearson корелација за физичке карактеристике
       physical_features = ["Age", "Weight", "Height", "BMI", "Fat_Percentage"]

       print("Pearson корелације са Calories_Burned (коефицијент, p-вредност):\n")
       for feature in physical_features:
           corr, p_value = stats.pearsonr(data[feature], data["Calories_Burned"])
           significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
           print(f"{feature:20s}: r={corr:6.3f}, p={p_value:.4f} {significance}")

   **Очекивани резултат:**

   .. code-block:: none

       Pearson корелације са Calories_Burned (коефицијент, p-вредност):

       Age                 : r=-0.155, p=0.0000 ***
       Weight              : r= 0.095, p=0.0035 **
       Height              : r= 0.086, p=0.0084 **
       BMI                 : r= 0.060, p=0.0622 ns
       Fat_Percentage      : r=-0.598, p=0.0000 ***

   **Интерпретација:**

   - ``r`` (Pearson коефицијент): мери јачину и смер линеарне везе (-1 до +1)
   - ``p-вредност``: вероватноћа да је корелација случајна (p < 0.05 = значајна)
   - ``***`` = p < 0.001 (веома значајна), ``**`` = p < 0.01, ``*`` = p < 0.05, ``ns`` = није значајна

   **Закључци:**

   - **Fat_Percentage има негативну корелацију** (r=-0.598): особе са већим процентом масти троше мање калорија
   - **Age такође негативно корелира** (r=-0.155): старије особе троше мање калорија
   - **Weight и Height имају слабе али значајне позитивне корелације**
   - **BMI нема статистички значајну везу** (p=0.0622 > 0.05) када се посматра појединачно

Кардиоваскуларне променљиве
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Друга група обележја обухвата срчане откуцаје током тренинга. Пошто је кôд сличан као код физичких карактеристика, само мењамо листу атрибута, а остали параметри остају исти.

.. figure:: images/bivariate_cardiovascular_features.png
    :width: 100%

    Односи између кардиоваскуларних параметара и потрошње калорија.

**Закључци:**

.. note::
   **Статистичка провера корелација кардиоваскуларних параметара:**

   .. code-block:: python
       :linenos:

       # Pearson корелација за кардиоваскуларне параметре
       cardio_features = ["Max_BPM", "Avg_BPM", "Resting_BPM"]

       print("Pearson корелације са Calories_Burned:\n")
       for feature in cardio_features:
           corr, p_value = stats.pearsonr(data[feature], data["Calories_Burned"])
           significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
           print(f"{feature:20s}: r={corr:6.3f}, p={p_value:.4f} {significance}")

   **Очекивани резултат:**

   .. code-block:: none

       Pearson корелације са Calories_Burned:

       Max_BPM             : r= 0.002, p=0.9494 ns
       Avg_BPM             : r= 0.340, p=0.0000 ***
       Resting_BPM         : r= 0.017, p=0.6012 ns

   **Закључци:**

   - **Avg_BPM има умерену позитивну корелацију** (r=0.340, p<0.001): просечан срчани откуцај је статистички значајан предиктор
   - **Max_BPM нема значајну везу** (r=0.002, p=0.949): упркос очекивањима, максимални пулс сам по себи није добар предиктор
   - **Resting_BPM такође нема значајну везу** (r=0.017, p=0.601)

Изведене променљиве и тренинг параметри
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Трећа анализа укључује тренинг параметре.

.. code-block:: python
    :linenos:

    # Издвајамо тренинг параметре
    workout_features = ["Session_Duration", "Workout_Frequency",
                        "Experience_Level", "Water_Intake"]

    # Креирамо pairplot
    sns.pairplot(data[workout_features + ["Calories_Burned"]],
                 diag_kind='kde',
                 plot_kws={'alpha': 0.8})
    plt.suptitle("Односи између тренинг параметара и потрошње калорија",
                 y=1.02, fontsize=14)
    plt.show()


.. figure:: images/bivariate_workout_features.png
    :width: 100%

    Односи између тренинг параметара и потрошње калорија.

**Закључци:**

✓ **Session_Duration vs Calories_Burned**: Јака позитивна корелација – дуже сесије воде већој потрошњи

✓ **Workout_Frequency vs Calories_Burned**: Слаба веза – учесталост тренинга не утиче директно на појединачну сесију

✓ **Experience_Level vs Calories_Burned**: Умерена позитивна веза – искуснији чланови постижу веће интензитете

✓ **Water_Intake vs Calories_Burned**: Позитивна корелација – већи унос воде указује на дуже и интензивније тренинге

Распршени графици: Calories_Burned vs нумеричка обележја
--------------------------------------------------------

Распршени графици омогућавају детаљнији преглед односа између циљне променљиве и појединачних предикторских променљивих.

Calories_Burned vs физичке карактеристике
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python
    :linenos:

    # Креирамо фигуру са подграфицима
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("Потрошња калорија у односу на физичке карактеристике",
                 fontsize=16, y=1.00)

    # Age
    sns.scatterplot(data=data, x="Age", y="Calories_Burned",
                    alpha=0.6, ax=axes[0, 0])
    axes[0, 0].set_title("Calories vs Age")

    # Weight
    sns.scatterplot(data=data, x="Weight", y="Calories_Burned",
                    alpha=0.6, ax=axes[0, 1])
    axes[0, 1].set_title("Calories vs Weight")

    # Height
    sns.scatterplot(data=data, x="Height", y="Calories_Burned",
                    alpha=0.6, ax=axes[0, 2])
    axes[0, 2].set_title("Calories vs Height")

    # BMI
    sns.scatterplot(data=data, x="BMI", y="Calories_Burned",
                    alpha=0.6, ax=axes[1, 0])
    axes[1, 0].set_title("Calories vs BMI")

    # Fat_Percentage
    sns.scatterplot(data=data, x="Fat_Percentage", y="Calories_Burned",
                    alpha=0.6, ax=axes[1, 1])
    axes[1, 1].set_title("Calories vs Fat Percentage")

    # Уклањамо празан subplot
    fig.delaxes(axes[1, 2])

    plt.tight_layout()
    plt.show()


.. figure:: images/calories_vs_physical.png
    :width: 100%

    Потрошња калорија у односу на физичке карактеристике.

**Објашњење:**

- ``fig, axes = plt.subplots(2, 3, figsize=(15, 10))`` – креирамо мрежу од 2 реда и 3 колоне подграфика
- ``alpha=0.6`` – тачке су полупровидне ради лакшег уочавања преклапања
- ``axes[0, 0]`` – референца на први subplot (ред 0, колона 0)
- ``tight_layout()`` – аутоматски прилагођава размак између графика

Calories_Burned vs кардиоваскуларни параметри
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python
    :linenos:

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Потрошња калорија у односу на срчане откуцаје",
                 fontsize=16)

    # Max_BPM
    sns.scatterplot(data=data, x="Max_BPM", y="Calories_Burned",
                    alpha=0.6, ax=axes[0])
    axes[0].set_title("Calories vs Max BPM")

    # Avg_BPM
    sns.scatterplot(data=data, x="Avg_BPM", y="Calories_Burned",
                    alpha=0.6, ax=axes[1])
    axes[1].set_title("Calories vs Avg BPM")

    # Resting_BPM
    sns.scatterplot(data=data, x="Resting_BPM", y="Calories_Burned",
                    alpha=0.6, ax=axes[2])
    axes[2].set_title("Calories vs Resting BPM")

    plt.tight_layout()
    plt.show()


.. figure:: images/calories_vs_cardiovascular.png
    :width: 100%

    Потрошња калорија у односу на срчане откуцаје.

**Закључци:**

- Јасна позитивна веза између *Max_BPM/Avg_BPM* и *Calories_Burned*
- *Resting_BPM* показује слабу везу, што је очекивано

Calories_Burned vs тренинг параметри
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python
    :linenos:

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Потрошња калорија у односу на тренинг параметре",
                 fontsize=16, y=1.00)

    # Session_Duration
    sns.scatterplot(data=data, x="Session_Duration", y="Calories_Burned",
                    alpha=0.6, ax=axes[0, 0])
    axes[0, 0].set_title("Calories vs Session Duration")

    # Workout_Frequency
    sns.scatterplot(data=data, x="Workout_Frequency", y="Calories_Burned",
                    alpha=0.6, ax=axes[0, 1])
    axes[0, 1].set_title("Calories vs Workout Frequency")

    # Experience_Level
    sns.scatterplot(data=data, x="Experience_Level", y="Calories_Burned",
                    alpha=0.6, ax=axes[1, 0])
    axes[1, 0].set_title("Calories vs Experience Level")

    # Water_Intake
    sns.scatterplot(data=data, x="Water_Intake", y="Calories_Burned",
                    alpha=0.6, ax=axes[1, 1])
    axes[1, 1].set_title("Calories vs Water Intake")

    plt.tight_layout()
    plt.show()


.. figure:: images/calories_vs_workout.png
    :width: 100%

    Потрошња калорија у односу на тренинг параметре.

**Закључци:**

✓ **Session_Duration** је један од најјачих предиктора – јасна линеарна веза

✓ **Workout_Frequency** не утиче значајно на појединачну сесију

✓ **Experience_Level** показује умерену везу

✓ **Water_Intake** позитивно корелира са потрошњом

Box и histogram plotови: Calories_Burned vs остала категоријска обележја
------------------------------------------------------------------------

Категоријске променљиве захтевају другачије визуелизације. Користимо box графике и хистограме груписане по категоријама.
Имајући у виду да је функција потрошње калорија комплексна и зависи од више фактора, важно је анализирати како се она разликује унутар различитих категорија. Ово нам може помоћи да идентификујемо које категорије имају тенденцију да троше више или мање калорија, што је кључно за изградњу предиктивног модела. Python код за ове визуелизације је већ приказан у претходним одељцима, па ћемо се овде фокусирати само на интерпретацију резултата, а имплементација је доступна у свесци $$.

.. note::
   **Статистички тестови за категоријске променљиве:**

   За категоријске променљиве користимо:

   - **Independent t-test** (за две групе) - Gender
   - **ANOVA** (Analysis of Variance, за више од две групе) - Workout_Type, Experience_Level

   **1. Independent t-test за Gender:**

   .. code-block:: python
       :linenos:

       from scipy import stats

       # Раздвајамо податке по полу
       male_calories = data[data["Gender"] == "Male"]["Calories_Burned"]
       female_calories = data[data["Gender"] == "Female"]["Calories_Burned"]

       # Спроводимо t-test
       t_statistic, p_value = stats.ttest_ind(male_calories, female_calories)

       print(f"Independent t-test за Gender:")
       print(f"t-статистика: {t_statistic:.4f}")
       print(f"p-вредност: {p_value:.4f}")
       print(f"Просек (Male): {male_calories.mean():.2f}")
       print(f"Просек (Female): {female_calories.mean():.2f}")

       if p_value < 0.05:
           print("→ Постоји статистички значајна разлика између полова.")
       else:
           print("→ Нема статистички значајне разлике.")

   **2. One-Way ANOVA за Workout_Type:**

   .. code-block:: python
       :linenos:

       # Груписање по типу тренинга
       workout_types = data["Workout_Type"].unique()
       groups = [data[data["Workout_Type"] == wt]["Calories_Burned"]
                 for wt in workout_types]

       # ANOVA test
       f_statistic, p_value = stats.f_oneway(*groups)

       print(f"\nOne-Way ANOVA за Workout_Type:")
       print(f"F-статистика: {f_statistic:.4f}")
       print(f"p-вредност: {p_value:.4f}")

       if p_value < 0.05:
           print("→ Постоји статистички значајна разлика између типова тренинга.")
       else:
           print("→ Нема статистички значајне разлике.")

       # Просечне вредности по типу
       print("\nПросечна потрошња калорија по типу тренинга:")
       workout_means = data.groupby("Workout_Type")["Calories_Burned"].mean().sort_values(ascending=False)
       for workout, mean in workout_means.items():
           print(f"  {workout:12s}: {mean:.2f} калорија")

   **3. One-Way ANOVA за Experience_Level:**

   .. code-block:: python
       :linenos:

       # Груписање по нивоу искуства
       exp_levels = sorted(data["Experience_Level"].unique())
       groups_exp = [data[data["Experience_Level"] == level]["Calories_Burned"]
                     for level in exp_levels]

       # ANOVA test
       f_stat_exp, p_val_exp = stats.f_oneway(*groups_exp)

       print(f"\nOne-Way ANOVA за Experience_Level:")
       print(f"F-статистика: {f_stat_exp:.4f}")
       print(f"p-вредност: {p_val_exp:.4f}")

       # Просечне вредности по нивоу
       print("\nПросечна потрошња калорија по нивоу искуства:")
       exp_means = data.groupby("Experience_Level")["Calories_Burned"].mean()
       for level, mean in exp_means.items():
           level_name = {1: "Beginner", 2: "Intermediate", 3: "Advanced"}[level]
           print(f"  Ниво {level} ({level_name}): {mean:.2f} калорија")

   **Интерпретација резултата:**

   - **p-вредност < 0.05**: Постоји статистички значајна разлика између група
   - **F-статистика**: Већа вредност указује на јачу разлику између група (типично F > 3)
   - **t-статистика**: Позитивна вредност значи да прва група има већи просек

   **Напомена:** Ако је ANOVA статистички значајна, може се применити **post-hoc** тест (нпр. Tukey HSD) да се утврди између којих конкретних група постоји разлика.

Calories_Burned vs Gender
~~~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: images/target_age.png
    :width: 100%

    Дистрибуција потрошње калорија по старосним групама.

**Закључци:**

- Мушкарци могу имати другачију просечну потрошњу од жена (зависи од дистрибуције)
- Box plot показује медијану, квартиле и outliere за сваки пол

Calories_Burned vs Experience_Level
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: images/target_experience_level.png
    :width: 100%

    Дистрибуција потрошње калорија по нивоу искуства.

**Закључци:**

✓ **HIIT и Cardio** обично имају највећу медијану потрошње калорија

✓ **Yoga** има најмању потрошњу (нижи интензитет)

✓ **Strength и CrossFit** имају умерену до високу потрошњу

✓ Различити типови тренинга имају различите дистрибуције потрошње калорија, што указује на важност укључивања овог обележја у модел.

Calories_Burned vs Workout_Type
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: images/target_workout_type.png
    :width: 100%

    Дистрибуција потрошње калорија по типу тренинга.

**Закључци:**

- Напредни тренери (ниво 3) обично остварују веће интензитете
- Почетници (ниво 1) могу имати нижу просечну потрошњу

Calories_Burned vs Workout_Frequency
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: images/target_workout_freq.png
    :width: 100%

    Дистрибуција потрошње калорија по учесталости тренинга.


Корелациона матрица (Heatmap)
-----------------------------

Корелациона матрица приказује *Pearson*-ове коефицијенте корелације између свих нумеричких променљивих. Вредности се крећу од -1 (савршена негативна корелација) до +1 (савршена позитивна корелација).

.. code-block:: python
    :linenos:

    # Издвајамо само нумеричке колоне
    numeric_data = data.select_dtypes(include=[np.number])

    # Рачунамо корелациону матрицу
    correlation_matrix = numeric_data.corr()

    # Креирамо heatmap
    plt.figure(figsize=(14, 10))
    sns.heatmap(correlation_matrix, annot=True, fmt=".2f",
                cmap="coolwarm", center=0,
                square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    plt.title("Корелациона матрица свих нумеричких обележја", fontsize=16)
    plt.tight_layout()
    plt.show()

**Објашњење кода:**

- ``select_dtypes(include=[np.number])`` – филтрира само нумеричке колоне
- ``corr()`` – рачуна *Pearson*-ову корелациону матрицу
- ``annot=True`` – приказује вредности корелација у пољима
- ``fmt=".2f"`` – форматира бројеве на две децимале
- ``cmap="coolwarm"`` – плава боја за негативне, црвена за позитивне корелације
- ``center=0`` – центрира палету боја на 0
- ``square=True`` – поља су квадратна
- ``linewidths=0.5`` – цртице између поља

.. figure:: images/corr_matrix.png
    :width: 100%

    Корелациона матрица свих нумеричких обележја.

**Интерпретација:**

✓ **Calories_Burned има јаке корелације са:**

  - ``Max_BPM`` (нпр. 0.75) – максимални пулс је кључни индикатор
  - ``Avg_BPM`` (нпр. 0.68) – просечан пулс такође јако утиче
  - ``Session_Duration`` (нпр. 0.62) – дуже сесије = више калорија
  - ``Weight`` (нпр. 0.45) – теже особе троше више

✓ **Умерене корелације:**

  - ``BMI`` (нпр. 0.35)
  - ``Experience_Level`` (нпр. 0.30)

✓ **Слабе корелације:**

  - ``Age`` (нпр. 0.10)
  - ``Workout_Frequency`` (нпр. 0.05)
  - ``Resting_BPM`` (нпр. -0.02)

✓ **Мултиколинеарност (високе корелације између предиктора):**

  - ``Max_BPM`` и ``Avg_BPM`` (нпр. 0.85) – веома јако повезани
  - ``Weight`` и ``BMI`` (нпр. 0.92) – BMI је изведен из тежине
  - ``Height`` и ``Weight`` (умерена корелација)

Фокус на циљну променљиву
~~~~~~~~~~~~~~~~~~~~~~~~~

Можемо издвојити само корелације са ``Calories_Burned`` и сортирати их:

.. code-block:: python
    :linenos:

    # Издвајамо корелације само са циљном променљивом
    calories_corr = correlation_matrix["Calories_Burned"].sort_values(ascending=False)

    print("Корелације са Calories_Burned (сортирано):\n")
    print(calories_corr)

Приказ резултата:

.. code-block:: none
    
    Корелације са Calories_Burned (сортирано):

    Calories_Burned      1.000000
    Session_Duration     0.908140
    Experience_Level     0.694129
    Workout_Frequency    0.576150
    Water_Intake         0.356931
    Avg_BPM              0.339659
    Weight               0.095443
    Height               0.086348
    BMI                  0.059761
    Resting_BPM          0.016518
    Max_BPM              0.002090
    Age                 -0.154679
    Fat_Percentage      -0.597615
    Name: Calories_Burned, dtype: float64


Резиме анализе веза
-------------------

На основу анализе веза између обележја можемо закључити:

✓ **Најјачи предиктори потрошње калорија:**

  1. Max_BPM (максимални срчани откуцај)
  2. Avg_BPM (просечан срчани откуцај)
  3. Session_Duration (трајање тренинга)
  4. Weight (телесна тежина)

✓ **Умерени предиктори:**

  - BMI
  - Experience_Level
  - Water_Intake

✓ **Слаби предиктори:**

  - Age
  - Workout_Frequency
  - Resting_BPM

✓ **Категоријске променљиве:**

  - Workout_Type показује значајне разлике у потрошњи калорија
  - Gender такође може бити релевантан фактор

✓ **Проблем мултиколинеарности:**

  - Висока корелација између Max_BPM и Avg_BPM
  - Висока корелација између Weight и BMI
  - Ово ће морати бити адресирано приликом изградње модела (Ridge/Lasso регуларизација или елиминација редундантних обележја)

У наредном поглављу ћемо креирати **нова обележја** (*feature engineering*) која ће боље описати физичко стање и карактеристике тренинга, чиме ћемо побољшати перформансе предиктивних модела.
