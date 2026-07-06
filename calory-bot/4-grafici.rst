.. _grafici:

Истраживачка анализа и визуелизација података
=============================================

Након што смо учитали податке и разумели структуру атрибута, следећи корак је **истраживачка анализа података** (*Exploratory Data Analysis - EDA*). Овај процес подразумева визуелизацију дистрибуција, идентификацију аномалија и разумевање како се подаци понашају.

Циљ овог погл авља је да детаљно анализирамо сваку променљиву кроз:

- **Хистограме** – који показују дистрибуцију вредности
- **Boxplotove** – који откривају квартиле, медијану и евентуалне изузетке
- **Barplotове** – за категоријске променљиве

Анализа нумеричких променљивих
------------------------------

Како се код не би понављао, за сваку нумеричку променљиву ћемо приказати и хистограм и boxplot помоћу исте функције, а затим извући закључке на основу визуелизација. Функција ``sns.histplot()`` из библиотеке *Seaborn* ће нам помоћи да видимо расподелу података, док ће ``sns.boxplot()`` открити евентуалне изузетке (енг. *outliers*) – вредности које значајно одскачу од остатка података.

На основу хистограма можемо:

- Уочити да ли су подаци приближно нормално распоређени,
- Видети да ли постоје старосне групе које доминирају,
- Идентификовати могуће екстремне вредности,

док *Boxplot* даје преглед расподеле нумеричке променљиве и детектује изузетке.

.. code-block:: python
  :linenos:

  def plot_histogram_and_boxplot(data, column, kde=True):
    """
    Plots a histogram and boxplot for the specified column in the dataset.
    
    Parameters:
        data (DataFrame): The dataset containing the column.
        column (str): The name of the column to plot.
    """
    # Create a figure with 2 subplots side by side
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Histogram
    sns.histplot(data=data, x=column, kde=kde, ax=axes[0])
    axes[0].set_title("Histogram")

    # Boxplot
    sns.boxplot(data=data, x=column, ax=axes[1])
    axes[1].set_title("Boxplot")

    # Adjust layout and display
    plt.tight_layout()
    plt.show()


Age (Старост)
~~~~~~~~~~~~~

Хистограм за старост показује како су распоређене старосне групе чланова теретане.

.. code-block:: python
    :linenos:

    plot_histogram_and_boxplot(data, "Age")

.. figure:: images/age.png
    :width: 100%

    Дистрибуција старости чланова и Boxplot старости.

**Закључци**:

- Дистрибуција старости је приближно униформна, са члановима од 18 до 59 година
- Не постоје значајни изузеци (*outlieri*) у годинама чланова
- Највећи број чланова је у распону 25–50 година

Weight (Тежина)
~~~~~~~~~~~~~~~

Анализа телесне тежине је кључна за разумевање потрошње калорија, јер теже особе обично троше више енергије при истој активности.

.. figure:: images/weight.png
    :width: 100%

    Дистрибуција тежине чланова и Boxplot тежине.

**Провера екстремних вредности**:

.. code-block:: python
    :linenos:

    # Издвајање чланова са тежином већом од 129 kg
    data[data["Weight"] > 129]

**Закључци**:

- Тежина варира од 40 до 129.9 kg
- Дистрибуција показује широк распон, што одговара разноликој популацији
- Екстремно тешки чланови (>129 kg) постоје, али су ретки – потребна је провера да ли су то реалне вредности

Height (Висина)
~~~~~~~~~~~~~~~

.. figure:: images/height.png
    :width: 100%

    Дистрибуција висине чланова и Boxplot висине.

**Закључци**:

- Висина варира између 1.5 и 2.0 метара
- Дистрибуција је приближно нормална
- Нема екстремних вредности које би указивале на грешке у подацима

Max_BPM, Avg_BPM, Resting_BPM (Срчани откуцаји)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Кардиоваскуларни параметри су кључни индикатори интензитета тренинга. На сликама испод је приказана дистрибуција срчаних откуцаја (Max_BPM, Avg_BPM, Resting_BPM) и Boxplot за сваки параметар.

.. figure:: images/avg_bpm.png
    :width: 100%

.. figure:: images/max_bpm.png
    :width: 100%

.. figure:: images/resting_bpm.png
    :width: 100%

**Закључци**:

- Max_BPM (160-199): Показује да су тренинзи били интензивни
- Avg_BPM (120-169): Просечан пулс указује на умерене до високе интензитете
- Resting_BPM (50-74): Нижи мирни пулс код неких чланова указује на добру кондицију

Session_Duration (Трајање тренинга)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python
    :linenos:

    sns.histplot(data, x="Session_Duration")
    plt.title("Дистрибуција трајања тренинга")
    plt.xlabel("Трајање (сати)")
    plt.ylabel("Број тренинга")
    plt.show()

**Закључци**:

- Већина тренинга траје између 1 и 1.5 сат
- Краће сесије (0.5 сата) и дуже сесије (2 сата) су ређе

Fat_Percentage (Проценат телесне масти)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python
    :linenos:

    sns.histplot(data, x="Fat_Percentage")
    plt.title("Дистрибуција процента телесне масти")
    plt.xlabel("Проценат масти (%)")
    plt.show()

**Закључци**:

- Проценат масти варира од 10% до 35%
- Дистрибуција је равномерна, покривајући све типове телесне конституције

Water_Intake (Унос воде)
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python
    :linenos:

    sns.histplot(data, x="Water_Intake")
    plt.title("Дистрибуција уноса воде")
    plt.xlabel("Унос воде (литара)")
    plt.show()

BMI (Индекс телесне масе)
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python
    :linenos:

    sns.histplot(data, x="BMI")
    plt.title("Дистрибуција BMI")
    plt.xlabel("BMI")
    plt.show()

    sns.boxplot(data, x="BMI")
    plt.title("Boxplot BMI")
    plt.xlabel("BMI")
    plt.show()

**Провера екстремних вредности**:

.. code-block:: python
    :linenos:

    # Чланови са BMI већим од 42
    data[data["BMI"] > 42]

**Закључци**:

- BMI варира од 12.32 (потхрањеност) до 49.84 (екстремна гојазност)
- Већина чланова спада у категорије "нормална тежина" и "прекомерна тежина"
- Екстремни BMI (>42) су ретки али реални

Calories_Burned (Сагорене калорије)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Ово је **циљна променљива** коју желимо да предвидимо.

.. code-block:: python
    :linenos:

    sns.histogram(data, x="Calories_Burned")
    plt.title("Дистрибуција сагорених калорија")
    plt.xlabel("Калорије")
    plt.ylabel("Број тренинга")
    plt.show()

    sns.boxplot(data, x="Calories_Burned")
    plt.title("Boxplot сагорених калорија")
    plt.xlabel("Калорије")
    plt.show()

**Закључци**:

- Сагорене калорије варирају од 303 до 1783 по сесији
- Просечна вредност је 964 калорија
- Широк распон указује на различите типове и интензитете тренинга

Анализа категоријских променљивих
---------------------------------

Gender (Пол)
~~~~~~~~~~~~

Barplot показује расподелу чланова по полу.

.. code-block:: python
    :linenos:

    sns.barplot(x=data["Gender"].value_counts().index,
                y=data["Gender"].value_counts().values,
                color="red")
    plt.title("Расподела чланова по полу")
    plt.xlabel("Пол")
    plt.ylabel("Број чланова")
    plt.show()

**Закључци**:

- Приказује да ли је датасет балансиран по полу
- Ако постоји дисбаланс, то може утицати на перформансе модела

Workout_Type (Тип тренинга)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python
    :linenos:

    sns.barplot(x=data["Workout_Type"].value_counts().index,
                y=data["Workout_Type"].value_counts().values,
                color="yellow")
    plt.title("Расподела типова тренинга")
    plt.xlabel("Тип тренинга")
    plt.ylabel("Број чланова")
    plt.show()

**Објашњење**:

- ``value_counts()`` броји учесталост сваке категорије
- ``.index`` враћа називе типова тренинга (Cardio, Strength, Yoga, HIIT, CrossFit)
- ``.values`` враћа број чланова за сваку категорију

**Закључци**:

- Највиши стубац показује најпопуларнији тип тренинга
- Равномерна расподела значи да су различити типови подједнако заступљени
- Ако један тип доминира, то може утицати на модел

Workout_Frequency (Учесталост тренинга)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python
    :linenos:

    sns.barplot(x=data["Workout_Frequency"].value_counts().index,
                y=data["Workout_Frequency"].value_counts().values,
                color="green")
    plt.title("Учесталост тренинга недељно")
    plt.xlabel("Број дана недељно")
    plt.ylabel("Број чланова")
    plt.show()

**Закључци**:

- Категорије су 2, 3, 4 и 5 дана недељно
- Највиши стубац показује најчешћу фреквенцију
- Већина чланова тренира 3–4 пута недељно

Experience_Level (Ниво искуства)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python
    :linenos:

    sns.barplot(x=data["Experience_Level"].value_counts().index,
                y=data["Experience_Level"].value_counts().values,
                color="orange")
    plt.title("Ниво искуства чланова")
    plt.xlabel("Ниво (1=почетник, 2=средњи, 3=напредни)")
    plt.ylabel("Број чланова")
    plt.show()

**Закључци**:

- Ако већина чланова спада у "Beginner" (1), потребни су програми за почетнике
- Ако има много "Advanced" (3), потребна је напреднија опрема
- Равномерна расподела значи разноврсну базу чланова

Статистичка провера дистрибуција
--------------------------------

Поред визуелне анализе, важно је и статистички проверити карактеристике дистрибуција.

Провера нормалности дистрибуције
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Користимо **Shapiro-Wilk тест** за проверу да ли су подаци нормално распоређени. Ово је важно јер многи статистички тестови и регресиони модели претпостављају нормалност.

.. code-block:: python
    :linenos:

    from scipy import stats

    # Тестирамо нормалност кључних нумеричких променљивих
    features_to_test = ["Age", "Weight", "Height", "BMI", "Calories_Burned",
                        "Max_BPM", "Avg_BPM", "Resting_BPM", "Session_Duration"]

    print("Shapiro-Wilk тест нормалности:")
    print("="*70)
    print(f"{'Обележје':<25s} {'W-статистика':<15s} {'p-вредност':<15s} {'Нормално?'}")
    print("-"*70)

    for feature in features_to_test:
        w_stat, p_value = stats.shapiro(data[feature])
        is_normal = "Да" if p_value > 0.05 else "Не"
        print(f"{feature:<25s} {w_stat:>8.4f}        {p_value:>10.4f}      {is_normal}")

    print("="*70)
    print("\nИнтерпретација:")
    print("  p > 0.05: Подаци су приближно нормално распоређени")
    print("  p < 0.05: Подаци НИСУ нормално распоређени")
    print("="*70)

**Објашњење:**

- **Shapiro-Wilk тест**: H:sub:`0` (нулта хипотеза) је да су подаци нормално распоређени
- **p > 0.05**: Не можемо одбацити H:sub:`0` |arrow| подаци су вероватно у нормалној расподели.
- **p < 0.05**: Одбацујемо H:sub:`0` |arrow| подаци нису нормално распоређени

**Напомена:** За велике узорке (n > 50), Shapiro-Wilk тест може бити превише осетљив и одбацити нормалност чак и за приближно нормалне дистрибуције. У том случају, визуелна провера (хистограм, Q-Q plot) је важнија.

Chi-Square тест за категоријске променљиве
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

За категоријске променљиве проверавамо да ли су категорије равномерно распоређене или постоји статистички значајна разлика у фреквенцијама.

.. code-block:: python
    :linenos:

    from scipy.stats import chisquare

    # Тестирамо Gender
    print("\nChi-Square тест за Gender:")
    print("-"*50)
    gender_counts = data["Gender"].value_counts()
    chi2_stat, p_value = chisquare(gender_counts.values)
    print(f"Расподела: {dict(gender_counts)}")
    print(f":math:`\chi^2` статистика: {chi2_stat:.4f}")
    print(f"p-вредност: {p_value:.4f}")

    if p_value < 0.05:
        print("|arrow| Постоји статистички значајна разлика у броја мушкараца и жена.")
    else:
        print("|arrow| Нема статистички значајне разлике (приближно је балансирано).")

    # Тестирамо Workout_Type
    print("\nChi-Square тест за Workout_Type:")
    print("-"*50)
    workout_counts = data["Workout_Type"].value_counts()
    chi2_stat_wt, p_value_wt = chisquare(workout_counts.values)
    print(f"Расподела: {dict(workout_counts)}")
    print(f":math:`\chi^2` статистика: {chi2_stat_wt:.4f}")
    print(f"p-вредност: {p_value_wt:.4f}")

    if p_value_wt < 0.05:
        print("|arrow| Типови тренинга НИСУ равномерно распоређени.")
    else:
        print("|arrow| Типови тренинга су приближно равномерно распоређени.")

    # Тестирамо Experience_Level
    print("\nChi-Square тест за Experience_Level:")
    print("-"*50)
    exp_counts = data["Experience_Level"].value_counts()
    chi2_stat_exp, p_value_exp = chisquare(exp_counts.values)
    print(f"Расподела: {dict(exp_counts)}")
    print(f":math:`\chi^2` статистика: {chi2_stat_exp:.4f}")
    print(f"p-вредност: {p_value_exp:.4f}")

    if p_value_exp < 0.05:
        print("|arrow| Нивои искуства НИСУ равномерно распоређени.")
    else:
        print("|arrow| Нивои искуства су приближно равномерно распоређени.")

**Интерпретација Chi-Square теста:**

- **H:sub:`0` (нулта хипотеза)**: Све категорије су једнако заступљене
- **p < 0.05**: Одбацујемо H:sub:`0` |arrow| постоји статистички значајна разлика у фреквенцијама
- **p > 0.05**: Не можемо одбацити H:sub:`0` |arrow| категорије су приближно равномерно распоређене

Провера outliera: Z-score метода
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Поред визуелне провере (boxplotови), можемо користити **Z-score** метод за идентификацију outliera.

.. code-block:: python
    :linenos:

    from scipy.stats import zscore

    # Рачунамо Z-scores за нумеричке променљиве
    numeric_features = data.select_dtypes(include=[np.number])

    # Рачунамо Z-scores
    z_scores = np.abs(zscore(numeric_features, nan_policy='omit'))

    # Outlieri су вредности са |Z| > 3
    outliers_mask = (z_scores > 3)

    print("\nБрој outliera по обележју (Z-score метода, |Z| > 3):")
    print("="*60)

    for idx, column in enumerate(numeric_features.columns):
        n_outliers = outliers_mask.iloc[:, idx].sum()
        pct_outliers = (n_outliers / len(data)) * 100
        print(f"{column:<30s}: {n_outliers:4d} ({pct_outliers:5.2f}%)")

    print("="*60)
    print("\nИнтерпретација:")
    print("  |Z| > 3: Вредност је екстремно далеко од просека (> 3 стандардне девијације)")
    print("  Мали број outliera (< 1%) је уобичајен и прихватљив")
    print("="*60)

**Шта је Z-score:**

- Z-score мери колико је нека вредност удаљена од просека изражено у стандардним девијацијама
- :math:`|Z| > 3` значи да је вредност изузетно далеко од просека (мање од 0.3% података)

Резиме истраживачке анализе
---------------------------

На основу визуелизација можемо закључити:

✓ **Нема недостајућих вредности** – сви атрибути су потпуни

✓ **Изузеци постоје али су ретки** – екстремне вредности у тежини и BMI су реалне (нпр. веома тешки чланови или гојазни)

✓ **Дистрибуције су разноврсне** – различити типови тренинга, нивои искуства и физичке карактеристике

✓ **Циљна променљива (Calories_Burned) показује широк распон** – од 303 до 1783 калорија, што је добро за моделирање

У наредном поглављу анализираћемо **везе између променљивих** и идентификовати које обележје највише утиче на потрошњу калорија.
