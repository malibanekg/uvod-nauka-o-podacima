.. _podaci:

Скуп података
================================

Учитавање података
------------------------

Да бисмо могли да радимо анализу података, потребно је укључити одговарајуће библиотеке. Python има огроман број пакета који проширују његове могућности, а у анализи података најчешће користимо следеће:

pandas  – омогућава рад са табеларним подацима кроз ДатаФраме структуру,

numpy – библиотека за рад са нумеричким подацима и векторизоване операције,

matplotlib и seaborn – алати за цртање графика и визуелну презентацију резултата,

scikit-learn – пакет за припрему података, поделу на тренинг/тест скуп, изградњу и евалуацију модела,

statsmodels – користи се за напредније статистичке тестове и регресионе моделе,

joblib и pickle – служе за чување обучених модела, како бисмо их касније поново учитали,

warnings – омогућава да уклонимо сувишне поруке упозорења које би могле да сметају читању излаза.

На крају, креира се и објекат за стандардизацију података (StandardScaler) који ће се касније користити за скалирање нумеричких променљивих.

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


Подаци које ћемо анализирати налазе се у фајлу gym_members_exercise_tracking.csv.
Они се учитавају помоћу функције read_csv из библиотеке pandas, која креира DataFrame објекат. DataFrame можемо посматрати као табелу, сличну Excel табели, где редови представљају посматрања (нпр. чланове теретане), а колоне њихове карактеристике (године, тежина, висина и сл.).

Одмах након учитавања података, једноставно исписујемо DataFrame да бисмо добили преглед садржаја и првих неколико редова табеле.

.. code-block:: python
    :linenos:

    data = pd.read_csv("gym_members_exercise_tracking.csv")
    data
    
Show data -- solve

Основне информације о скупу података
------------------------

Пре него што пређемо на детаљну анализу, важно је да разумемо основну структуру података.
Позивањем методе info() добијамо следеће информације:

број редова и колона у датасету,

називе колона,

тип података у свакој колони (нпр. целобројни, децимални или текстуални),

број недостајућих вредности (нулл) по колонама.

Овај преглед нам омогућава да одмах уочимо потенцијалне проблеме, попут недостајућих података или погрешних типова вредности.

data.info()

Show data $$

Метода `describe()` пружа основне дескриптивне статистике за нумеричке променљиве у датасету.
За сваку колону добијамо:

count – број посматрања,

mean – аритметичку средину,

std – стандардну девијацију,

min i max – минималну и максималну вредност,

25%, 50%, 75% – квартиле (медијана и границе интерквартилног распона).

На основу ових статистика можемо стећи почетни утисак о расподели података и идентификовати могуће екстремне вредности.

data.describe()
Show $$
////////////////////

Визуелизација дистрибуције старости

Да бисмо боље разумели структуру података, корисно је користити визуелизацију.
Хистограм за променљиву Age приказује како су распоређене старосне групе чланова теретане. На основу хистограма можемо:

уочити да ли су подаци приближно нормално распоређени,

видети да ли постоје старосне групе које доминирају у скупу података,

идентификовати могуће екстремне вредности (нпр. неуобичајено младе или старе чланове).

Овако добијамо интуитивнији осећај о томе како се вредности мењају, што је често лакше уочити него кроз саме бројке.

sns.histplot(data, x = "Age")
plt.show()


Након хистограма, следећи корак је анализа старосне расподеле помоћу boxplot-а.
Boxplot (или "дијаграм кутије") је визуализација која приказује:

медијану (средишњу вредност),

доњи и горњи квартил (25% и 75% расподеле),

распон вредности унутар нормалног опсега,

евентуалне оутлиере – вредности које значајно одскачу од остатка података.

На овај начин можемо јасно уочити да ли у подацима о старости постоје екстремно млади или екстремно стари чланови, који се разликују од главне популације.


sns.boxplot(data, x = "Age")
plt.show()


Domaci $$:

sns.histplot(data, x = "Weight (kg)")
plt.show()

sns.boxplot(data, x = "Weight (kg)")
plt.show()


////////////////////////

data[data["Weight (kg)"] > 129] 

Након што смо боxплотом уочили постојање могућих оутлиера, следећи корак је њихово издвајање.
У овом случају, издвајају се сви чланови чија је телесна тежина већа од 129 кг.
На овај начин:

можемо проверити да ли су то реалне вредности или грешке у уносу података,

можемо одлучити да ли ће овакви подаци остати у скупу или ће бити уклоњени, зависно од циљева анализе.

Овај поступак је пример како се ради контрола квалитета података пре озбиљније статистичке и моделарске обраде.

////////////////////

sns.histplot(data, x = "Height (m)")
plt.show()

Дистрибуција висине чланова теретане – помаже да се уоче типичне вредности и евентуалне грешке у уносу података.


Domaci za: Avg_BPM, Resting_BPM, Session_Duration (hours), Fat_Percentage, Water_Intake (liters), BMI

FIltriranje outliers:

data[data["BMI"] > 42]

////////

sns.barplot(x=data["Gender"].value_counts().index, 
            y=data["Gender"].value_counts().values, 
            color="red")
plt.show()

За разлику од претходних визуелизација које су се бавиле нумеричким променљивама (године, тежина, висина), сада анализирамо категоријску променљиву – тип тренинга који чланови теретане најчешће практикују.

Код за цртање барплота изгледа овако:

sns.barplot(
    x=data["Workout_Type"].value_counts().index, 
    y=data["Workout_Type"].value_counts().values, 
    color="yellow"
)
plt.show()

Објашњење кода

data["Workout_Type"].value_counts() броји колико пута се свака категорија (тип тренинга) појављује у датасету.

.index враћа називе категорија (нпр. "Cardio", "Strength", "Yoga"...).

.values враћа број чланова за сваку категорију.

sns.barplot(...) прави стубичасти дијаграм где су на X-оси типови тренинга, а на Y-оси број чланова.

Аргумент color="yellow" једноставно мења боју стубића да би граф био прегледнији.

Шта видимо из графика?

Стубичасти дијаграм јасно показује учесталост различитих типова тренинга. На основу њега можемо донети неколико закључака:

Најчешћи тип тренинга – Стубац са највећом висином означава најпопуларнији тренинг међу члановима. Ако је то, рецимо, "Cardio", закључујемо да већина чланова преферира кардио активности.

Најређи тип тренинга – Стубац са најмањом висином показује који тренинзи су најмање заступљени (нпр. "Yoga" ili "CrossFit").

Равномерност расподеле – Ако су стубци приближно исте висине, можемо рећи да је расподела тренинга уравнотежена; ако један стубац значајно доминира, онда постоји јака преференција чланова ка одређеној активности.

Barplot нам омогућава да на једноставан начин сагледамо структуру категоријских података и да идентификујемо најпопуларније и најмање популарне типове тренинга. Ове информације су драгоцене, јер теретана може на основу њих планирати распоред тренера, просторија или додатних ресурса (нпр. ако већина ради кардио, можда је потребно набавити више трака за трчање).

///////
Učestalost treninga nedeljno – barplot
sns.barplot(
    x=data["Workout_Frequency (days/week)"].value_counts().index, 
    y=data["Workout_Frequency (days/week)"].value_counts().values, 
    color="green"
)
plt.show()

Објашњење

Овде анализирамо колико често чланови тренирају током недеље. Категорије на X-оси (нпр. 1 дан, 2 дана, … 7 дана) представљају учесталост, а висина стубца показује колико чланова спада у сваку групу.

Закључци

Највиши стубац показује најчешћи број дана када чланови долазе у теретану.

Ако већина чланова тренира 3–4 пута недељно, то се може сматрати оптималним режимом вежбања.

Ако постоје екстремне вредности (нпр. тренирање сваки дан), треба проверити да ли су то реални подаци или оутлиери.

Ове информације су драгоцене за теретану, јер указују на то како распоредити ресурсе и капацитете у току недеље.

///////
Nivo iskustva članova – barplot
sns.barplot(
    x=data["Experience_Level"].value_counts().index, 
    y=data["Experience_Level"].value_counts().values, 
    color="orange"
)
plt.show()


Објашњење

Овим графом анализирамо категоријску променљиву Experience_Level, која означава ниво искуства чланова (нпр. почетник, средњи ниво, напредни).

Закључци

Ако већина чланова спада у "Beginner", теретани је можда потребно више уводних програма и инструктора за основне вежбе.

Ако има доста "Advanced" чланова, то може указивати да су потребни сложенији тренинзи и напреднија опрема.

Равномерна расподела би значила да теретана има шаролику базу чланова, па програм мора бити разноврстан.

/////////

Calories_Burned

Domaci $$ da li postoje outliers


/////

.. code-block:: python
    :linenos:

    data = data.rename(columns={
        "Weight (kg)": "Weight",
        "Height (m)": "Height",
        "Session_Duration (hours)": "Session_Duration",
        "Water_Intake (liters)": "Water_Intake",
        "Workout_Frequency (days/week)": "Workout_Frequency"
    })


.. code-block:: python
    :linenos:

    data["Ex_Level_Workout_Freq"] = data["Experience_Level"] * data["Workout_Frequency"]
    data["VO2_Max"] = 15.3 * (data["Max_BPM"] / data["Resting_BPM"])
    data["HRR"] = data["Max_BPM"] - data["Resting_BPM"]
    data["Water_Intake_Session_Duration"] = data["Water_Intake"] / data["Session_Duration"]
    data["Fat_In_Kg"] = data["Weight"] * data["Fat_Percentage"] / 100
    data["BMI_Label"] = ["Underweight" if bmi < 18.5 else 
                        "Normal weight" if 18.5 <= bmi < 25 else 
                        "Overweight" if 25 <= bmi < 30 else 
                        "Obese" for bmi in data["BMI"]]
    data["Session_Duration_Workout_Frequency"] = data["Session_Duration"] * data["Workout_Frequency"]


Kreiranje izvedenih promenljivih (Feature Engineering)

У овој ћелији се из постојећих података рачунају нове променљиве које могу бити корисне за анализу и моделирање. Тај поступак се назива feature engineering – процес стварања додатних информација из постојећег скупа података.


data["Ex_Level_Workout_Freq"] = data["Experience_Level"] * data["Workout_Frequency"]


🔹 Комбинује ниво искуства и учесталост тренинга.
Идеја: члан са већим искуством и већом учесталошћу тренинга може имати другачији физички профил од почетника који тренира повремено.

data["VO2_Max"] = 15.3 * (data["Max_BPM"] / data["Resting_BPM"])


🔹 Рачуна процену максималне потрошње кисеоника (VO₂ Max) на основу пулса у мировању и максималног пулса.
VO₂ Max је стандардна мера кардиореспираторне издржљивости – што је већа вредност, то је боља физичка спремност.

data["HRR"] = data["Max_BPM"] - data["Resting_BPM"]


🔹 Рачуна Heart Rate Reserve (HRR), тј. резерву пулса.
Ова вредност се користи у фитнесу и медицини за одређивање зона интензитета тренинга. Већа резерва значи да особа може постићи већи опсег оптерећења током тренинга.

data["Water_Intake_Session_Duration"] = data["Water_Intake"] / data["Session_Duration"]


🔹 Израчунава количину воде попијене по јединици времена тренинга.
Може указати на навике хидрације током вежбања и евентуалне аномалије (нпр. превише или премало уноса течности у односу на трајање сесије).

data["Fat_In_Kg"] = data["Weight"] * data["Fat_Percentage"] / 100


🔹 Израчунава количину масног ткива у килограмима.
Ово је прецизнија мера од самог процента телесне масти, јер узима у обзир и укупну тежину.

data["BMI_Label"] = ["Underweight" if bmi < 18.5 else 
                     "Normal weight" if 18.5 <= bmi < 25 else 
                     "Overweight" if 25 <= bmi < 30 else 
                     "Obese" for bmi in data["BMI"]]


🔹 На основу вредности BMI (Body Mass Index) креира се категоријска променљива која разврстава особе у групе: потхрањени, нормална тежина, прекомерна тежина и гојазни.
Ово је стандардна класификација према светским здравственим смерницама (WHO).

data["Session_Duration_Workout_Frequency"] = data["Session_Duration"] * data["Workout_Frequency"]


🔹 Рачуна укупно време проведено у тренингу недељно (трајање једне сесије × број тренинга недељно).
Ова променљива даје бољу представу о укупном физичком оптерећењу члана, него када се посматра само трајање једне сесије или само број дана у недељи.

Закључак

Ова ћелија значајно обогаћује датасет. Уместо да користимо само основне податке (тежина, висина, пулс), уводе се нове изведене варијабле које боље описују физичко стање и навике чланова. Такве променљиве често побољшавају перформансе предиктивних модела, јер додају контекст и нове димензије у анализи.

NOVI GRAFICI:

Nakon kreiranja novih promenljivih, slede tri „velika“ grafika – svaki je pairplot, tj. matrica grafika rasipanja koja pomaže da vizuelno sagledamo odnose između više promenljivih odjednom. Evo objašnjenja u stilu praktikuma:

.. code-block:: python
    :linenos:

    data1 = data[["Age", "Weight", "Height", "BMI", "Fat_Percentage","Calories_Burned"]]
    sns.set_style("whitegrid")
    sns.pairplot(data1)
    plt.show()

Objašnjenje

Ovaj grafikon prikazuje međusobne odnose između osnovnih fizičkih karakteristika članova (godine, težina, visina, BMI, procenat masti) i kalorija potrošenih tokom treninga.
Na dijagonali se nalaze histogrami svake promenljive, dok se izvan dijagonale nalaze scatter plotovi koji prikazuju parove promenljivih.

Zaključci

BMI i procenat masti su u pozitivnoj korelaciji – što je veći BMI, veći je i procenat telesne masti.

Težina i visina takođe pokazuju očekivanu vezu – viši članovi uglavnom imaju veću telesnu masu.

Calories_Burned ima uočljivu vezu sa težinom i BMI – osobe sa većom telesnom masom troše više kalorija.

Starost („Age“) ne pokazuje jaku zavisnost od ovih parametara, što je očekivano jer godine same po sebi ne određuju telesnu građu.

.. code-block:: python
    :linenos:

    data2 = data[["Session_Duration", "Max_BPM", "Avg_BPM", "Resting_BPM", "Water_Intake",
              "Calories_Burned"]]
    sns.set_style("whitegrid")
    sns.pairplot(data2)
    plt.show()

Objašnjenje

Ova matrica prikazuje odnose između trajanja treninga, srčanog pulsa (maksimalnog, prosečnog i u mirovanju), unosa vode i potrošenih kalorija.

Zaključci

Session_Duration i Calories_Burned su u direktnoj vezi – duži trening troši više kalorija.

Max_BPM i Avg_BPM su snažno povezani, što ima smisla jer prosečan puls zavisi od maksimalnog.

Resting_BPM nema jaku vezu sa kalorijama potrošenim tokom treninga, što pokazuje da mirni puls nije glavni prediktor energetske potrošnje.

Water_Intake je u slaboj vezi sa Session_Duration – duže sesije obično zahtevaju više hidracije.

.. code-block:: python
    :linenos:

    data3 = data[["HRR", "VO2_Max", "Water_Intake_Session_Duration", "Fat_In_Kg", "Session_Duration_Workout_Frequency", "Calories_Burned"]]
    sns.set_style("whitegrid")
    sns.pairplot(data3)
    plt.show()

Objašnjenje

Ovaj grafikon prikazuje nove izvedene varijable koje su dodate feature engineering-om: rezerva pulsa (HRR), VO₂ Max, hidracija po vremenu treninga, količina masti u kg, ukupno vreme provedeno u treningu nedeljno i kalorije potrošene tokom treninga.

Zaključci

Session_Duration_Workout_Frequency i Calories_Burned su veoma snažno povezane – logično, što član više i duže trenira, više kalorija troši.

VO₂ Max i HRR mogu pokazati umerene korelacije sa kalorijama, što sugeriše da kardiorespiratorna sposobnost utiče na energetski utrošak.

Fat_In_Kg je u pozitivnoj vezi sa Calories_Burned – osobe sa više masnog tkiva obično troše više kalorija tokom fizičke aktivnosti.

Water_Intake_Session_Duration nema jasnu povezanost sa kalorijama, ali može biti indikator hidratacionih navika tokom treninga.


.. code-block:: python
    :linenos:

    numeric_features = data.select_dtypes(include=['float64', 'int64']).columns.drop(['Calories_Burned', 'Experience_Level' ,
                                                                                    'Workout_Frequency', "Ex_Level_Workout_Freq"])
    categorical_features = data.select_dtypes(include=['object']).columns.tolist() + ["Experience_Level"] + ["Workout_Frequency"] + ["Ex_Level_Workout_Freq"]

    def plot_relationships(data, target, numeric_features, categorical_features):

        for feature in numeric_features:
            plt.figure(figsize=(8, 5))
            sns.scatterplot(x=data[feature], y=data[target], alpha=0.7, edgecolor='k', color = "lightblue")
            plt.title(f"{target} vs {feature}")
            plt.xlabel(feature)
            plt.ylabel(target)
            plt.grid(True)
            plt.show()

        for feature in categorical_features:
            fig, axes = plt.subplots(1, 2, figsize=(16, 5), gridspec_kw={'width_ratios': [1, 1]})

            sns.boxplot(x=data[feature], y=data[target], ax=axes[0], color="green")
            axes[0].set_title(f"{target} by {feature} - Boxplot")
            axes[0].set_xlabel(feature)
            axes[0].set_ylabel(target)
            axes[0].grid(True)

            for category in data[feature].unique():
                sns.histplot(data=data[data[feature] == category], x=target, label=str(category), ax=axes[1], kde=True, alpha=0.5)
            axes[1].set_title(f"{target} Distribution by {feature} - Histogram")
            axes[1].set_xlabel(target)
            axes[1].set_ylabel("Frequency")
            axes[1].legend(title=feature)
            axes[1].grid(True)

            plt.tight_layout()
            plt.show()

    plot_relationships(data, target='Calories_Burned', numeric_features=numeric_features, categorical_features=categorical_features)

Jedan primer za numeric i jedan za kategorical:

Data encoding

.. code-block:: python
    :linenos:

    raw_data = data.copy(deep=True)
    encoder1 = LabelEncoder()
    encoder2 = LabelEncoder()
    encoder3 = LabelEncoder()
    data['Gender'] = encoder1.fit_transform(data["Gender"])
    data["Workout_Type"] = encoder2.fit_transform(data["Workout_Type"])
    data["BMI_Label"] = encoder2.fit_transform(data["BMI_Label"])
    data_copy = data.copy(deep=True)
    data


.. code-block:: python
    :linenos:

    corr_matrix = data_copy.corr()
    fig, ax = plt.subplots(figsize=(16, 16))
    sns.heatmap(abs(corr_matrix), annot=True, cmap=plt.cm.autumn_r)
    fig.tight_layout()
    plt.show()

U ovoj ćeliji vršimo pripremu podataka za statističku analizu i primenu mašinskog učenja. Konkretno, transformišemo kategorijske promenljive u numeričke vrednosti.

Pravljenje kopije podataka

raw_data = data.copy(deep=True) čuva originalne podatke tako da uvek imamo "rezervnu kopiju" nad kojom nisu izvršene transformacije.

Kreiranje LabelEncoder objekata

LabelEncoder iz biblioteke scikit-learn pretvara tekstualne kategorije (npr. „Male“, „Female“) u brojeve (0, 1).

Kreirana su tri enkodera (encoder1, encoder2, encoder3) za tri različite promenljive.

Transformacija promenljivih

data['Gender']: pol se kodira u numeričke vrednosti.

data["Workout_Type"]: tip treninga se prevodi u brojčane oznake.

data["BMI_Label"]: klasifikacija BMI (Underweight, Normal, Overweight, Obese) takođe se pretvara u brojeve.

Pravljenje nove kopije

data_copy = data.copy(deep=True) čuva još jednu verziju podataka posle transformacija.

Ova transformacija je neophodna jer većina algoritama mašinskog učenja ne može direktno da radi sa tekstualnim kategorijama, već zahteva numeričke reprezentacije.

.. figure:: images/correlations.png
    :width: 100%

    Приказ корелација између свих променљивих. 


Ova ćelija crta korelacionu matricu, gde se analizira međusobna povezanost između svih numeričkih promenljivih u dataset-u.

data.corr() računa Pearsonov koeficijent korelacije između svih parova numeričkih promenljivih.

sns.heatmap(..., annot=True) prikazuje rezultate u obliku matrice, gde svaka ćelija sadrži numeričku vrednost koeficijenta korelacije.

Vrednosti su u opsegu od -1 (savršena negativna korelacija) do +1 (savršena pozitivna korelacija).

Zaključci

Session_Duration i Calories_Burned imaju visoku pozitivnu korelaciju → duže vežbanje troši više kalorija.

Weight i BMI su snažno povezani, kao i BMI i Fat_Percentage → što je veća težina, veći je indeks telesne mase i procenat masti.

VO2 Max i HRR pokazuju umerene korelacije sa srčanim parametrima (Max_BPM, Resting_BPM).

Negativne korelacije se retko javljaju i uglavnom su slabog intenziteta.

Ovaj grafikon daje sveobuhvatan pregled i pomaže da uočimo koje promenljive najviše utiču jedna na drugu, što je važan korak pre izgradnje prediktivnih modela.





==========================================================================

Ovde uvozimo sve potrebne biblioteke za analizu podataka:

pandas i numpy – rad sa tabelarnim podacima i matematičkim operacijama,

matplotlib i seaborn – vizuelizacija podataka,

scikit-learn – priprema podataka, treniranje i evaluacija modela,

statsmodels – napredne statističke analize,

joblib/pickle – čuvanje modela,

warnings – isključujemo upozorenja da kod bude pregledniji.
Na kraju se definiše StandardScaler objekat za standardizaciju podataka.

Podaci se učitavaju iz CSV fajla u pandas DataFrame objekat. Prikazuje se kompletan skup podataka

Daje osnovne informacije: broj redova i kolona, tipove podataka, koliko ima null vrednosti u svakom atributu.

Prikazuje osnovne statistike numeričkih kolona (prosek, standardna devijacija, minimum, maksimum, kvartile).

Prikazuje distribuciju uzrasta članova teretane kroz histogram. Možemo videti da li su vrednosti približno normalno raspoređene ili ne.

Boxplot daje pregled raspodele uzrasta i detektuje outliere (vrednosti koje značajno odskaču od ostatka).

Boxplot za težinu – jasno prikazuje opseg vrednosti, median i eventualne ekstremno velike/male vrednosti.




