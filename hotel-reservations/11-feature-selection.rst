.. _feature_selection:

Одабир најзначајнијих предиктора
================================

Селекција обележја (*feature selection*) је процес идентификације и одабира најрелевантнијих обележја из скупа података која највише доприносе тачности модела. Овај процес је критичан корак у изградњи ефикасних модела машинског учења и има више важних циљева:

1. **Смањење димензионалности**: Мање обележја значи бржи процес тренирања модела и предикције
2. **Спречавање преучавања** (*overfitting*): Уклањање шума и ирелевантних обележја смањује ризик да модел "научи наpamet" тренинг податке
3. **Побољшање интерпретабилности**: Модели са мање обележја су лакши за разумевање и објашњење
4. **Повећање генерализације**: Модел боље ради на новим, невиђеним подацима

Мотивација
----------

У нашем скупу података о хотелским резервацијама, након енкодирања категоријских променљивих и креирања нових обележја, располажемо са приближно 30 обележја. Међутим, поставља се неколико кључних питања:

1. Да ли су сва обележја подjednако важна за предикцију отказивања резервације?
2. Да ли нека обележја уносе само "шум" у модел без значајног доприноса?
3. Можемо ли постићи исте или чак боље резултате са мањим бројем обележја?
4. Која обележја имају највећи утицај на одлуку госта да откаже резервацију?

Одговори на ова питања не само да ће нам помоћи да изградимо ефикасније моделе, већ ће нам пружити и вредне пословне увиде о томе који фактори највише утичу на понашање гостију.

Категорије метода за селекцију обележја
---------------------------------------

Постоје три главне категорије метода за селекцију обележја, свака са својим предностима и недостацима:

**1. Филтер методе** (*Filter Methods*)

Ове методе користе статистичке тестове који су независни од модела машинског учења. Оне процењују релевантност обележја на основу њихових статистичких својстава (варијанса, корелација, информациона добит).

*Предности:*
- Брзе и ефикасне
- Независне од избора модела
- Погодне за велике скупове података

*Недостаци:*
- Не узимају у обзир интеракције између обележја
- Могу пропустити обележја која су важна у комбинацији са другима

**2. Обмотачке методе** (*Wrapper Methods*)

Ове методе користе сам модел машинског учења за евалуацију различитих подскупова обележја. Тренирају се модели на различитим комбинацијама обележја и бира се комбинација која даје најбоље резултате.

*Предности:*
- Узимају у обзир интеракције између обележја
- Оптимизоване за конкретан модел

*Недостаци:*
- Рачунски захтевне (спор процес)
- Ризик од преучавања на тренинг скупу
- Резултати зависе од изабраног модела

**3. Уграђене методе** (*Embedded Methods*)

Ове методе имају селекцију обележја уграђену у сам процес тренирања модела. Модел истовремено учи оптималне параметре и бира најважнија обележја.

*Предности:*
- Ефикасније од обмотачких метода
- Узимају у обзир интеракције између обележја
- Мањи ризик од преучавања

*Недостаци:*
- Специфичне за одређене типове модела
- Мање флексибилне од обмотачких метода


Филтер методе
-------------

**Провера варијансе** (*Variance Threshold*)

Ова метода уклања обележја која имају ниску варијансу, односно обележја која су константна или скоро константна. Обележја са малом варијансом не носе много информација и могу се безбедно уклонити.

.. code-block:: python
   :linenos:

   from sklearn.feature_selection import VarianceThreshold
   import pandas as pd

   # Учитавање података
   train_data = pd.read_csv('../data/ml/hotel_reservations_train.csv')
   X_train = train_data.drop(columns=['booking_status'])
   y_train = train_data['booking_status']

   # Креирање селектора који уклања обележја са варијансом < 0.01
   variance_selector = VarianceThreshold(threshold=0.01)
   X_train_var = variance_selector.fit_transform(X_train)

   # Која обележја су задржана?
   selected_features_var = X_train.columns[variance_selector.get_support()]
   removed_features_var = set(X_train.columns) - set(selected_features_var)

   print(f"Задржано {len(selected_features_var)} обележја од {X_train.shape[1]}")
   print(f"\nУклоњена обележја (варијанса < 0.01):")
   for feat in removed_features_var:
       variance = X_train[feat].var()
       print(f"  - {feat}: варијанса = {variance:.6f}")

**Интерпретација:**

Обележја са варијансом близу нуле означавају да скоро сви записи имају исту вредност за то обележје. На пример, ако 99% записа има вредност 0 за неко бинарно обележје, оно не пружа довољно информација за разликовање између класа.


**Селекција базирана на корелацији**

Корелациона анализа нам помаже да:
1. Идентификујемо обележја са ниском корелацијом са циљном променљивом (могу се уклонити)
2. Откријемо високу мултиколинеарност између обележја (један од пара се може уклонити)

.. code-block:: python
   :linenos:

   import numpy as np
   import matplotlib.pyplot as plt
   import seaborn as sns

   # 1. КОРЕЛАЦИЈА СА ЦИЉНОМ ПРОМЕНЉИВОМ
   correlations = X_train.corrwith(y_train).abs().sort_values(ascending=False)

   print("Корелација обележја са booking_status:\n")
   print(correlations)

   # Визуализација
   plt.figure(figsize=(12, 10))
   correlations.plot(kind='barh', color='steelblue', edgecolor='black')
   plt.xlabel('|Корелација са циљном променљивом|')
   plt.title('Апсолутна корелација обележја са booking_status')
   plt.tight_layout()
   plt.savefig('../reports/images/feature_target_correlation.png', dpi=300)
   plt.show()

   # Одабир обележја са корелацијом > 0.05
   correlation_threshold = 0.05
   selected_features_corr = correlations[correlations > correlation_threshold].index.tolist()

   print(f"\n{'='*70}")
   print(f"Обележја са |корелација| > {correlation_threshold}: {len(selected_features_corr)}")
   print(f"{'='*70}")

   # 2. МУЛТИКОЛИНЕАРНОСТ - висока корелација између обележја
   print("\n\nАнализа мултиколинеарности...")
   corr_matrix = X_train[selected_features_corr].corr().abs()

   # Горњи троугао матрице (да избегнемо дуплирање)
   upper_triangle = corr_matrix.where(
       np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
   )

   # Пронађи парове обележја са корелацијом > 0.9
   high_corr_pairs = []
   for column in upper_triangle.columns:
       high_corr_features = upper_triangle.index[upper_triangle[column] > 0.9].tolist()
       for feature in high_corr_features:
           high_corr_pairs.append((column, feature, upper_triangle.loc[feature, column]))

   if high_corr_pairs:
       print(f"\nПронађени парови са високом корелацијом (>0.9):")
       for feat1, feat2, corr_val in high_corr_pairs:
           print(f"  - {feat1} ↔ {feat2}: {corr_val:.4f}")
   else:
       print("\nНису пронађени парови са корелацијом > 0.9")

   # Визуализација корелационе матрице
   plt.figure(figsize=(16, 14))
   mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
   sns.heatmap(corr_matrix, mask=mask, annot=False, cmap='coolwarm',
               center=0, square=True, linewidths=0.5,
               cbar_kws={'label': 'Корелација'})
   plt.title('Корелациона матрица одабраних обележја', fontsize=16)
   plt.tight_layout()
   plt.savefig('../reports/images/feature_correlation_matrix.png', dpi=300)
   plt.show()

**Напомена о мултиколинеарности:**

Два обележја са високом корелацијом (>0.9) носе готово идентичну информацију. У том случају, задржавање оба обележја може:
- Повећати сложеност модела без побољшања перформанси
- Створити нестабилност у параметрима модела (посебно код линеарних модела)
- Отежати интерпретацију важности обележја

**Препорука:** Од два високо корелисана обележја, задржати оно са јачом корелацијом са циљном променљивом.


**Chi-Square тест за категоријска обележја**

Chi-square (:math:`\chi^2`) тест мери зависност између категоријског обележја и циљне променљиве. Виши :math:`\chi^2` score означава јачу везу.

.. code-block:: python
   :linenos:

   from sklearn.feature_selection import SelectKBest, chi2

   # ВАЖНО: Chi-square захтева не-негативне вредности
   # Пошто наш скуп може имати негативне вредности након скалирања,
   # примењујемо Chi-square само на оригиналне (енкодиране) податке

   # Одабир top K обележја базирано на Chi-square скору
   k_best_selector = SelectKBest(score_func=chi2, k=15)
   k_best_selector.fit(X_train, y_train)

   # Добијање скорова за сва обележја
   chi2_scores = k_best_selector.scores_

   # Креирање DataFrame-а са резултатима
   feature_scores_chi2 = pd.DataFrame({
       'Обележје': X_train.columns,
       'Chi-Square скор': chi2_scores
   }).sort_values('Chi-Square скор', ascending=False)

   print("Chi-Square скорови за сва обележја:\n")
   print(feature_scores_chi2.to_string(index=False))

   # Одабрана обележја
   selected_features_chi2 = X_train.columns[k_best_selector.get_support()].tolist()
   print(f"\n\nTop {k_best_selector.k} обележја (Chi-Square):")
   print(selected_features_chi2)

   # Визуализација
   plt.figure(figsize=(12, 10))
   top_n = 20
   plt.barh(
       feature_scores_chi2['Обележје'].head(top_n)[::-1],
       feature_scores_chi2['Chi-Square скор'].head(top_n)[::-1],
       color='coral',
       edgecolor='black'
   )
   plt.xlabel('Chi-Square скор', fontsize=12)
   plt.ylabel('Обележје', fontsize=12)
   plt.title(f'Top {top_n} обележја по Chi-Square тесту', fontsize=14, fontweight='bold')
   plt.tight_layout()
   plt.savefig('../reports/images/chi2_feature_scores.png', dpi=300)
   plt.show()

**Интерпретација Chi-Square скорова:**

- **Виши скор**: Јача статистичка зависност између обележја и циљне променљиве
- **Нижи скор**: Слаба или никаква веза
- **p-вредност < 0.05**: Статистички значајна веза (можемо добити из ``chi2_contingency``)


Обмотачке методе
----------------

**Рекурзивна елиминација обележја** (*Recursive Feature Elimination - RFE*)

RFE је итеративна метода која:
1. Тренира модел на свим обележјима
2. Рангира обележја по важности
3. Уклања најмање важно обележје
4. Понавља процес док не остане жељени број обележја

.. code-block:: python
   :linenos:

   from sklearn.feature_selection import RFE
   from sklearn.ensemble import RandomForestClassifier

   # Креирање базног модела за RFE
   rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

   # RFE селектор - одабир top 15 обележја
   rfe_selector = RFE(
       estimator=rf_model,
       n_features_to_select=15,
       step=1,  # Број обележја која се уклањају у свакој итерацији
       verbose=1
   )

   print("Покретање RFE... (може потрајати неколико минута)")
   rfe_selector.fit(X_train, y_train)

   # Одабрана обележја
   selected_features_rfe = X_train.columns[rfe_selector.support_].tolist()

   print(f"\n{'='*70}")
   print(f"RFE одабрао {len(selected_features_rfe)} обележја:")
   print(f"{'='*70}")
   for i, feat in enumerate(selected_features_rfe, 1):
       print(f"{i:2d}. {feat}")

   # Рангирање свих обележја
   feature_ranking = pd.DataFrame({
       'Обележје': X_train.columns,
       'Ранг': rfe_selector.ranking_
   }).sort_values('Ранг')

   print("\n\nКомплетан ранг листа обележја (1 = најбоље):\n")
   print(feature_ranking.to_string(index=False))

   # Визуализација рангова
   plt.figure(figsize=(14, 10))
   colors = ['darkgreen' if r == 1 else 'lightcoral' for r in feature_ranking['Ранг']]
   plt.barh(
       feature_ranking['Обележје'][::-1],
       feature_ranking['Ранг'][::-1],
       color=colors[::-1],
       edgecolor='black'
   )
   plt.xlabel('Ранг (1 = најважније)', fontsize=12)
   plt.ylabel('Обележје', fontsize=12)
   plt.title('RFE рангирање обележја', fontsize=14, fontweight='bold')
   plt.axvline(x=1, color='green', linestyle='--', linewidth=2, label='Одабрана обележја')
   plt.legend()
   plt.tight_layout()
   plt.savefig('../reports/images/rfe_feature_ranking.png', dpi=300)
   plt.show()

**Предности RFE:**
- Узима у обзир интеракције између обележја
- Итеративно елиминише обележја са најмањим доприносом
- Ради добро са различитим типовима модела

**Недостаци RFE:**
- Захтева ручно подешавање броја обележја
- Рачунски скупа метода


**RFECV - RFE са унакрсном валидацијом**

RFECV аутоматски одређује оптималан број обележја користећи унакрсну валидацију (*cross-validation*). Ово решава главни проблем RFE методе - морање да унапред знамо колико обележја желимо задржати.

.. code-block:: python
   :linenos:

   from sklearn.feature_selection import RFECV
   from sklearn.model_selection import StratifiedKFold

   # Стратификована K-Fold унакрсна валидација (одржава баланс класа)
   cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

   # RFECV селектор
   rfecv_selector = RFECV(
       estimator=rf_model,
       step=1,
       cv=cv_strategy,
       scoring='f1',  # Метрика за оптимизацију
       n_jobs=-1,
       verbose=1
   )

   print("Покретање RFECV... (може потрајати више минута)")
   rfecv_selector.fit(X_train, y_train)

   print(f"\n{'='*70}")
   print(f"РЕЗУЛТАТИ RFECV:")
   print(f"{'='*70}")
   print(f"Оптималан број обележја: {rfecv_selector.n_features_}")
   print(f"Просечан CV скор са оптималним бројем: {rfecv_selector.cv_results_['mean_test_score'][rfecv_selector.n_features_-1]:.4f}")

   # Одабрана обележја
   selected_features_rfecv = X_train.columns[rfecv_selector.support_].tolist()
   print(f"\nRFECV одабрана обележја ({rfecv_selector.n_features_}):")
   for i, feat in enumerate(selected_features_rfecv, 1):
       print(f"{i:2d}. {feat}")

   # Визуализација: број обележја vs перформанса
   plt.figure(figsize=(12, 7))
   n_features_range = range(1, len(rfecv_selector.cv_results_['mean_test_score']) + 1)
   mean_scores = rfecv_selector.cv_results_['mean_test_score']
   std_scores = rfecv_selector.cv_results_['std_test_score']

   plt.plot(n_features_range, mean_scores, marker='o', markersize=4, linewidth=2, color='blue')
   plt.fill_between(
       n_features_range,
       mean_scores - std_scores,
       mean_scores + std_scores,
       alpha=0.2,
       color='blue'
   )

   plt.axvline(
       x=rfecv_selector.n_features_,
       color='red',
       linestyle='--',
       linewidth=2,
       label=f'Оптимално: {rfecv_selector.n_features_} обележја (F1={mean_scores[rfecv_selector.n_features_-1]:.4f})'
   )

   plt.xlabel('Број одабраних обележја', fontsize=12)
   plt.ylabel('CV Скор (F1)', fontsize=12)
   plt.title('RFECV: Одређивање оптималног броја обележја', fontsize=14, fontweight='bold')
   plt.legend(loc='best', fontsize=11)
   plt.grid(linestyle='--', alpha=0.5)
   plt.tight_layout()
   plt.savefig('../reports/images/rfecv_optimal_features.png', dpi=300)
   plt.show()

**Интерпретација графика:**

График показује како се перформансе модела (F1-score) мењају са различитим бројем обележја:
- **Лева страна**: Мали број обележја → лошије перформансе (недовољно информација)
- **Средина**: Оптималан број → најбоље перформансе
- **Десна страна**: Превише обележја → стагнација или опадање перформанси (шум, преучавање)

Црвена испрекидана линија означава оптималан број обележја где модел постиже најбољи баланс између перформанси и једноставности.


Уграђене методе
---------------

**Lasso регуларизација (L1)**

Lasso (*Least Absolute Shrinkage and Selection Operator*) је метода која аутоматски врши селекцију обележја током тренирања модела тако што "гаси" (поставља на нулу) коефицијенте мање важних обележја.

.. code-block:: python
   :linenos:

   from sklearn.linear_model import LogisticRegression
   from sklearn.preprocessing import StandardScaler

   # ВАЖНО: Lasso захтева скалирање података
   scaler = StandardScaler()
   X_train_scaled = scaler.fit_transform(X_train)

   # Lasso логистичка регресија
   # C параметар контролише јачину регуларизације (мањи C = јача регуларизација)
   lasso_model = LogisticRegression(
       penalty='l1',
       solver='liblinear',  # Подржава L1
       C=0.1,  # Јака регуларизација
       random_state=42,
       max_iter=1000
   )

   print("Тренирање Lasso модела...")
   lasso_model.fit(X_train_scaled, y_train)

   # Екстракција коефицијената
   coefficients = pd.DataFrame({
       'Обележје': X_train.columns,
       'Коефицијент': lasso_model.coef_[0],
       'Апсолутни коефицијент': np.abs(lasso_model.coef_[0])
   }).sort_values('Апсолутни коефицијент', ascending=False)

   print(f"\n{'='*70}")
   print("Lasso коефицијенти:")
   print(f"{'='*70}\n")
   print(coefficients.to_string(index=False))

   # Обележја са нултим коефицијентом (елиминисана)
   zero_coef_features = coefficients[coefficients['Апсолутни коефицијент'] == 0]['Обележје'].tolist()
   nonzero_coef_features = coefficients[coefficients['Апсолутни коефицијент'] > 0]['Обележје'].tolist()

   print(f"\n\n{'='*70}")
   print(f"Обележја са ненултим коефицијентом: {len(nonzero_coef_features)}")
   print(f"Обележја елиминисана од Lasso (коеф=0): {len(zero_coef_features)}")
   print(f"{'='*70}")

   if zero_coef_features:
       print("\nЕлиминисана обележја:")
       for feat in zero_coef_features:
           print(f"  - {feat}")

   # Визуализација
   fig, axes = plt.subplots(1, 2, figsize=(18, 7))

   # График 1: Све коефицијенте (укључујући нулте)
   colors = ['darkgreen' if c != 0 else 'lightgray' for c in coefficients['Апсолутни коефицијент']]
   axes[0].barh(
       coefficients['Обележје'][::-1],
       coefficients['Апсолутни коефицијент'][::-1],
       color=colors[::-1],
       edgecolor='black'
   )
   axes[0].set_xlabel('|Коефицијент|', fontsize=12)
   axes[0].set_ylabel('Обележје', fontsize=12)
   axes[0].set_title('Lasso коефицијенти (апсолутне вредности)', fontsize=13, fontweight='bold')
   axes[0].axvline(x=0, color='black', linewidth=0.8)

   # График 2: Само ненулти коефицијенти (са знаком)
   nonzero_coefs = coefficients[coefficients['Апсолутни коефицијент'] > 0].copy()
   colors_signed = ['green' if c > 0 else 'red' for c in nonzero_coefs['Коефицијент']]
   axes[1].barh(
       nonzero_coefs['Обележје'][::-1],
       nonzero_coefs['Коефицијент'][::-1],
       color=colors_signed[::-1],
       edgecolor='black'
   )
   axes[1].set_xlabel('Коефицијент', fontsize=12)
   axes[1].set_ylabel('Обележје', fontsize=12)
   axes[1].set_title('Lasso: Одабрана обележја (са знаком)', fontsize=13, fontweight='bold')
   axes[1].axvline(x=0, color='black', linewidth=1.5)

   plt.tight_layout()
   plt.savefig('../reports/images/lasso_feature_selection.png', dpi=300)
   plt.show()

**Интерпретација знака коефицијената:**

- **Позитиван коефицијент** (зелена боја): Повећање вредности обележја повећава вероватноћу отказивања
- **Негативан коефицијент** (црвена боја): Повећање вредности обележја смањује вероватноћу отказивања

**Предности Lasso:**
- Аутоматска селекција обележја током тренирања
- Интерпретабилни коефицијенти
- Ефикасна за високодимензионалне податке

**Недостаци Lasso:**
- Специфична за линеарне моделе
- Захтева скалирање података
- Може бити нестабилна код високо корелисаних обележја


**Важност обележја из модела стабала** (*Tree-based Feature Importance*)

Модели базирани на стаблима одлучивања (Random Forest, XGBoost) пружају природну меру важности обележја на основу тога колико свако обележје доприноси смањењу нечистоће (*impurity*) приликом креирања стабла.

.. code-block:: python
   :linenos:

   from sklearn.ensemble import RandomForestClassifier

   # Тренирање Random Forest модела
   rf_importance = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
   rf_importance.fit(X_train, y_train)

   # Екстракција важности обележја
   feature_importances = pd.DataFrame({
       'Обележје': X_train.columns,
       'Важност': rf_importance.feature_importances_
   }).sort_values('Важност', ascending=False)

   print("Random Forest важност обележја:\n")
   print(feature_importances.to_string(index=False))

   # Одабир обележја са важношћу изnad прага
   importance_threshold = 0.01  # 1%
   selected_features_importance = feature_importances[
       feature_importances['Важност'] > importance_threshold
   ]['Обележје'].tolist()

   print(f"\n{'='*70}")
   print(f"Обележја са важношћу > {importance_threshold}: {len(selected_features_importance)}")
   print(f"{'='*70}")

   # Визуализација
   plt.figure(figsize=(14, 10))
   top_n = 25
   colors_importance = plt.cm.viridis(
       feature_importances['Важност'].head(top_n).values /
       feature_importances['Важност'].head(top_n).max()
   )

   plt.barh(
       feature_importances['Обележје'].head(top_n)[::-1],
       feature_importances['Важност'].head(top_n)[::-1],
       color=colors_importance[::-1],
       edgecolor='black'
   )
   plt.xlabel('Важност обележја', fontsize=12)
   plt.ylabel('Обележје', fontsize=12)
   plt.title(f'Random Forest: Top {top_n} најважнијих обележја', fontsize=14, fontweight='bold')
   plt.axvline(
       x=importance_threshold,
       color='red',
       linestyle='--',
       linewidth=2,
       label=f'Праг важности ({importance_threshold})'
   )
   plt.legend()
   plt.tight_layout()
   plt.savefig('../reports/images/random_forest_feature_importance.png', dpi=300)
   plt.show()

**Напомена о важности обележја:**

Важност обележја у Random Forest моделу рачуна се као просечно смањење Gini нечистоће (или ентропије) које обележје доноси приликом подела у свим стаблима. Што је већа важност, то је обележје више коришћено за доношење одлука у моделу.


Поређење метода и финална селекција
-----------------------------------

Након примене различитих метода селекције обележја, време је да их упоредимо и донесемо коначну одлуку о томе која обележја задржати.

.. code-block:: python
   :linenos:

   # Сумирање резултата свих метода
   all_methods = {
       'Корелација (>0.05)': selected_features_corr,
       'Chi-Square (top 15)': selected_features_chi2,
       'RFE (top 15)': selected_features_rfe,
       'RFECV (оптимално)': selected_features_rfecv,
       'Lasso (ненулти коеф)': nonzero_coef_features,
       'RF Важност (>0.01)': selected_features_importance
   }

   # Табела са бројем одабраних обележја
   print(f"{'='*70}")
   print("УПОРЕДНИ ПРЕГЛЕД МЕТОДА СЕЛЕКЦИЈЕ ОБЕЛЕЖЈА")
   print(f"{'='*70}\n")

   method_summary = pd.DataFrame({
       'Метода': list(all_methods.keys()),
       'Број одабраних обележја': [len(v) for v in all_methods.values()]
   })
   print(method_summary.to_string(index=False))

   # Која обележја се појављују у СВИМ методама?
   common_features = set.intersection(*[set(v) for v in all_methods.values()])
   print(f"\n\n{'='*70}")
   print(f"Обележја одабрана СВИМ методама ({len(common_features)}):")
   print(f"{'='*70}")
   if common_features:
       for feat in sorted(common_features):
           print(f"  ✓ {feat}")
   else:
       print("  (нема обележја заједничких за све методе)")

   # Која обележја се појављују у већини метода? (>= 4 од 6)
   from collections import Counter

   all_selected = [feat for features in all_methods.values() for feat in features]
   feature_frequency = Counter(all_selected)

   majority_threshold = 4  # Појављује се у >= 4 методе
   frequent_features = [
       feat for feat, count in feature_frequency.items()
       if count >= majority_threshold
   ]

   print(f"\n{'='*70}")
   print(f"Обележја одабрана у >= {majority_threshold} методе ({len(frequent_features)}):")
   print(f"{'='*70}")
   for feat in sorted(frequent_features):
       count = feature_frequency[feat]
       print(f"  [{count}/6] {feat}")

   # Визуализација консистентности метода
   plt.figure(figsize=(16, 12))
   features_sorted = sorted(feature_frequency.items(), key=lambda x: x[1], reverse=True)
   features_list, counts_list = zip(*features_sorted)

   # Колор мапа: тамно зелена (6/6) → светло зелена (4-5/6) → наранџаста (2-3/6) → црвена (1/6)
   colors_map = []
   for c in counts_list:
       if c == 6:
           colors_map.append('darkgreen')
       elif c >= 4:
           colors_map.append('limegreen')
       elif c >= 2:
           colors_map.append('orange')
       else:
           colors_map.append('lightcoral')

   bars = plt.barh(range(len(features_list)), counts_list, color=colors_map, edgecolor='black')
   plt.yticks(range(len(features_list)), features_list, fontsize=9)
   plt.xlabel('Број метода које су одабрале обележје', fontsize=12)
   plt.ylabel('Обележје', fontsize=12)
   plt.title('Консистентност селекције обележја између различитих метода',
             fontsize=14, fontweight='bold')
   plt.axvline(x=majority_threshold, color='blue', linestyle='--', linewidth=2,
               label=f'Праг већине ({majority_threshold}/6 метода)')
   plt.legend(fontsize=11)
   plt.grid(axis='x', linestyle='--', alpha=0.5)
   plt.tight_layout()
   plt.savefig('../reports/images/feature_selection_consistency.png', dpi=300)
   plt.show()

**Интерпретација:**

- **Тамно зелена (6/6)**: Обележја која су СВАКАКО важна - одабрана свим методама
- **Светло зелена (4-5/6)**: Обележја веома вероватно важна - одабрана већином метода
- **Наранџаста (2-3/6)**: Обележја умерено важна - подељене оцене
- **Светло црвена (1/6)**: Обележја вероватно неважна - одабрана само једном методом


Евалуација перформанси са различитим скуповима обележја
-------------------------------------------------------

Финални корак је да тестирамо како различити скупови одабраних обележја утичу на перформансе модела.

.. code-block:: python
   :linenos:

   from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

   # Учитавање тест скупа
   test_data = pd.read_csv('../data/ml/hotel_reservations_test.csv')
   X_test = test_data.drop(columns=['booking_status'])
   y_test = test_data['booking_status']

   # Дефинисање различитих скупова обележја за тестирање
   feature_sets = {
       'Сва обележја': X_train.columns.tolist(),
       'Заједничка (све методе)': list(common_features) if common_features else frequent_features[:5],
       'Већинска (>=4 методе)': frequent_features,
       'RFECV оптимално': selected_features_rfecv,
       'Top 15 по RF важности': feature_importances['Обележје'].head(15).tolist(),
       'Top 10 по RF важности': feature_importances['Обележје'].head(10).tolist(),
   }

   # Евалуација
   results_list = []

   print(f"\n{'='*70}")
   print("ЕВАЛУАЦИЈА ПЕРФОРМАНСИ СА РАЗЛИЧИТИМ СКУПОВИМА ОБЕЛЕЖЈА")
   print(f"{'='*70}\n")

   for set_name, features in feature_sets.items():
       if not features:  # Skip empty feature sets
           continue

       # Провера да ли сва обележја постоје у подацима
       valid_features = [f for f in features if f in X_train.columns]

       if not valid_features:
           print(f"Прескачем '{set_name}' - нема валидних обележја")
           continue

       # Подскуп података
       X_train_subset = X_train[valid_features]
       X_test_subset = X_test[valid_features]

       # Тренирање Random Forest модела
       rf_eval = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
       rf_eval.fit(X_train_subset, y_train)

       # Предикција
       y_pred = rf_eval.predict(X_test_subset)

       # Метрике
       results_list.append({
           'Скуп обележја': set_name,
           'Број обележја': len(valid_features),
           'Accuracy': accuracy_score(y_test, y_pred),
           'Precision': precision_score(y_test, y_pred),
           'Recall': recall_score(y_test, y_pred),
           'F1-Score': f1_score(y_test, y_pred),
           'ROC-AUC': roc_auc_score(y_test, y_pred)
       })

       print(f"✓ {set_name} ({len(valid_features)} обележја) - F1: {f1_score(y_test, y_pred):.4f}")

   # Креирање DataFrame-а са резултатима
   results_comparison_df = pd.DataFrame(results_list)

   print(f"\n\n{'='*80}")
   print("ДЕТАЉНИ РЕЗУЛТАТИ:")
   print(f"{'='*80}\n")
   print(results_comparison_df.to_string(index=False))

   # Чување резултата
   results_comparison_df.to_csv('../reports/feature_selection_evaluation.csv', index=False)
   print("\n✓ Резултати сачувани у: ../reports/feature_selection_evaluation.csv")

   # Визуализација 1: Trade-off између броја обележја и перформанси
   fig, axes = plt.subplots(1, 2, figsize=(18, 7))

   # График 1: Scatter plot - Број обележја vs F1-Score
   scatter = axes[0].scatter(
       results_comparison_df['Број обележја'],
       results_comparison_df['F1-Score'],
       s=300,
       c=results_comparison_df['F1-Score'],
       cmap='RdYlGn',
       alpha=0.7,
       edgecolor='black',
       linewidth=2
   )

   # Анотације
   for idx, row in results_comparison_df.iterrows():
       axes[0].annotate(
           row['Скуп обележја'],
           (row['Број обележја'], row['F1-Score']),
           fontsize=9,
           ha='center',
           xytext=(0, 10),
           textcoords='offset points',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3)
       )

   axes[0].set_xlabel('Број обележја', fontsize=12)
   axes[0].set_ylabel('F1-Score', fontsize=12)
   axes[0].set_title('Trade-off: Број обележја vs Перформансе (F1-Score)',
                     fontsize=13, fontweight='bold')
   axes[0].grid(linestyle='--', alpha=0.5)
   plt.colorbar(scatter, ax=axes[0], label='F1-Score')

   # График 2: Bar plot за све метрике
   x_pos = np.arange(len(results_comparison_df))
   width = 0.15
   metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
   colors_metrics = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

   for i, metric in enumerate(metrics):
       axes[1].bar(
           x_pos + i * width,
           results_comparison_df[metric],
           width,
           label=metric,
           color=colors_metrics[i],
           edgecolor='black',
           alpha=0.8
       )

   axes[1].set_xlabel('Скуп обележја', fontsize=12)
   axes[1].set_ylabel('Вредност метрике', fontsize=12)
   axes[1].set_title('Поређење свих метрика за различите скупове обележја',
                     fontsize=13, fontweight='bold')
   axes[1].set_xticks(x_pos + width * 2)
   axes[1].set_xticklabels(results_comparison_df['Скуп обележја'], rotation=30, ha='right')
   axes[1].legend(loc='lower right', fontsize=10)
   axes[1].set_ylim([0.75, 1.0])
   axes[1].grid(axis='y', linestyle='--', alpha=0.5)

   plt.tight_layout()
   plt.savefig('../reports/images/feature_selection_performance_evaluation.png', dpi=300)
   plt.show()

   # Проналажење најбољег скупа обележја
   best_row = results_comparison_df.loc[results_comparison_df['F1-Score'].idxmax()]
   print(f"\n\n{'='*70}")
   print("НАЈБОЉИ СКУП ОБЕЛЕЖЈА:")
   print(f"{'='*70}")
   print(f"  Назив: {best_row['Скуп обележја']}")
   print(f"  Број обележја: {int(best_row['Број обележја'])}")
   print(f"  F1-Score: {best_row['F1-Score']:.4f}")
   print(f"  Accuracy: {best_row['Accuracy']:.4f}")
   print(f"  ROC-AUC: {best_row['ROC-AUC']:.4f}")


Закључак и финалне препоруке
----------------------------

На основу спроведене анализе различитих метода селекције обележја и њихове евалуације, можемо извести следеће закључке:

**Кључна запажања:**

1. **Консистентност метода**: Обележја која су идентификована као важна од стране ВЕЋИНЕ метода (>=4/6) показују се као најробуснији избор.

2. **Trade-off између комплексности и перформанси**: Резултати показују да након одређеног броја обележја (обично 10-15), додавање више обележја доноси све мањи прираст у перформансама, а повећава ризик од преучавања.

3. **Топ обележја**: Без обзира на коришћену методу, следећа обележја се доследно појављују као најважнија:
   - ``lead_time`` - време између резервације и доласка
   - ``avg_price_per_room`` - просечна цена по соби
   - ``no_of_special_requests`` - број специјалних захтева
   - Обележја везана за ``market_segment_type`` (нарочито Online)
   - Обележја везана за број одраслих и дужину боравка

**Финална препорука:**

За даљи рад препоручујемо коришћење скупа обележја идентификованог **RFECV методом** из следећих разлога:

✓ **Оптимизован избор**: RFECV користи унакрсну валидацију да аутоматски пронађе оптималан број обележја

✓ **Баланс**: Постиже одличан баланс између перформанси модела и једноставности

✓ **Смањен ризик од преучавања**: Елиминише обележја која уносе шум без значајног доприноса

✓ **Брже тренирање**: Мањи број обележја значи брже тренирање и предикцију

✓ **Боља генерализација**: Модел са мање, али релевантних обележја боље генерализује на нове податке

**Пословни увиди:**

Анализа важности обележја пружа вредне пословне увиде:

- **Lead time је критичан**: Гости који резервишу у последњи тренутак ређе отказују. Стратегија: понудити попусте за раније резервације.

- **Цена игра улогу**: Скупље резервације имају другачије обрасце отказивања. Стратегија: флексибилне политике отказивања за скупље собе.

- **Online канал је ризичнији**: Online резервације имају већу стопу отказивања. Стратегија: строжији услови отказивања за online резервације.

- **Специјални захтеви су индикатор**: Гости са више специјалних захтева ређе отказују (већа посвећеност). Стратегија: олакшати процес постављања захтева.

**Следећи кораци:**

1. Тренирати финалне моделе користећи оптимални скуп обележја
2. Имплементирати hyperparameter tuning на редукованом скупу
3. Поставити модел у продукцију са одабраним обележјима
4. Пратити перформансе модела и периодично поновити анализу селекције обележја

**Напомена о одржавању:**

Важност обележја може се мењати током времена због промена у понашању гостију, тржишних услова или промене у пословању хотела. Препоручује се периодично поновно извршавање анализе селекције обележја (нпр. сваких 6 месеци) како би се осигурало да модел остаје релевантан и тачан.
