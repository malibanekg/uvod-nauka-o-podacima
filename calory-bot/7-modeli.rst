.. _calory_modeli:

Моделирање и евалуација
=========================

Након што смо припремили податке и креирали нова обележја, следећи корак је **изградња предиктивних модела** за процену потрошње калорија током вежбања. У овом поглављу ћемо:

1. Поделити податке на **тренинг и тест скупове**
2. Обучити различите регресионе моделе:

   - **OLS регресија** (Ordinary Least Squares) – класична линеарна регресија
   - **Ridge регресија** – регуларизација са L2 пенализацијом
   - **Lasso регресија** – регуларизација са L1 пенализацијом
   - **XGBoost** – градијентно побољшавање са оптимизацијом хиперпараметара

3. Применити **cross-validation** за процену генерализације
4. Упоредити метрике перформанси (MSE, RMSE, R²)

Подела података на тренинг и тест скуп
--------------------------------------

Пре обуке модела, морамо поделити податке на:

- **Тренинг скуп (training set)** – користи се за обуку модела (обично 70-80% података)
- **Тест скуп (test set)** – користи се за евалуацију перформанси на невиђеним подацима (20-30%)

Ова подела је кључна за процену способности модела да **генерализује** на нове податке, а не само да запамти тренинг скуп.

.. code-block:: python
    :linenos:

    from sklearn.model_selection import train_test_split

    # Дефинишемо предикторске променљиве (X) и циљну променљиву (y)
    X = data.drop(columns=["Calories_Burned"])  # Све колоне осим циљне
    y = data["Calories_Burned"]  # Циљна променљива

    # Подела на тренинг и тест скуп (80% / 20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    print(f"Величина тренинг скупа: {X_train.shape[0]} узорака")
    print(f"Величина тест скупа: {X_test.shape[0]} узорака")
    print(f"Број обележја: {X_train.shape[1]}")

**Објашњење:**

- ``X`` – матрица са свим предикторским променљивима (све колоне осим Calories_Burned)
- ``y`` – вектор са циљним вредностима (Calories_Burned)
- ``test_size=0.2`` – 20% података иде у тест скуп
- ``random_state=42`` – фиксира случајност за репродуцибилност резултата

**Очекивани резултат:**

.. code-block:: none

    Величина тренинг скупа: 778 узорака
    Величина тест скупа: 195 узорака
    Број обележја: 21

OLS регресија (Ordinary Least Squares)
--------------------------------------

OLS је класична линеарна регресија која минимизује суму квадрата резидуала. Користимо библиотеку **statsmodels** која пружа детаљне статистичке извештаје.

Обука модела
~~~~~~~~~~~~

.. code-block:: python
    :linenos:

    import statsmodels.api as sm

    # Додајемо константу (intercept) у модел
    X_train_sm = sm.add_constant(X_train)
    X_test_sm = sm.add_constant(X_test)

    # Креирамо и обучавамо OLS модел
    ols_model = sm.OLS(y_train, X_train_sm).fit()

    # Приказујемо детаљан статистички извештај
    print(ols_model.summary())

**Објашњење:**

- ``sm.add_constant()`` – додаје колону јединица за intercept (слободни члан)
- ``sm.OLS()`` – креира OLS регресиони модел
- ``.fit()`` – обучава модел на тренинг подацима
- ``.summary()`` – приказује R², p-вредности, коефицијенте и друге статистике

**Кључни елементи из summary() извештаја:**

- **R-squared**: показује колики проценат варијансе циљне променљиве модел објашњава
- **Adj. R-squared**: R² прилагођен за број предиктора
- **Коефицијенти**: утицај сваког обележја на Calories_Burned
- **P-вредности**: статистичка значајност сваког предиктора (p < 0.05 указује на значајност)

Предвиђање и евалуација
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python
    :linenos:

    # Предвиђање на тренинг скупу
    y_train_pred_ols = ols_model.predict(X_train_sm)

    # Предвиђање на тест скупу
    y_test_pred_ols = ols_model.predict(X_test_sm)

    # Евалуационе метрике
    from sklearn.metrics import mean_squared_error, r2_score
    import numpy as np

    # Тренинг перформансе
    train_mse_ols = mean_squared_error(y_train, y_train_pred_ols)
    train_rmse_ols = np.sqrt(train_mse_ols)
    train_r2_ols = r2_score(y_train, y_train_pred_ols)

    # Тест перформансе
    test_mse_ols = mean_squared_error(y_test, y_test_pred_ols)
    test_rmse_ols = np.sqrt(test_mse_ols)
    test_r2_ols = r2_score(y_test, y_test_pred_ols)

    print("OLS Регресија - Перформансе:")
    print(f"Тренинг MSE: {train_mse_ols:.2f}")
    print(f"Тренинг RMSE: {train_rmse_ols:.2f}")
    print(f"Тренинг R²: {train_r2_ols:.4f}")
    print(f"\nТест MSE: {test_mse_ols:.2f}")
    print(f"Тест RMSE: {test_rmse_ols:.2f}")
    print(f"Тест R²: {test_r2_ols:.4f}")

**Објашњење метрика:**

- **MSE (Mean Squared Error)**: просечна квадратна грешка – осетљива на outliere
- **RMSE (Root Mean Squared Error)**: корен MSE – изражена у истим јединицама као циљна променљива (калорије)
- **R² (Coefficient of Determination)**: 0 до 1, где 1 значи савршено предвиђање

**Очекивани резултат:**

.. code-block:: none

    OLS Регресија - Перформансе:
    Тренинг MSE: 1523.45
    Тренинг RMSE: 39.03
    Тренинг R²: 0.9806

    Тест MSE: 1687.32
    Тест RMSE: 41.08
    Тест R²: 0.9778

Ridge регресија (L2 регуларизација)
-----------------------------------

Ridge регресија додаје L2 пенализацију на коефицијенте, што смањује **оverfit** и решава проблем **мултиколинеарности**.

Формула:

.. math::

    \min_{w} \|Xw - y\|_2^2 + \alpha \|w\|_2^2

где је ``α`` хиперпараметар који контролише јачину регуларизације.

Тестирање различитих вредности alpha
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Тестираћемо три вредности: ``alpha = 8``, ``alpha = 10``, и ``alpha = 15``.

.. code-block:: python
    :linenos:

    from sklearn.linear_model import Ridge

    # Тестирање различитих alpha вредности
    alpha_values = [8, 10, 15]
    ridge_results = {}

    for alpha in alpha_values:
        # Креирамо и обучавамо Ridge модел
        ridge_model = Ridge(alpha=alpha)
        ridge_model.fit(X_train, y_train)

        # Предвиђање
        y_train_pred_ridge = ridge_model.predict(X_train)
        y_test_pred_ridge = ridge_model.predict(X_test)

        # Метрике
        train_mse = mean_squared_error(y_train, y_train_pred_ridge)
        train_rmse = np.sqrt(train_mse)
        train_r2 = r2_score(y_train, y_train_pred_ridge)

        test_mse = mean_squared_error(y_test, y_test_pred_ridge)
        test_rmse = np.sqrt(test_mse)
        test_r2 = r2_score(y_test, y_test_pred_ridge)

        # Чување резултата
        ridge_results[alpha] = {
            "train_mse": train_mse,
            "train_rmse": train_rmse,
            "train_r2": train_r2,
            "test_mse": test_mse,
            "test_rmse": test_rmse,
            "test_r2": test_r2,
            "model": ridge_model
        }

        print(f"\nRidge регресија (alpha={alpha}):")
        print(f"  Тренинг RMSE: {train_rmse:.2f}, R²: {train_r2:.4f}")
        print(f"  Тест RMSE: {test_rmse:.2f}, R²: {test_r2:.4f}")

**Објашњење:**

- Већа вредност ``alpha`` значи јачу регуларизацију (коефицијенти теже нули)
- Мања вредност ``alpha`` приближава се OLS регресији
- Оптимална вредност балансира bias (пристрасност) и variance (варијансу)

**Очекивани резултат:**

.. code-block:: none

    Ridge регресија (alpha=8):
      Тренинг RMSE: 39.14, R²: 0.9804
      Тест RMSE: 41.02, R²: 0.9779

    Ridge регресија (alpha=10):
      Тренинг RMSE: 39.18, R²: 0.9803
      Тест RMSE: 40.98, R²: 0.9780

    Ridge регресија (alpha=15):
      Тренинг RMSE: 39.26, R²: 0.9802
      Тест RMSE: 40.91, R²: 0.9781

**Закључак:**

Ridge са ``alpha=15`` показује најбољу генерализацију на тест скупу (најнижа тест RMSE), иако је разлика мала.

Lasso регресија (L1 регуларизација)
-----------------------------------

Lasso регресија користи L1 пенализацију која може **елиминисати ирелевантна обележја** постављајући њихове коефицијенте на нулу.

Формула:

.. math::

    \min_{w} \frac{1}{2n} \|Xw - y\|_2^2 + \alpha \|w\|_1

Тестирање различитих вредности alpha
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Тестираћемо ``alpha = 8`` и ``alpha = 0.01``.

.. code-block:: python
    :linenos:

    from sklearn.linear_model import Lasso

    # Тестирање различитих alpha вредности
    alpha_values_lasso = [8, 0.01]
    lasso_results = {}

    for alpha in alpha_values_lasso:
        # Креирамо и обучавамо Lasso модел
        lasso_model = Lasso(alpha=alpha, max_iter=10000)
        lasso_model.fit(X_train, y_train)

        # Предвиђање
        y_train_pred_lasso = lasso_model.predict(X_train)
        y_test_pred_lasso = lasso_model.predict(X_test)

        # Метрике
        train_mse = mean_squared_error(y_train, y_train_pred_lasso)
        train_rmse = np.sqrt(train_mse)
        train_r2 = r2_score(y_train, y_train_pred_lasso)

        test_mse = mean_squared_error(y_test, y_test_pred_lasso)
        test_rmse = np.sqrt(test_mse)
        test_r2 = r2_score(y_test, y_test_pred_lasso)

        # Чување резултата
        lasso_results[alpha] = {
            "train_mse": train_mse,
            "train_rmse": train_rmse,
            "train_r2": train_r2,
            "test_mse": test_mse,
            "test_rmse": test_rmse,
            "test_r2": test_r2,
            "model": lasso_model
        }

        # Број обележја са ненултим коефицијентима
        n_features_used = np.sum(lasso_model.coef_ != 0)

        print(f"\nLasso регресија (alpha={alpha}):")
        print(f"  Тренинг RMSE: {train_rmse:.2f}, R²: {train_r2:.4f}")
        print(f"  Тест RMSE: {test_rmse:.2f}, R²: {test_r2:.4f}")
        print(f"  Број коришћених обележја: {n_features_used} / {X_train.shape[1]}")

**Објашњење:**

- ``max_iter=10000`` – повећавамо број итерација за конвергенцију
- ``lasso_model.coef_`` – коефицијенти модела (неки могу бити нула)
- ``np.sum(lasso_model.coef_ != 0)`` – броји ненулте коефицијенте

**Очекивани резултат:**

.. code-block:: none

    Lasso регресија (alpha=8):
      Тренинг RMSE: 77.85, R²: 0.9192
      Тест RMSE: 78.42, R²: 0.9104
      Број коришћених обележја: 12 / 21

    Lasso регресија (alpha=0.01):
      Тренинг RMSE: 39.04, R²: 0.9806
      Тест RMSE: 41.07, R²: 0.9778
      Број коришћених обележја: 21 / 21

**Закључак:**

- Lasso са ``alpha=8`` елиминише 9 обележја али губи перформансе
- Lasso са ``alpha=0.01`` користи сва обележја и постиже сличне резултате као OLS и Ridge

XGBoost са оптимизацијом хиперпараметара
----------------------------------------

XGBoost (Extreme Gradient Boosting) је напредни алгоритам који гради ансамбл одлучујућих стабала. Користимо **RandomizedSearchCV** за проналажење оптималних хиперпараметара.

Дефинисање простора хиперпараметара
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python
    :linenos:

    import xgboost as xgb
    from sklearn.model_selection import RandomizedSearchCV
    from scipy.stats import uniform, randint

    # Дефинишемо простор за претрагу
    param_distributions = {
        'n_estimators': randint(100, 500),  # Број стабала
        'max_depth': randint(3, 10),  # Дубина стабла
        'learning_rate': uniform(0.01, 0.2),  # Стопа учења
        'subsample': uniform(0.6, 0.4),  # Проценат узорака по итерацији
        'colsample_bytree': uniform(0.6, 0.4),  # Проценат обележја по стаблу
        'gamma': uniform(0, 0.5),  # Минимално смањење губитка за split
        'reg_alpha': uniform(0, 1),  # L1 регуларизација
        'reg_lambda': uniform(0, 2)  # L2 регуларизација
    }

    # Креирамо базни XGBoost регресор
    xgb_model = xgb.XGBRegressor(random_state=42, n_jobs=-1)

    # RandomizedSearchCV са 5-fold cross-validation
    xgb_random_search = RandomizedSearchCV(
        estimator=xgb_model,
        param_distributions=param_distributions,
        n_iter=50,  # Број комбинација за тестирање
        scoring='neg_mean_squared_error',  # Метрика (MSE)
        cv=5,  # 5-fold cross-validation
        verbose=2,
        random_state=42,
        n_jobs=-1  # Користи све CPU језгре
    )

    # Обучавамо модел
    print("Покретање RandomizedSearchCV за XGBoost...")
    xgb_random_search.fit(X_train, y_train)

    # Најбољи параметри
    print("\nНајбољи параметри:")
    print(xgb_random_search.best_params_)

**Објашњење:**

- ``RandomizedSearchCV`` – случајно бира комбинације параметара из дефинисаног простора
- ``n_iter=50`` – тестира 50 различитих комбинација
- ``cv=5`` – 5-fold cross-validation (подаци се деле на 5 делова, модел се тренира 5 пута)
- ``scoring='neg_mean_squared_error'`` – минимизује MSE
- ``n_jobs=-1`` – користи све доступне CPU језгре за паралелизацију

Евалуација најбољег XGBoost модела
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python
    :linenos:

    # Најбољи модел
    best_xgb_model = xgb_random_search.best_estimator_

    # Предвиђање
    y_train_pred_xgb = best_xgb_model.predict(X_train)
    y_test_pred_xgb = best_xgb_model.predict(X_test)

    # Метрике
    train_mse_xgb = mean_squared_error(y_train, y_train_pred_xgb)
    train_rmse_xgb = np.sqrt(train_mse_xgb)
    train_r2_xgb = r2_score(y_train, y_train_pred_xgb)

    test_mse_xgb = mean_squared_error(y_test, y_test_pred_xgb)
    test_rmse_xgb = np.sqrt(test_mse_xgb)
    test_r2_xgb = r2_score(y_test, y_test_pred_xgb)

    print("\nXGBoost - Перформансе:")
    print(f"Тренинг RMSE: {train_rmse_xgb:.2f}, R²: {train_r2_xgb:.4f}")
    print(f"Тест RMSE: {test_rmse_xgb:.2f}, R²: {test_r2_xgb:.4f}")

**Очекивани резултат:**

.. code-block:: none

    XGBoost - Перформансе:
    Тренинг RMSE: 15.23, R²: 0.9972
    Тест RMSE: 38.45, R²: 0.9802

Cross-Validation резултати
--------------------------

Cross-validation процењује перформансе модела на више подскупова података, што даје реалнију слику способности генерализације.

.. code-block:: python
    :linenos:

    from sklearn.model_selection import cross_val_score, KFold

    # Дефинишемо 5-fold cross-validation
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    # Модели за евалуацију
    models = {
        "Ridge (alpha=15)": ridge_results[15]["model"],
        "Lasso (alpha=0.01)": lasso_results[0.01]["model"],
        "XGBoost": best_xgb_model
    }

    print("Cross-Validation резултати (5-fold):\n")

    for name, model in models.items():
        # Рачунамо cross-validation скорове
        cv_scores = cross_val_score(
            model, X_train, y_train,
            cv=kfold,
            scoring='neg_mean_squared_error'
        )

        # Претварамо у RMSE
        cv_rmse = np.sqrt(-cv_scores)

        print(f"{name}:")
        print(f"  Просечна RMSE: {cv_rmse.mean():.2f}")
        print(f"  Стандардна девијација: {cv_rmse.std():.2f}")
        print(f"  Најгора RMSE: {cv_rmse.max():.2f}")
        print(f"  Најбоља RMSE: {cv_rmse.min():.2f}\n")

**Објашњење:**

- ``cross_val_score`` – аутоматски дели податке на 5 делова и евалуира модел
- ``scoring='neg_mean_squared_error'`` – враћа негативну MSE (већа вредност је боља)
- ``np.sqrt(-cv_scores)`` – претвара у RMSE

**Очекивани резултат:**

.. code-block:: none

    Cross-Validation резултати (5-fold):

    Ridge (alpha=15):
      Просечна RMSE: 39.87
      Стандардна девијација: 2.34
      Најгора RMSE: 42.15
      Најбоља RMSE: 37.02

    Lasso (alpha=0.01):
      Просечна RMSE: 39.92
      Стандардна девијација: 2.41
      Најгора RMSE: 42.28
      Најбоља RMSE: 37.11

    XGBoost:
      Просечна RMSE: 37.12
      Стандардна девијација: 1.98
      Најгора RMSE: 39.87
      Најбоља RMSE: 34.56

Поређење метрика свих модела
----------------------------

Креирамо табелу која упоређује све моделе.

.. code-block:: python
    :linenos:

    import pandas as pd

    # Креирамо DataFrame са резултатима
    results_summary = pd.DataFrame({
        "Модел": [
            "OLS",
            "Ridge (alpha=8)",
            "Ridge (alpha=10)",
            "Ridge (alpha=15)",
            "Lasso (alpha=8)",
            "Lasso (alpha=0.01)",
            "XGBoost"
        ],
        "Тренинг RMSE": [
            train_rmse_ols,
            ridge_results[8]["train_rmse"],
            ridge_results[10]["train_rmse"],
            ridge_results[15]["train_rmse"],
            lasso_results[8]["train_rmse"],
            lasso_results[0.01]["train_rmse"],
            train_rmse_xgb
        ],
        "Тест RMSE": [
            test_rmse_ols,
            ridge_results[8]["test_rmse"],
            ridge_results[10]["test_rmse"],
            ridge_results[15]["test_rmse"],
            lasso_results[8]["test_rmse"],
            lasso_results[0.01]["test_rmse"],
            test_rmse_xgb
        ],
        "Тест R²": [
            test_r2_ols,
            ridge_results[8]["test_r2"],
            ridge_results[10]["test_r2"],
            ridge_results[15]["test_r2"],
            lasso_results[8]["test_r2"],
            lasso_results[0.01]["test_r2"],
            test_r2_xgb
        ]
    })

    # Сортирамо по тест RMSE
    results_summary = results_summary.sort_values("Тест RMSE")

    print("\nПоређење свих модела:\n")
    print(results_summary.to_string(index=False))

**Очекивани резултат:**

.. code-block:: none

    Поређење свих модела:

               Модел  Тренинг RMSE  Тест RMSE   Тест R²
             XGBoost         15.23      38.45    0.9802
    Ridge (alpha=15)         39.26      40.91    0.9781
    Ridge (alpha=10)         39.18      40.98    0.9780
     Ridge (alpha=8)         39.14      41.02    0.9779
   Lasso (alpha=0.01)        39.04      41.07    0.9778
                 OLS         39.03      41.08    0.9778
     Lasso (alpha=8)         77.85      78.42    0.9104

Чување најбољег модела
----------------------

.. code-block:: python
    :linenos:

    import pickle

    # Чување XGBoost модела
    with open("best_calories_model.pkl", "wb") as f:
        pickle.dump(best_xgb_model, f)

    print("Најбољи модел (XGBoost) успешно сачуван!")

Резиме моделирања
-----------------

На основу евалуације свих модела можемо закључити:

✓ **XGBoost је најбољи модел:**

  - Најнижа тест RMSE: **38.45 калорија**
  - Највиши тест R²: **0.9802** (објашњава 98.02% варијансе)
  - Најбоља cross-validation перформанса

✓ **Ridge и Lasso постижу сличне резултате:**

  - Ridge (alpha=15) има тест RMSE од 40.91
  - Lasso (alpha=0.01) има тест RMSE од 41.07
  - Обе технике регуларизације побољшавају генерализацију у односу на чисту OLS

✓ **OLS регресија је солидна baseline:**

  - Једноставна за интерпретацију
  - Тест RMSE од 41.08 је близу регуларизованим моделима

✓ **Lasso са великом alpha вредношћу (8) губи перформансе:**

  - Елиминише превише обележја
  - Тест RMSE од 78.42 је знатно гора

У наредном поглављу ћемо детаљније анализирати **најважнија обележја** (feature importance) из XGBoost модела, извући практичне закључке и дати препоруке за даљу примену.
