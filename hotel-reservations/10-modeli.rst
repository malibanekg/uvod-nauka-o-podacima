.. _hotel_modeli:

Креирање модела машинског учења
================================


sklearn.neighbors.KNeighborsClassifier
--------------------------------------

Креирање модела машинског учења почињемо једним од једноставнијих алгоритама машинског учења – *KNeighborsClassifier*, из библиотеке **scikit-learn**. Овај алгоритам припада групи алгоритама познатих као :math:`k`-најближих суседа, *k-nearest neighbors* или *KNN*. Алгоритам користи податке за тренирање како би нове податке класификовао на основу сличности са подацима из скупа за тренирање. Функционише по принципу проналажења :math:`k` најближих примера у скупу података за обуку (који су већ класификовани) и затим одређује којој класи припада нови, не класификовани податак. Неке од предности овог алгоритма су: Додати референцу ($$)

* Једноставно разумевање и имплементација: основни концепт алгоритма је веома једноставан за разумевање па је могуће и имплементирати га поприлично једноставно.
* Флексибилност: може се користити и за класификационе и за проблеме типа регресије (мада га је боље користити при класификацији).
* Веома брзо тренирање: тренирање код овог алгоритма је изузетно брзо из разлога што тренирања, заправо, и нема. Главни корак који се предузима приликом фазе тренирања овог алгоритма је чување скупа за тренирање како би се нови улази могли класификовати.

Као што се из неких предности овог алгоритма може приметити, он има и одређени број мана:

* Спор при раду са великим скуповима података: за разлику од неких других алгоритама код којих је резултат тренирања математичка формула по којој ће се радити предикција, код овог алгоритма се, услед непостојања тренирања, при сваком позиву предикције пролази кроз цео скуп података како би се одредио скуп најближих суседа.
* Осетљивост на избор параметра :math:`k`: параметар :math:`k` представља посебну врсту параметара званих хипер параметри. Ове параметре алгоритам није у стању да научи приликом процеса тренирања већ их морамо задати пре самог позива тренирања. На основу тога, код овог алгоритма параметар :math:`k` игра важну улогу јер различите вредности овог параметра могу значајно утицати на перформансе алгоритма.

Пре него што покажемо начин коришћења библиотеке и алгоритма треба учитати податке. Овог пута приказаћемо линије кода, а за сваки наредни алгоритам сматраћемо да је овај корак већ извршен.

.. code-block:: python
    :linenos:

    import pandas as pd

    # Load train data
    data = pd.read_csv('../data/ml/hotel_reservations_train.csv')
    X_train = data.drop('booking_status', axis=1)
    y_train = data['booking_status']

    # Load test data
    data = pd.read_csv('../data/ml/hotel_reservations_test.csv')
    X_test = data.drop('booking_status', axis=1)
    y_test = data['booking_status']

Креирање модела машинског учења користећи описани алгоритам могуће је извести на једноставан начин коришћењем библиотеке **scikit-learn** на следећи начин. Полазимо од укључивања *KNeighborsClassifier* класе која имплементира описани алгоритам. Затим, креирамо инстанцу класе KNeighborsClassifier са одговарајућим параметрима (у нашем случају одлучујемо се да користимо подразумеване, тј. *default* параметре).

.. code-block:: python
    :linenos:

    from sklearn.neighbors import KNeighborsClassifier

    clf = KNeighborsClassifier(
        n_neighbors=5,          # Number of neighbors to use
        weights='uniform',      # Weight function used in prediction
        algorithm='auto',       # Algorithm used to compute the nearest neighbors
        leaf_size=30,           # Leaf size passed to BallTree or KDTree algorithm
        p=2,                    # Euclidean distance
        metric='minkowski',     # Distance metric to use
        metric_params=None,     # Additional keyword arguments for the metric function
        n_jobs=None             # Number of parallel jobs to run for neighbors search
    )

    clf.fit(X_train, y_train)

    predictions_knn = clf.predict(X_test)

Од параметара које прослеђујемо приликом креирања објекта издвајамо:

* n_neighbors: описани параметар :math:`k`
* algorithm: алгоритам који се користи како би се прерачунали најближи суседи. Прослеђена вредност означава да ће алгоритам сам покушати да користи најоптималнији алгоритам у односу на податке са којима ради.
* :math:`p`: параметар који се користи заједно са minkowski метриком и означава са којом дистанцом алгоритам ради. Прослеђена вредност означава Еуклидско растојање.

Следећи корак је позив методе ``fit()`` са прослеђеним променљивама и ознаком како би се спровело „тренирање” модела.
 
Као резултат ове функције имамо модел који можемо користити за предикцију позивом функције ``predict`` са прослеђеним променљивама (енг. *features*) за које желимо да знамо да ли је корисник отказао резервацију или не.

**Анализа метрика добијеног модела**

Како би били у могућности да израчунамо одговарајуће класификационе метрике, први корак који предузимамо је укључивање одговарајућих метода библиотеке **scikit-learn**. Матрицу конфузије можемо визуелно приказати на основу добијене предикције.

.. code-block:: python
    :linenos:

    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.metrics import accuracy_score
    from sklearn.metrics import precision_score
    from sklearn.metrics import recall_score
    from sklearn.metrics import f1_score
    from sklearn.metrics import roc_auc_score
    from sklearn.metrics import roc_curve
    from sklearn.metrics import balanced_accuracy_score

    # Compute the confusion matrix
    cm = confusion_matrix(y_test, predictions_knn)

    # Plot the confusion matrix
    fig, ax = plt.subplots(figsize=(8, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel('Predicted labels')
    ax.set_ylabel('True labels')
    ax.set_title('Confusion Matrix')
    plt.savefig('../reports/images/confusion_matrix_knn.png')
    plt.show()
 
.. figure:: images/confusion_matrix_knn.png

    Матрица конфузије модела добијеног на основу најближих суседа.

Са дате матрице конфузије закључујемо да је наш модел солидан број записа класификовао на исправан начин и да нема превише грешака. Ово међутим проверавамо одговарајућим метрикама које се могу добити на основу ове матрице конфузије. Следећи код je коришћен како би се одштампале метрике и нацртао график *ROC* криве.

.. code-block:: python
    :linenos:

    # Compute the classification report
    cr = classification_report(y_test, predictions_knn)
    print(cr)

    # Compute the accuracy score
    accuracy = accuracy_score(y_test, predictions_knn)
    print(f'Accuracy: {accuracy:.2f}')

    # Compute the precision score
    precision = precision_score(y_test, predictions_knn, average='weighted')
    print(f'Precision: {precision:.2f}')

    # Compute the recall score
    recall = recall_score(y_test, predictions_knn, average='weighted')
    print(f'Recall: {recall:.2f}')

    # Compute the F1 score
    f1 = f1_score(y_test, predictions_knn, average='weighted')
    print(f'F1 Score: {f1:.2f}')

    # Compute the balanced accuracy score
    balanced_accuracy = balanced_accuracy_score(y_test, predictions_knn)
    print(f'Balanced Accuracy: {balanced_accuracy:.2f}')

    # Compute the ROC AUC score
    roc_auc = roc_auc_score(y_test, predictions_knn, average='weighted', multi_class='ovr')
    print(f'ROC AUC: {roc_auc:.2f}')

    # Compute the ROC curve
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    n_classes = 2
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test, predictions_knn)
        roc_auc[i] = roc_auc_score(y_test, predictions_knn)


.. list-table:: Класификациони извештај
  :widths: 25 25 25 25 25
  :header-rows: 1
  :stub-columns: 1

  * - 
    - precision
    - recall
    - f1-score
    - support
  * - 0
    - 0.82
    - 0.88
    - 0.85
    - 4256
  * - 1
    - 0.73
    - 0.62
    - 0.67
    - 2140
  * - 
    -
    -
    -
    -
  * - accuracy
    - 
    -
    - 0.79
    - 6396
  * - macro avg
    - 0.77
    - 0.75
    - 0.76
    - 6396
  * - weighted avg
    - 0.79
    - 0.79
    - 0.79
    - 6396

Главна разлика између classification_report и одвојених метрика као што су accuracy_score или precision_score (из scikit-learn) је у обиму и детаљима резултата:

classification_report:

* Ова функција пружа свеобухватан преглед учинка класификације. Враћа:
* Прецизност, Поновљеност, F1-скор за сваку класу посебно.
* Макро и пондерисане просеке ових метрика у свим класама.
* Подршку (број узорака) по класи.

precision_score, recall_score...:

* Ово су појединачне метрике израчунате одвојено:
* accuracy_score враћа укупну тачност (тачна предвиђања / укупна предвиђања).
* precision_score враћа метрику прецизности, али морате експлицитно дефинисати усредњавање (average='binary', 'micro', 'macro', 'weighted').

.. code-block:: none

    Accuracy: 0.79
    Precision: 0.79
    Recall: 0.79
    F1 Score: 0.79
    Balanced Accuracy: 0.75
    ROC AUC: 0.75

.. code-block:: python
    :linenos:

    # Plot the ROC curve
    fig, ax = plt.subplots(figsize=(8, 8))
    for i in range(n_classes):
        ax.plot(fpr[i], tpr[i], label='ROC curve (area = %0.2f)' % roc_auc[i])

    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Receiver Operating Characteristic (ROC) Curve')
    ax.legend(loc='lower right')
    plt.savefig('../reports/images/roc_curve_knn.png')
    plt.show()

.. figure:: images/roc_curve_knn.png

    Приказ ROC криве за предикцију моделом најближих суседа.

График изнад интерпретирамо на начин да креирани модел има солидан однос између лажно позитивних и стварно позитивних предикција. Сива испрекидана линија на графику представља средину, односно површину 0.5 испод криве. Модели који имају дијаграм слични сивој испрекиданој линији довољно су добри колико и бацање новчића приликом бинарне класификације. Идеални случај површине испод криве износи 1 али би то био индикатор на преучен модел. У нашем случају, модел је приближно на средини.

**Скалирање података пре тренирања модела**

Скалирање података у великом броју случајева може унапредити перформансе модела. У претходним секцијама приметили смо да обележја нашег скупа података немају сличне распоне па тако имамо доста обележја чија је вредност око нуле, док постоје и она чија је просечна вредност 200+. Обзиром да радимо са алгоритмом најближих суседа сматрамо да је адекватно довести обележја на сличан распон и поновити тренирање. За ове потребе, искористићемо неколико врста scaler-а из библиотеке *scikit-learn* и упоредити који scaler има најбољи утицај на наше податке.
За скалирање података коришћени су следећи приступи: *StandardScaler*, *MinMaxScaler*, *MaxAbsScaler* и *RobustScaler*. Опис или референца $$

DOMACI: Направити Пајтон скрипту која ће у петљи применити сваки од поменутих приступа и приказати ROC криву. Да ли су се резултати побољшали?
Решење је дато ту и ту $$

sklearn.linear_model.LogisticRegression
---------------------------------------

У овом одељку рада, користићемо један од класичних и често коришћених алгоритама машинског учења за бинарну и вишекласну класификацију  - логистичку регресију. Овај алгоритам, који је имплементиран кроз *LogisticRegression* класу из библиотеке *scikit-learn*, представља алгоритам који је једноставан за имплементацију и интерпретацију, а уједно пружа и солидне резултате у класификацији.

Логистичка регресија је линеаран модел који се користи за процену вероватноће да одређени улаз припада једној од могућих класа. Функционише тако што користи логистичку функцију како би се предвиђања ограничила на опсег измећу 0 и 1, што је корисно када радимо са вероватноћама. Предности логистичке регресије укључују једноставност интерпретације коефицијената и могућност примене на бинарне и вишекласне проблеме. Недостатак може бити ограничена способност модела да добро ради са комплексним, нелинеарним односима у подацима, због чега  логистичка регресија често даје боље резултате када се подаци трансформишу или користе у комбинацији са нелинеарним функцијама.

Да бисмо креирали модел логистичке регресије, користимо *LogisticRegression* класу из *scikit-learn* библиотеке. У овом слушају, одлучили смо се за коришћење *L2* регуларизације, што је стандардна поставка која помаже у спречавању прекомерног прилагођавања модела на скуп за обуку.

.. code-block:: python
    :linenos:

    # Make Logistic Regression model
    from sklearn.linear_model import LogisticRegression

    model_lr = LogisticRegression(penalty='l2', dual=False, tol=0.0001, C=1.0, fit_intercept=True,
                                intercept_scaling=1, class_weight=None, random_state=42, solver='lbfgs',
                                max_iter=1000, multi_class='auto', verbose=0, warm_start=False, n_jobs=None,
                                l1_ratio=None)

    # Train model
    model_lr.fit(X_train, y_train)

    # Use predict method on test data
    y_pred_lr = model_lr.predict(X_test)

Изнад наведени код, креира инстанцу модела логистичке регресије са стандардним параметрима и затим тренира модел користећи скуп за обуку *X_train* и  *y_train*. Након што смо обучили модел, користимо методу ``predict`` да бисмо класификовали податке из скупа за тестирање. 

**Анализа метрика добијеног модела**

Затим, евалуирамо перформансе модела користећи различите метрике класификације које су у претходним секцијама детаљније описане. На основу добијене тачности модела, можемо да кажемо да је модел исправно класификовао 80% узорака из скупа за тестирање. Ово је генерално добар резултат, али може зависити и од баланса класа у скупу података. Приказане резултате у наставку проверити користећи сличан приступ и кôд као у потсекцији изнад. 

.. code-block:: none

    Accuracy: 0.80
    Precision: 0.79
    Recall: 0.80
    F1 Score: 0.79
    Balanced Accuracy: 0.76
    ROC AUC: 0.76

.. figure:: images/roc_curve_lr.png

    Приказ ROC криве модела добијеног помоћу логистичке регресије.

.. figure:: images/confusion_matrix_lr.png

    Матрица конфузије модела добијеног помоћу логистичке регресије.

.. list-table:: Класификациони извештај
  :widths: 25 25 25 25 25
  :header-rows: 1
  :stub-columns: 1

  * - 
    - precision
    - recall
    - f1-score
    - support
  * - 0
    - 0.82
    - 0.89
    - 0.85
    - 4256
  * - 1
    - 0.74
    - 0.62
    - 0.68
    - 2140
  * - 
    -
    -
    -
    -
  * - accuracy
    - 
    -
    - 0.80
    - 6396
  * - macro avg
    - 0.78
    - 0.76
    - 0.76
    - 6396
  * - weighted avg
    - 0.79
    - 0.80
    - 0.79
    - 6396

sklearn.neural_network.MLPClassifier
------------------------------------

*MLPClassifier* из библиотеке *sklearn.neural_network* представља имплементацију вишеслојног перцептрона (*Multi-Layer Perceptron - MLP*), који је део шире категорије вештачких неуронских мрежа. *MLP* се корити за решавање проблема класификације применом више слојева перцептрона, који су повезани један за другим, стварајући хијерархијску структуру. Сваки перцептрон, односно неурон, прима улазне податке, обрађује их кроз своје активационе функције, и прослеђује излаз следећем слоју неурона или крајњем излазу.

Следећи кораци приказују како се креира модел, тренира, врши предикција, и анализира излаз користећи *MLPClassifier*.

Као и код претходних модела, први корак је креирање инстанце *MLPClassifier*-a. У овом примеру, користимо основне хиперпараметре, али ови параметри могу бити прилагођени специфичним потребама. Можда слика мреже $$.

.. code-block:: python
    :linenos:

    from sklearn.preprocessing import StandardScaler
    from sklearn.neural_network import MLPClassifier

    # Scale the training and test sets
    X_train_scaled = StandardScaler().fit_transform(X_train)
    X_test_scaled = StandardScaler().transform(X_test)

    # Make model
    model_mlp = MLPClassifier(
        hidden_layer_sizes=(100, 100, 100),
        activation='relu',
        solver='adam',
        alpha=0.0001,
        batch_size='auto',
        learning_rate='constant',
        learning_rate_init=0.001,
        power_t=0.5,
        max_iter=1000,
        shuffle=True,
        random_state=42,
        tol=0.0001,
        verbose=False,
        warm_start=False,
        momentum=0.9,
        nesterovs_momentum=True,
        early_stopping=False,
        validation_fraction=0.1,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-08,
        n_iter_no_change=10,
        max_fun=15000
    )

    # Train model
    model_mlp.fit(X_train_scaled, y_train)

    # Use predict method on test data
    y_pred_mlp = model_mlp.predict(X_test_scaled)

У наставку су приказани класификациони извештај, матрица конфузије и *ROC* крива модела за стандардно скалирање података.

.. list-table:: Класификациони извештај
  :widths: 25 25 25 25 25
  :header-rows: 1
  :stub-columns: 1

  * - 
    - precision
    - recall
    - f1-score
    - support
  * - 0
    - 0.88
    - 0.90
    - 0.89
    - 4256
  * - 1
    - 0.79
    - 0.77
    - 0.78
    - 2140
  * - 
    -
    -
    -
    -
  * - accuracy
    - 
    -
    - 0.86
    - 6396
  * - macro avg
    - 0.84
    - 0.83
    - 0.84
    - 6396
  * - weighted avg
    - 0.85
    - 0.86
    - 0.85
    - 6396

.. figure:: images/confusion_matrix_mlp_scaled_standard.png

    Матрица конфузије модела добијеног помоћу неуронских мреже (стандардно скалирање података).


.. figure:: images/roc_curve_mlp_scaled_standard.png

    *ROC* крива модела (стандардно скалирање података).

На основу добијених резултата, модел показује солидне перформансе са тачношћу од 86%. Међутим, нешто ниже вредности за избалансирану тачност и *ROC AUC* указују на то да модел можда не разликује довољно добро између различитих класа, али разлике су незнатне и могу се занемарити.

Домаћи. Проверити резултате када се користи неки други приступ за скалирање података $$.


sklearn.neural_network.RandomForestClassifier
---------------------------------------------

Следећи алгоритам који ћемо користити за креирање модела машинског учења је *RandomForestClassifier*, такође из библиотеке *Scikit-Learn*. Овај алгоритам представља моћан ансамбл метод који комбинује велики број стабала одлучивања, сваки од њих трениран на различитим подскуповима оригиналног скупа података. Уместо да се ослања на једно стабло, *RandomForestClassifier* прави „шуму” стабала, где свака одлука о класификацији представља глас једног стабла. Коначна предикција се добија гласањем већине или израчунавањем просека предикције свих стабала, што доводи до тачнијих и стабилнијих резултата.

Овај приступ има две главне предности:

* Смањује ризик од преучавања (енг. *overfitting*): Стабла функционишу независно једно од другог и свако има различит подскуп података и карактеристика.
* Побољшава робусност и тачност модела: Комбинује више перспектива уместо да се ослања на једно стабло које може бити склоно грешкама или нестабилности.

*RandomForestClassifier* је посебно ефикасан у раду са великим и сложеним скуповима података где једноставнији модели, попут *KNeighborsClassifier*-а, не дају довољно добре резултате. Слично као и код осталих објеката библиотеке *Scikit-Learn*, интерфејс за рад је исти. 

Почињемо од укључивања потребне класе. Затим, креирамо инстанцу дате класе уз прослеђивање потребних параметара. Параметри који се прослеђују приликом креирања инстанце *RandomForestClassifier*-а могу се додатно оптимизовати поступком под називом оптимизација хиперпараметара обзиром да за различите вредности параметара креирани модел може бити доста бољи или лошији. У нашем случају, одлучили смо се за подразумеване параметре. Неки од занимљивих параметара који доста могу утицати на процес тренирања модела су:

* *n_estimators*: представља број стабала одлучивања која представљају „шуму”
* *max_depth*: максимална дубина до које стабло одлучивања може креирати чворове одлуке. Што је овај параметар већи одлуке ће се доносити коришћењем већег броја поређења. Са друге стране, уколико је овај параметар доста мали одлуке се могу донети са недовољно провера.
* *criterion*: критеријум по којем се одређује који предиктор је најзначајнији у одређеном чвору одлуке.
* *random_state*: сид за генерисање насумичних бројева за поделу скупа података и сл. Значајан је за могућност поновног добијања истих резултата.

Следећи корак је позив методе ``fit()`` са прослеђеним променљивама и лабелом како би се извршило „тренирање” модела.
 
Као резултат ове функције имамо модел који можемо користити за предикцију позивом функције ``predict`` са прослеђеним променљивама (енг. *features*) за које желимо да знамо да ли је корисник отказао резервацију или не.

.. code-block:: python
    :linenos:

    from sklearn.ensemble import RandomForestClassifier

    # create Random Forest classifier
    model = RandomForestClassifier(
      n_estimators=100,                   # Number of trees in the forest
      criterion='gini',                   # Function to measure the quality of a split
      max_depth=None,                     # Maximum depth of the tree
      min_samples_split=2,                # Minimum number of samples required to split an internal node
      min_samples_leaf=1,                 # Minimum number of samples required to be at a leaf node
      min_weight_fraction_leaf=0.0,       # Minimum weighted fraction of the sum total of weights
      max_features='sqrt',                # Number of features to consider when looking for the best split
      max_leaf_nodes=None,                # Grow trees with max_leaf_nodes in best-first fashion
      min_impurity_decrease=0.0,          # A node will be split if this split induces a decrease of the impurity greater than or equal to this value
      bootstrap=True,                     # Whether bootstrap samples are used when building trees
      oob_score=False,                    # Whether to use out-of-bag samples to estimate the generalization accuracy
      n_jobs=None,                        # The number of jobs to run in parallel
      random_state=42,                    # Seed of the pseudo random number generator
      verbose=1,                          # Controls the verbosity when fitting and predicting
      warm_start=False,                   # When set to True, reuse the solution of the previous call to fit and add more estimators to the ensemble
      class_weight=None,                  # Weights associated with classes in the form {class_label: weight}
      ccp_alpha=0.0,                      # Complexity parameter used for Minimal Cost-Complexity Pruning
      max_samples=None                    # If bootstrap is True, the number of samples to draw from X to train each base estimator
    )

    # Fit the model
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

Матрицу конфузије генеришемо како би имали иницијални графички приказ у расподелу како је наш модел класификовао податке.

.. figure:: images/confusion_matrix_rf.png

  Матрица конфузије модела добијеног помоћу *RandomForestClassifier*-а.

Са дате матрице конфузије на скупу података за тестирање видимо да је наш модел направио укупно 685 погрешних класификација од укупно више од 6000 опсервација. Ови бројеви у одговарајућим пољима матрице конфузије наслућују добре резултате наредних метрика. Штампањем извештаја о класификацији имамо увид у додатне податке о моделу као што је тачност модела од 89% и висока вредност осталих метрика.

.. list-table:: Класификациони извештај
  :widths: 25 25 25 25 25
  :header-rows: 1
  :stub-columns: 1

  * - 
    - precision
    - recall
    - f1-score
    - support
  * - 0
    - 0.90
    - 0.94
    - 0.92
    - 4256
  * - 1
    - 0.87
    - 0.80
    - 0.83
    - 2140
  * - 
    -
    -
    -
    -
  * - accuracy
    - 
    -
    - 0.89
    - 6396
  * - macro avg
    - 0.89
    - 0.87
    - 0.88
    - 6396
  * - weighted avg
    - 0.89
    - 0.89
    - 0.89
    - 6396


На основу осталих метрика, као и графика ROC криве закључујемо да се креирани модел показао изузетно добро над добијеним подацима са резултатом од скоро 90% за све метрике што овај модел чини доста добрим.

.. figure:: images/roc_curve_rf.png

  *ROC* крива модела добијеног помоћу *RandomForestClassifier*-а.


xgboost.XGBClassifier
---------------------

*XGBoost (Extreme Gradient Boosting)* je један од најпопуларнијих и најефикаснијих алгоритама за машинско учење, посебно у проблемима класификације и регресије. У овом раду, *XGBoostClassifier* ће бити коришћен за решавање проблема класификације у контексту предвиђања резервација у хотелима. Циљ је да се испита његова ефикасност и способност разликовања различитих класа у скупу података, као и утицај различитих техника скалирања на перформансе модела.

Први корак је креирање модела *XGBoostClassifier*-a, користимо библиотеку xgboost. Прво, истанцирамо *XGBClassifier* објекат, а затим дефинишемо одговарајуће хиперпараметре модела. Подесили смо уобичајене хиперпараметре, који укључују параметре са кода датог испод.

.. code-block:: python
    :linenos:

    from xgboost import XGBClassifier

    model_xgb = XGBClassifier(
        max_depth=3,
        learning_rate=0.1,
        n_estimators=100,
        verbosity=1,
        objective='binary:logistic',
        booster='gbtree',
        tree_method='auto',
        n_jobs=1,
        gpu_id=-1,
        gamma=0,
        min_child_weight=1,
        max_delta_step=0,
        subsample=1,
        colsample_bytree=1,
        colsample_bylevel=1,
        colsample_bynode=1,
        reg_alpha=0,
        reg_lambda=1,
        scale_pos_weight=1,
        base_score=0.5,
        random_state=42,
        missing=0, 
        num_parallel_tree=1,
        importance_type='gain',
    )

    # Train model
    model_xgb.fit(X_train, y_train)

    # Use predict method on test data
    y_pred_xgb = model_xgb.predict(X_test)

Након што је модел обучен, важно je проценити његове перформансе користећи одговарајуће метрике. У контексту класификационих проблема, користимо наредне метрике дате у резултатима испод.

.. code-block:: none

  Accuracy: 0.85
  Precision: 0.84
  Recall: 0.85
  F1 Score: 0.84
  Balanced Accuracy: 0.81
  ROC AUC: 0.81

Из добијених резултата, можемо да закључимо да има високу тачност, конкретно 85%, што сугерише да модел добро генерализује на тест скупу података. Поред тога, такође има и високу прецизност, одзив, F1 скор, балансирану тачност и *ROC AUC* вредност.

Графички приказ перформанси може се постићи цртањем *ROC AUC* криве и приказом матрице конфузије. *ROC AUC* крива даје увид у компромис између стопе лажно позитивних и стопе тачно позитивних класификација, док матрица конфузије даје увид у тачне и погрешне класификације модела за сваку класу.

.. figure:: images/confusion_matrix_xgb.png

    Матрица конфузије модела добијеног помоћу *XGBoost*-а.


.. figure:: images/roc_curve_xgb.png

    Приказ ROC криве модела добијеног помоћу *XGBoost*-а.

На горе приказаном извештају, видимо детаљне перформансе класификационог модела за сваку класу засебно, као и укупне метрике.


Поређење свих модела
--------------------

Након што смо истренирали све модел (KNN, Logistic Regression, MLP, Random Forest, XGBoost), време је да их међусобно упоредимо и донесемо закључак о томе који модел је најбољи за наш проблем предвиђања отказивања хотелских резервација.

**Креирање табеле са резултатима:**

.. code-block:: python
   :linenos:

   import pandas as pd
   import numpy as np
   import matplotlib.pyplot as plt
   import seaborn as sns

   # Креирање DataFrame-а са резултатима свих модела
   # Напомена: Ове вредности су преузете из секција изнад
   results_comparison = pd.DataFrame({
       'Модел': [
           'KNN',
           'Logistic Regression',
           'MLP (StandardScaler)',
           'Random Forest',
           'XGBoost'
       ],
       'Accuracy': [0.79, 0.80, 0.86, 0.89, 0.85],
       'Precision': [0.79, 0.79, 0.85, 0.89, 0.84],
       'Recall': [0.79, 0.80, 0.86, 0.89, 0.85],
       'F1-Score': [0.79, 0.79, 0.85, 0.89, 0.84],
       'Balanced Accuracy': [0.75, 0.76, 0.83, 0.87, 0.81],
       'ROC-AUC': [0.75, 0.76, 0.83, 0.87, 0.81]
   })

   print("="*90)
   print("УПОРЕДНИ ПРЕГЛЕД СВИХ МОДЕЛА")
   print("="*90)
   print(results_comparison.to_string(index=False))

   # Чување резултата у CSV за касније анализе
   results_comparison.to_csv('../reports/model_comparison_results.csv', index=False)
   print("\n✓ Резултати сачувани у: ../reports/model_comparison_results.csv")

.. list-table:: Упоредни преглед перформанси модела
   :widths: 25 12 12 12 12 15 12
   :header-rows: 1
   :stub-columns: 1

   * - Модел
     - Accuracy
     - Precision
     - Recall
     - F1-Score
     - Balanced Acc
     - ROC-AUC
   * - KNN
     - 0.79
     - 0.79
     - 0.79
     - 0.79
     - 0.75
     - 0.75
   * - Logistic Regression
     - 0.80
     - 0.79
     - 0.80
     - 0.79
     - 0.76
     - 0.76
   * - MLP (StandardScaler)
     - 0.86
     - 0.85
     - 0.86
     - 0.85
     - 0.83
     - 0.83
   * - **Random Forest**
     - **0.89**
     - **0.89**
     - **0.89**
     - **0.89**
     - **0.87**
     - **0.87**
   * - XGBoost
     - 0.85
     - 0.84
     - 0.85
     - 0.84
     - 0.81
     - 0.81

**Визуализација поређења:**

.. code-block:: python
   :linenos:

   # Визуализација - Bar plot за све метрике
   fig, axes = plt.subplots(2, 3, figsize=(20, 12))
   axes = axes.flatten()

   metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Balanced Accuracy', 'ROC-AUC']
   colors = plt.cm.viridis(np.linspace(0, 1, len(results_comparison)))

   for idx, metric in enumerate(metrics):
       # Bar plot
       bars = axes[idx].bar(
           results_comparison['Модел'],
           results_comparison[metric],
           color=colors,
           edgecolor='black',
           alpha=0.8
       )

       # Обоји најбољи модел (максимална вредност)
       max_idx = results_comparison[metric].idxmax()
       bars[max_idx].set_color('gold')
       bars[max_idx].set_edgecolor('darkred')
       bars[max_idx].set_linewidth(3)

       axes[idx].set_title(f'{metric}', fontsize=14, fontweight='bold')
       axes[idx].set_ylabel('Вредност', fontsize=12)
       axes[idx].set_ylim([0.70, 0.95])
       axes[idx].tick_params(axis='x', rotation=30)
       axes[idx].grid(axis='y', linestyle='--', alpha=0.5)

       # Додај вредности изнад стубова
       for i, (bar, val) in enumerate(zip(bars, results_comparison[metric])):
           height = bar.get_height()
           axes[idx].text(
               bar.get_x() + bar.get_width() / 2.0,
               height + 0.005,
               f'{val:.2f}',
               ha='center',
               va='bottom',
               fontweight='bold',
               fontsize=10
           )

   plt.tight_layout()
   plt.savefig('../reports/images/model_comparison_all_metrics.png', dpi=300, bbox_inches='tight')
   plt.show()

.. .. figure:: images/model_comparison_all_metrics.png
..     :width: 100%

    Графички приказ поређења свих модела по метрикама

**Хеатмапа за лакше поређење:**

.. code-block:: python
   :linenos:

   # Heatmap за боље визуелно поређење
   fig, ax = plt.subplots(figsize=(14, 7))

   # Припрема података за heatmap
   data_for_heatmap = results_comparison.set_index('Модел').T

   # Креирање heatmap-е
   sns.heatmap(
       data_for_heatmap,
       annot=True,
       fmt='.2f',
       cmap='YlGnBu',
       linewidths=0.5,
       cbar_kws={'label': 'Вредност метрике'},
       vmin=0.70,
       vmax=0.90,
       ax=ax
   )

   ax.set_title('Heatmap поређења свих модела и метрика', fontsize=16, fontweight='bold')
   ax.set_xlabel('Модел', fontsize=13)
   ax.set_ylabel('Метрика', fontsize=13)

   plt.tight_layout()
   plt.savefig('../reports/images/model_comparison_heatmap.png', dpi=300, bbox_inches='tight')
   plt.show()

.. .. figure:: images/model_comparison_heatmap.png
..     :width: 100%

    Heatmap поређење модела - светлије боје означавају боље перформансе

**Radar chart за мултидимензионално поређење:**

.. code-block:: python
   :linenos:

   from math import pi

   # Radar (Spider) Chart
   categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Balanced\nAccuracy', 'ROC-AUC']
   N = len(categories)

   # Креирање углова за сваку осу
   angles = [n / float(N) * 2 * pi for n in range(N)]
   angles += angles[:1]  # Затварање круга

   # Иницијализација графика
   fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

   # Додавање података за сваки модел
   colors_radar = ['blue', 'green', 'orange', 'red', 'purple']
   for idx, row in results_comparison.iterrows():
       values = row[['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Balanced Accuracy', 'ROC-AUC']].values.flatten().tolist()
       values += values[:1]  # Затварање круга

       ax.plot(angles, values, 'o-', linewidth=2, label=row['Модел'], color=colors_radar[idx])
       ax.fill(angles, values, alpha=0.15, color=colors_radar[idx])

   # Подешавање графика
   ax.set_xticks(angles[:-1])
   ax.set_xticklabels(categories, size=11)
   ax.set_ylim(0.70, 0.95)
   ax.set_yticks([0.75, 0.80, 0.85, 0.90])
   ax.set_yticklabels(['0.75', '0.80', '0.85', '0.90'], size=10)
   ax.set_title('Radar Chart - Мултидимензионално поређење модела', size=15, fontweight='bold', pad=20)
   ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
   ax.grid(True)

   plt.tight_layout()
   plt.savefig('../reports/images/model_comparison_radar.png', dpi=300, bbox_inches='tight')
   plt.show()

.. .. figure:: images/model_comparison_radar.png
..     :width: 80%

..     Radar chart - што је крива даља од центра, модел има боље перформансе


Анализа резултата и закључци
----------------------------

**1. Најбољи модел: Random Forest (Победник)**

Random Forest модел је постигао најбоље резултате на свим метрикама:

- **Accuracy: 0.89** - Најтачнији модел од свих тестираних

- **F1-Score: 0.89** - Одличан баланс између Precision и Recall

- **ROC-AUC: 0.87** - Одлична способност разликовања између класа

- **Balanced Accuracy: 0.87** - Подједнако добар на обе класе

**Предности Random Forest за овај проблем:**

- Робустан на outliere и шум у подацима
- Не захтева скалирање података
- Пружа увид у важност обележја (feature importance)
- Мала склоност ка преучавању захваљујући ансамбл приступу
- Добро ради са мешаним типовима података (категоријска + нумеричка)

**2. Други најбољи: XGBoost (F1=0.84)**

XGBoost је такође показао солидне перформансе:

- Близу Random Forest-у у перформансама
- Брже време тренирања од Random Forest-а (са подразумеваним параметрима)
- Могућност даљег побољшања кроз hyperparameter tuning

**3. Треће место: MLP - Неуронске мреже (F1=0.85)**

MLP је показао добре резултате, посебно када су подаци скалирани:

- Солидне перформансе са basic архитектуром (3 слоја)
- Потенцијал за даље побољшање оптимизацијом архитектуре
- Захтева скалирање података и дуже време тренирања

**4. Линеарни модели: Logistic Regression (F1=0.79)**

Logistic Regression је најједноставнији модел:

- Брзо тренирање и предикција
- Лако интерпретабилни коефицијенти
- Добар baseline модел, али недовољан за сложеније обрасце

**5. Најслабији: KNN (F1=0.79)**

KNN је показао најлошије резултате:

- Спор при предикцији (мора да прође кроз све податке)
- Осетљив на "curse of dimensionality" (велики број обележја)
- Без скалирања података показује лоше резултате

**Занимљива запажања:**

**Разлика између Random Forest и KNN**: 10 процентних поена! Ово показује колико избор модела може да утиче на резултате.

**Конзистентност метрика**: Код Random Forest све метрике су око 0.89, што показује да је модел балансиран и стабилан.

**Небалансираност**: Balanced Accuracy је увек нижа од обичне Accuracy, што потврђује да наш скуп има небалансираност класа (67% vs 33%).


Препоруке за даље побољшање
---------------------------

**За Random Forest модел (наш избор):**

1. **Hyperparameter Tuning**: Оптимизација параметара као што су:
   - ``n_estimators`` (број стабала)
   - ``max_depth`` (дубина стабала)
   - ``min_samples_split``, ``min_samples_leaf``
   - ``max_features``

2. **Feature Engineering**: Креирање нових обележја базираних на domain knowledge

3. **Feature Selection**: Уклањање ирелевантних обележја (видети поглавље 9)

4. **Ensemble стратегије**: Комбиновање Random Forest са XGBoost (voting или stacking)

5. **Третман небалансираности**: Примена SMOTE, class weighting, или других техника

**Очекивана побољшања:**

Са hyperparameter tuningом и feature selection-ом, реално је очекивати F1-score око **0.91-0.92** за Random Forest модел.

**Коначна препорука:**

За продукцију препоручујемо **Random Forest** модел из следећих разлога:

✓ Највише перформансе

✓ Стабилност и робусност

✓ Интерпретабилност (feature importance)

✓ Не захтева сложену предпроцесирање (скалирање)

✓ Добро генерализује на нове податке

У следећем поглављу (Feature Selection) истражићемо како даље побољшати модел кроз одабир најважнијих обележја.
