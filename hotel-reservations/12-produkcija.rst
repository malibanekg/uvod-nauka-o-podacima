.. _hotel_produkcija:

Постављање модела у продукцију
===============================

У поглављу :ref:`project_lifecycle` уведен је општи, теоријски преглед фазе коришћења и одржавања модела у продукцији — разлика између групних предвиђања (енг. *batch prediction*) и предвиђања у реалном времену, решења која се извршавају на серверу у односу на уграђена решења, као и изазови попут промене расподеле улазних података (енг. *data drift*) и промене односа између улазних података и циљне променљиве (енг. *concept drift*). Ово поглавље тај општи преглед претвара у конкретан, радни пример: финални, оптимизовани модел машинског учења, развијен у поглављу :ref:`hotel_modeli` (случајна шума, *ROC AUC* = 0,9435), припремамо за употребу кроз *REST API* сервис помоћу библиотеке *BentoML*, спреман да прихвати *HTTP* захтев и врати предикцију у реалном времену.

Зашто случајна шума
-------------------

Подсећања ради, случајна шума је у закључку поглавља :ref:`hotel_modeli` изабрана као примарни кандидат за даљу употребу — захваљујући највећој *ROC AUC* вредности међу свих шест тестираних модела (уз то и најбољим резултатима по свим осталим праћеним метрикама — тачност, *F1* мера, прецизност и одзив за класу „Canceled”), отпорности на шум, одсуству потребе за скалирањем обележја и уграђеној могућности одређивања важности обележја. Управо та комбинација особина (добре перформансе уз једноставно и брзо извршавање предвиђања, без зависности од скалера чије параметре треба пренети заједно са моделом) чини га и изборoм који се најлакше интегрише у продукцијско окружење.

Обједињавање кодирања и модела у један радни ток
------------------------------------------------

До сада је кодирање обележја (ординално за *no_of_weekend_nights* / *no_of_week_nights*, *one-hot* за номиналне категорије) рађено као посебан корак, одвојен од самог модела. Овај приступ је погодан за истраживање и поређење модела, али непрактичан за продукцију. Сервис који прихвата сирове податке од клијента не треба да захтева да клијент сам правилно спроведе идентично кодирање; уместо тога, кодирање и модел обједињујемо у један ``sklearn.Pipeline``, тако да читав процес (од улазних вредности обележја до коначне предикције) буде инкапсулиран у једном објекту са јединственим ``fit``/``predict`` интерфејсом.

.. admonition:: Зашто ColumnTransformer уместо прилагођених функција за кодирање?
   :class: teorija

   Помоћне функције *apply_one_hot_encoding* и *apply_ordinal_encoding*, коришћене кроз цело поглавље :ref:`hotel_modeli`, погодне су за истраживачки рад у свесци — свака враћа нови ``DataFrame`` и спреман кодер, што олакшава проверу међукорака. За сервис који се чува и учитава као један артефакт практичније је користити ``sklearn.compose.ColumnTransformer``, јер он комбинуje више кодера над различитим колонама у један трансформатор који се, заједно са моделом, чува, учитава и позива кроз исти, стандардни *scikit-learn* интерфејс, без потребе за посебним помоћним функцијама на страни сервиса.

.. code-block:: python
   :linenos:

   import pandas as pd
   from sklearn.ensemble import RandomForestClassifier
   from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
   from sklearn.compose import ColumnTransformer
   from sklearn.pipeline import Pipeline

   train = pd.read_csv('../../data/ml/hotel_train_final.csv')
   test  = pd.read_csv('../../data/ml/hotel_test_final.csv')

   X_train = train.drop('booking_status', axis=1)
   y_train = train['booking_status']
   X_test  = test.drop('booking_status', axis=1)
   y_test  = test['booking_status']

   ordinal_cols = {
       'no_of_weekend_nights': ['0', '1', '2', '3+'],
       'no_of_week_nights':    ['0', '1-2', '3-5', '6+'],
   }
   onehot_cols = ['type_of_meal_plan', 'room_type_reserved', 'market_segment_type']

   preprocess = ColumnTransformer(
      transformers=[
          ('ordinal', OrdinalEncoder(categories=list(ordinal_cols.values())), list(ordinal_cols.keys())),
          ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore'), onehot_cols),
      ],
      remainder='passthrough',
      force_int_remainder_cols=False,
   )

   best_params = dict(
       n_estimators=200,
       max_depth=30,
       min_samples_split=2,
       min_samples_leaf=1,
       max_features='log2',
       random_state=42,
       n_jobs=-1,
   )

   model_pipeline = Pipeline([
       ('preprocess', preprocess),
       ('model', RandomForestClassifier(**best_params)),
   ])

   model_pipeline.fit(X_train, y_train)

Хиперпараметри (``n_estimators``, ``max_depth``, ``min_samples_split``, ``min_samples_leaf``, ``max_features``) преузети су директно из резултата *RandomizedSearchCV*-а спроведеног у поглављу :ref:`hotel_modeli`, тако да је циљ овог поглавља постављање већ изабраног модела, а не понављање претраге хиперпараметара.

Пре чувања модела, проверавамо да ли овако дефинисан ток обраде даје резултате у складу са перформансама које су раније приказане у уџбенику:

.. code-block:: none

   Accuracy: 0.8971
   F1 (w):   0.8959
   ROC AUC:  0.9436

Добијени *ROC AUC* (0,9436) занемарљиво одступа од раније пријављеног (0,9435), иако су кодиране вредности у оба приступа потпуно идентичне (``ColumnTransformer`` производи бит-за-бит исте бројеве као и помоћне функције из поглавља :ref:`hotel_modeli`). Узрок је искључиво **редослед колона** у улазној матрици: *RandomForestClassifier* са ``max_features='log2'`` на сваком чвору бира случајан подскуп колона **по позицији индекса**, не по имену, па исти ``random_state=42`` при другачијем распореду колона бира друге стварне колоне на сваком кораку, дајући благо другачији, али ваљан ансамбл стабала. Ова разлика сама по себи не указује на грешку у имплементацији тока обраде, већ представља очекивану последицу случајног избора обележја у алгоритму случајне шуме.

.. admonition:: Алтернатива — редукован скуп од 10 обележја
   :class: teorija

   Овде смо задржали пун скуп од 17 обележја, пошто је то примарно изабрани модел из закључка поглавља :ref:`hotel_modeli`. Поглавље :ref:`feature_selection` ипак препоручује и алтернативу за случајеве где је циљ лакша продукција: редукован скуп од 10 обележја које је препоручио *RFECV* (*lead_time*, *avg_price_per_room*, *arrival_date*, *arrival_month*, *arrival_year*, *no_of_adults*, *no_of_week_nights*, *no_of_weekend_nights*, *has_special_requests* и *market_segment_type_Online*) — мање података за прикупљање и одржавање, уз занемарљиву разлику у тачности (мање од 0,1 процентног поена), и чак благо виши *ROC AUC* и одзив за класу „Canceled” у односу на пун скуп обележја.

   Ако би читалац желео да ову алтернативу примени овде, довољно би било проширити ``model_pipeline`` додатним кораком селекције колона непосредно после ``preprocess`` корака, који задржава само наведених 10 колона пре прослеђивања класификатору. Сервис (шема ``BookingRequest`` и позив ``predict``) при томе остаје потпуно непромењен — ток обраде и даље прима исте сирове улазе, а сам интерно одбацује вишак *one-hot* колона (нпр. *market_segment_type_Corporate*) пре тренирања и предикције.

BentoML — чување и верзионисање модела
--------------------------------------

*BentoML* је *Python* библиотека за припрему модела машинског учења у стандардизоване, преносиве артефакте (*Bento*) и њихово излагање као *REST API* сервиса, без потребе за ручним писањем *Flask*/*FastAPI* сервера или *Docker* конфигурације од нуле. Модел се чува у локалном складишту помоћу функције ``bentoml.sklearn.save_model``, која прихвата било који *scikit-learn*-компатибилан естиматор — укључујући и цео ток обраде који је управо истрениран:

.. code-block:: python
   :linenos:

   import bentoml

   saved_model = bentoml.sklearn.save_model(
       name='hotel_booking_model',
       model=model_pipeline,
       signatures={
           'predict':       {'batchable': True},
           'predict_proba': {'batchable': True},
       },
       metadata={
           'accuracy': 0.8971,
           'f1_weighted': 0.8959,
           'auc': 0.9436,
       },
   )
   print(f'Сачуван модел: {saved_model.tag}')

.. admonition:: Верзионисање модела у BentoML-у
   :class: teorija

   Сваки позив ``save_model`` методе креира нову, независно означену верзију модела (нпр. ``hotel_booking_model: 2x2jyl6v6whqo3hw``), док ознака ``hotel_booking_model:latest`` увек показује на последњу сачувану верзију. Овај механизам директно одговара на захтев за **верзионисањем** модела, поменут у поглављу :ref:`project_lifecycle` као једна од кључних компоненти стратегије одржавања — омогућава враћање (*rollback*) на претходну верзију модела без поновног тренирања, уколико нова верзија у продукцији покаже лошије резултате.

REST API сервис
-----------------

За разлику од чувања модела, дефиниција самог *REST API* сервиса не пише се унутар *Jupyter* свеске, већ у засебном *Python* модулу — по конвенцији библиотеке *BentoML*. У датотеци ``service.py`` (у истом директоријуму као и свеска *production.ipynb*) дефинисан је сервис са једним *endpoint*-ом, ``/predict``:

.. code-block:: python
   :linenos:

   import bentoml
   import pandas as pd
   from bentoml.models import BentoModel
   from pydantic import BaseModel, Field

   class BookingRequest(BaseModel):
       no_of_adults: int = Field(ge=0)
       no_of_weekend_nights: str
       no_of_week_nights: str
       type_of_meal_plan: str
       room_type_reserved: str
       lead_time: int = Field(ge=0)
       arrival_year: int
       arrival_month: int = Field(ge=1, le=12)
       arrival_date: int = Field(ge=1, le=31)
       market_segment_type: str
       avg_price_per_room: float = Field(ge=0)
       with_children: int = Field(ge=0, le=1)
       has_special_requests: int = Field(ge=0, le=1)

   class BookingResponse(BaseModel):
       booking_status: str
       cancellation_probability: float

   @bentoml.service(
       name="hotel_booking_service",
       resources={"cpu": "1"},
   )
   class HotelBookingService:
       model_ref = BentoModel("hotel_booking_model:latest")

       def __init__(self):
           self.model = bentoml.sklearn.load_model(self.model_ref)

       @bentoml.api
       def predict(self, request: BookingRequest) -> BookingResponse:
           X = pd.DataFrame([request.model_dump()])
           prediction = self.model.predict(X)[0]
           probability = self.model.predict_proba(X)[0, 1]

           return BookingResponse(
               booking_status="Canceled" if prediction == 1 else "Not Canceled",
               cancellation_probability=round(float(probability), 4),
           )

Неколико детаља вреди истаћи:

* **валидација улаза** — класа ``BookingRequest``, заснована на библиотеци *pydantic*, аутоматски проверава тип и опсег сваке вредности (нпр. *arrival_month* мора бити између 1 и 12) пре него што уопште стигне до модела; неисправан захтев добија јасну поруку о грешци уместо да изазове отказ модела усред извршавања;
* **учитавање модела једном, не по захтеву** — модел се иницијализује у конструктору (``__init__``), при покретању сервиса, и остаје учитан у меморији током његовог рада, уместо да се поново учитава при сваком ``/predict`` позиву. Тиме се смањује непотребно кашњење у обради захтева.
* **model_ref = BentoModel('hotel_booking_model:latest')** — увек користи последњу сачувану верзију модела из претходног корака, без потребе да се ознака ручно ажурира при свакој новој верзији.

Покретање сервиса и пример позива
------------------------------------

Сервис се покреће из командне линије, из директоријума у којем се налази фајл *service.py*: ``bentoml serve service:HotelBookingService``

.. .. code-block:: console

..    bentoml serve service:HotelBookingService

.. admonition:: Напомена за Windows кориснике
   :class: teorija

   Опција ``--reload`` (аутоматско рестартовање сервиса при измени кода) ослања се на процесни супервизор *circus*, који на *Windows*-у има познат проблем, а то је да се сервис пријави као покренут и „ослушкује” на наведеном порту, али захтеви ипак бивају одбијени (``Connection refused``). Уколико је аутоматски *reload* неопходан током развоја, користити *Linux*/*macOS* или *WSL*; за потребе овог поглавља довољно је покренути сервис без те опције.

Пратећа порука потврђује да је сервис спреман:

.. code-block:: none

   Starting production HTTP BentoServer from "service:HotelBookingService" listening on http://localhost:3000
   Service hotel_booking_service initialized

Сервис излаже и аутоматски генерисану *Swagger*/*OpenAPI* документацију директно на почетној адреси ``http://localhost:3000`` (не ``/docs``, за разлику од нпр. *FastAPI*-ја), где се ``/predict`` *endpoint* може испробати директно из прегледача, без писања кода. Важно је користити ``http://``, а не ``https://`` — развојни сервер покренут помоћу ``bentoml serve`` подразумевано не користи *TLS*. Позив путем алата ``curl``, за хипотетичку резервацију са дугим периодом најаве (*lead_time* = 301 дан) и без посебних захтева:

.. code-block:: console

   curl -X POST http://localhost:3000/predict \
     -H "Content-Type: application/json" \
     -d '{
       "request": {
         "no_of_adults": 2,
         "no_of_weekend_nights": "1",
         "no_of_week_nights": "1-2",
         "type_of_meal_plan": "Meal Plan 2",
         "room_type_reserved": "Room_Type 1",
         "lead_time": 301,
         "arrival_year": 2018,
         "arrival_month": 7,
         "arrival_date": 30,
         "market_segment_type": "Offline",
         "avg_price_per_room": 115.0,
         "with_children": 0,
         "has_special_requests": 1
       }
     }'

као резултат враћа *JSON* са предикцијом и вероватноћом отказивања:

.. code-block:: none

   {"booking_status":"Canceled", "cancellation_probability":1.0}

Сервис је предвидео отказивање са скоро потпуном сигурношћу. Добијени резултат је у складу са стварном вредношћу овог примера у тест скупу (резервација је заиста отказана), а висока вероватноћа одговара и профилу ризика описаном кроз цело поглавље :ref:`hotel_modeli` — дуг *lead_time* је доследно најснажнији предиктор отказивања.

.. admonition:: Шта овим поглављем није покривено
   :class: teorija

   Постављање сервиса на локалној машини представља само први, иако неопходан корак ка продукцији. Поглавље :ref:`project_lifecycle` већ наводи шта следи након овога: прављење *Docker* контејнера (*containerization*) и постављање на сервер или у облак (*BentoML* модел могуће је директно спаковати у *Docker* контејнер командом ``bentoml build``), мониторинг перформанси у реалном времену, детекцију деградације модела (*data drift*, *concept drift*) и стратегију периодичног поновног тренирања (*retraining*). Ове теме излазе из оквира овог уџбеника, али су директан наставак управо овде изграђеног сервиса.

.. admonition:: Задатак
   :class: zadatak

   Овај уџбеник приказује *BentoML* као један практичан алат за постављање модела у продукцију, али није једини систем те врсте. Заинтересованим читаоцима препоручујемо да, ради поређења, испробају и неки алтернативни систем — нпр. *MLflow* (посебно модул *MLflow Models* за припрему и коришћење модела, уз уграђено праћење експеримената кроз *MLflow Tracking*), *Seldon Core* или *TensorFlow Serving*. Вредно је размислити које предности и мане сваки од ових софтверских оквира (енг. *software frameworks*) доноси у односу на приступ коришћен овде.
