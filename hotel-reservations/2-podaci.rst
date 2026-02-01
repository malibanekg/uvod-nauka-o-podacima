.. _podaci:

Скуп података
================================

Анализа скупа података *Hotel Reservations* започета је кроз систематичан приказ структуре самог скупа, уз осврт на врсте података које садржи и њихову релевантност у контексту пословног проблема. Скуп обухвата више хиљада записа који рефлектују различите аспекте процеса резервације смештаја, попут дужине боравка, броја гостију, типа собе, датума резервације и других карактеристика од значаја за даљу анализу.

За реализацију анализе примењују се алати из екосистема програмског језика *Python*, који је постао стандард у области науке о подацима. Учитавање и основна манипулација подацима реализују се помоћу библиотеке pandas, док су за визуелизацију резултата и приказ образаца у подацима коришћене библиотеке *Matplotlib* и *Seaborn*. Припрема података за моделовање, трансформације, као и имплементација техника машинског учења, ослањају се на библиотеку *scikit-learn*, која нуди широк спектар алгоритама и алата за евалуацију.

Поред тога, укључене су и додатне библиотеке као што су *NumPy*, за ефикасну манипулацију нумеричким низовима, и *SciPy*, за примену статистичких тестова и анализа. У завршном делу, посебна пажња посвећена је употреби савремених алата за аутоматизовано машинско учење (*AutoML*), као и техникама за оптимизацију хиперпараметара, у циљу процене њиховог утицаја на перформансе модела и потенцијално побољшање тачности предикција.


Учитавање података
------------------------

Почињемо са анализом датог скупа података укључивањем потребних *Python* библиотека (у овом случају само библиотеке *Pandas*).
Након што смо успешно укључили потребну библиотеку за рад са подацима, учитавамо скуп података о хотелским резервацијама:

.. code-block:: python
   :linenos:

   # учитавање потребних библиотека
   import pandas as pd

   # учитавање података
   data = pd.read_csv(
    filepath_or_buffer="../data/raw/hotel_reservations.csv",
    sep=",",
    header=0
   )

Од параметара који се прослеђују функцији ``read_csv`` су путања до локалног фајла са сировим (необрађеним) подацима, сепаратор који се користи за одвајање варијабли, као и индекс реда који представља заглавље података са називима колона. У наредним поглављима овог рада биће прескочен део који се тиче учитавања података, осим у случају да је учитавање потребно одрадити на другачији начин од приказаног у коду изнад.

Основне информације о скупу података
------------------------

Након учитавања скупа података, како би се уверили да је учитавање добро прошло и видели приказ података који се у њему налазе, можемо искористити функцију оквира података - ``head``, чији је задатак да прикаже првих неколико редова нашег скупа података.

.. code-block:: python
   :linenos:

   data.head()

Резултат позива ове функције без задавања додатног параметра који означава колико редова желимо приказати резултује у приказу првих пет редова скупа података. Ову функцију је корисно извршити на почетку сваког рада се новим скупом података како би се стекао осећај о изгледу података. Алтернативни приступ био би преглед скупа података у неком од програма као што је *Microsoft Excel*, или другим сличним програмима који додатно нуде и могућност приказа одређених статистика о скупу података.

.. _my-figure:

.. figure:: images/hr_data.png
   :width: 100%

   Приказ дела података

Citiranje: See :numref:`my-figure`.

Следећа функција коју можемо искористити зарад детаљнијег увида у податке је ``info``, која је задужена за испис сажетог резимеа података.

.. code-block:: python
   :linenos:

   import sys

   data.info(
      verbose=True,
      buf=sys.stdout,
      memory_usage=True,
      show_counts=True
   )

Примећујемо да се и ова функција извршава над објектом оквира података са следећим излазом:

.. code-block:: none

   <class 'pandas.core.frame.DataFrame'>
   RangeIndex: 36275 entries, 0 to 36274
   Data columns (total 19 columns):
   #   Column                                Non-Null Count  Dtype 
   ---  ------                                --------------  -----  
   0   Booking_ID                            36275 non-null  object 
   1   no_of_adults                          36275 non-null  int64  
   2   no_of_children                        36275 non-null  int64  
   3   no_of_weekend_nights                  36275 non-null  int64  
   4   no_of_week_nights                     36275 non-null  int64  
   5   type_of_meal_plan                     36275 non-null  object 
   6   required_car_parking_space            36275 non-null  int64  
   7   room_type_reserved                    36275 non-null  object 
   8   lead_time                             36275 non-null  int64  
   9   arrival_year                          36275 non-null  int64  
   10  arrival_month                         36275 non-null  int64  
   11  arrival_date                          36275 non-null  int64  
   12  market_segment_type                   36275 non-null  object 
   13  repeated_guest                        36275 non-null  int64  
   14  no_of_previous_cancellations          36275 non-null  int64  
   15  no_of_previous_bookings_not_canceled  36275 non-null  int64  
   16  avg_price_per_room                    36275 non-null  float64
   17  no_of_special_requests                36275 non-null  int64  
   18  booking_status                        36275 non-null  object 
   dtypes: float64(1), int64(13), object(5)
   memory usage: 5.3+ MB

Извршавањем функције ``info`` у стању смо да видимо проширене информације о скупу података. Наиме, можемо видети да се ради о скупу података који садржи 36275 врста и 19 колона (што се такође може видети и коришћењем пропертија оквира података – ``shape``), као и број вредности различитих од *NA* (енг. *Not Available*) што нам већ у овом тренутку показује да овај скуп нема класичних недостајућих вредности. Додатно, постављањем параметра ``memory_usage`` на ``True``, можемо видети да овај скуп података у меморији заузима нешто преко 5.3 мегабајта. Такође, обзиром да тип података заузима веома важно место у анализи и раду са подацима, али и касније у овом раду, он је укључен у излаз ове функције. Можемо уочити да су елементи једне колоне реалног типа, да постоји 13 колона са целобројним вредностима, као и 5 колона које су типа ``object`` (овај тип података представља текст или мешавину нумеричких и не нумеричких вредности, и углавном је ова обележја потребно превести у категоријска ради брзине (обзиром да већина познатих библиотека има уграђене оптимизације за рад са категоријским променљивама) и ефикасности у даљем раду).

Оно што је за сваки скуп података веома важно је и број недостајућих вредности које се у њему појављују. Недостајуће вредности (енг. *Missing values*) се могу проверити на више начина коришћењем уграђених функција оквира података, уз њихово увезивање ради прегледнијих резултата.

.. code-block:: python
   :linenos:

   # Display the number of missing values in each column
   data.isnull().sum()

   # OR
   # Check if there are any missing values in the data
   data.isna().any()

.. code-block:: none
   
   # The difference between these two appraches is in the returned data type.
   Booking_ID                              0/False
   no_of_adults                            0/False
   no_of_children                          0/False
   no_of_weekend_nights                    0/False
   no_of_week_nights                       0/False
   type_of_meal_plan                       0/False
   required_car_parking_space              0/False
   room_type_reserved                      0/False
   lead_time                               0/False
   arrival_year                            0/False
   arrival_month                           0/False
   arrival_date                            0/False
   market_segment_type                     0/False
   repeated_guest                          0/False
   no_of_previous_cancellations            0/False
   no_of_previous_bookings_not_canceled    0/False
   avg_price_per_room                      0/False
   no_of_special_requests                  0/False
   booking_status                          0/False
   dtype: int64/bool

Резултат извршавања ове функције потврђује резултат функције ``info``, да нема недостајућих вредности. Још неке од комбинација функција којима се може одговорити на питање да ли у одређеној колони постоје недостајуће вредности или то није случај су:

Опис података, заједно са дескриптивним статистикама попут броја вредности, средње вредности, стандардне девијације, минимума, максимума и карактеристичних перцентила (квартили) може се генерисати помоћу функције ``describe``.

.. code-block:: python
   :linenos:

   # Summary statistics for the data
   data.describe(
      percentiles=[0.1, 0.25, 0.5, 0.75, 0.9],
      exclude=[object]
   )

.. _describe:

.. figure:: images/hr_describe.png
   :width: 100%

   Приказ дела података

Додатно, вредности за које ће се рачунати перцентили се могу задати посебно помоћу параметра percentiles, па је функцију ``describe`` могуће извршити на начин да је могуће израчунати и, рецимо, вредности 10% и 90% перцентила, поред стандардних 25%, 50% и 75%.

Познавајући резултат функције ``describe``, као и појма шта представљају квартили и перцентили, можемо исцртати и боксплот дијаграме за цео скуп података.

.. code-block:: python
   :linenos:

   # Plot the boxplot for the whole data
   plt.figure(figsize=(10, 5))
   sns.boxplot(data=data, orient='h')
   plt.xticks(rotation=90)
   plt.title("Boxplot diagrams for the whole data")
   plt.show()

.. figure:: images/hr_boxplot_all.png
    :width: 100%

    Боксплот дијаграми свих обележја скупа података

Са боксплот дијаграма иницијално можемо приметити да подаци нису скалирани, па уочавамо да вредности неких обележја имају знатно веће вредности од других.

Такође, оно што нас може интересовати на почетку рада са скупом података је да ли постоје, и уколико да колико тачно, поновљених записа, односно редова у скупу података. Обзиром да скуп података садржи велики број записа, неколико поновљених записа не би правило велики проблем. Међутим, уколико би постојао већи број поновљених записа проблеми би могли бити озбиљнији. У било ком од поменутих случајева ове записе би требало уклонити из скупа података обзиром да не доприносе даљем закључивању.

Број дупликата проверавамо функцијом ``duplicated`` која као резултат враћа низ, односно ``pandas.Series`` објекат логичких вредности које означавају да ли се ред понавља или не. Како би видели јединствени број дупликата, на резултат ове функције можемо применити функцију ``sum``.

Оно што је резултат ове функције нам говори да скуп података нема дуплиране записе. Наравно, поред броја дупликата врста, може нас занимати и колико јединствених вредности се налази у свакој колони. Ово је могуће одрадити користећи функцију ``nunique``, која је у стању да изброји колико има јединствених вредности у зависности од осе која се посматра (у нашем случају ово значи да ли желимо да избројимо јединствене вредности по врстама или колонама).

.. code-block:: python
   :linenos:

   # Number of duplicate rows in the data
   duplicated = data.duplicated().sum()
   print(f"Number of duplicate rows in the data: {duplicated}")

   # Number of unique values in each column
   unique_values = data.nunique(
      axis=0,
      dropna=False
   )
   print(f"Number of unique values in each column:\n{unique_values}")

.. code-block:: none

   OUTPUTS:
   
   Number of duplicate rows in the data: 0

   Number of unique values in each column:
   Booking_ID                              36275
   no_of_adults                                5
   no_of_children                              6
   no_of_weekend_nights                        8
   no_of_week_nights                          18
   type_of_meal_plan                           4
   required_car_parking_space                  2
   room_type_reserved                          7
   lead_time                                 352
   arrival_year                                2
   arrival_month                              12
   arrival_date                               31
   market_segment_type                         5
   repeated_guest                              2
   no_of_previous_cancellations                9
   no_of_previous_bookings_not_canceled       59
   avg_price_per_room                       3930
   no_of_special_requests                      6
   booking_status                              2
   dtype: int64

Из резултата ове функције примећујемо да променљива *Booking_ID* садржи изузетно велики број јединствених вредности (све вредности ове променљиве су јединствене што ће касније бити један од аргумената за разматрање да ли је ова променљива корисна за моделе машинског учења). Поред ове променљиве, променљива *avg_price_per_room* такође има већи број јединствених вредности али, узимајући у обзир да је ова променљива реалног типа ово на први поглед делује као сасвим нормално и очекивано понашање.

Додатно, приказаћемо и иницијалну повезаност, тј. корелацију између свих обележја коришћењем корелационе матрице генерисане следећим кодом:

.. code-block:: python
   :linenos:

   # Plot the one half of the correlation matrix as a heatmap
   plt.figure(figsize=(12, 8))
   mask = np.triu(np.ones_like(data.corr(numeric_only=True), dtype=bool))
   sns.heatmap(data.corr(numeric_only=True), annot=True, cmap='coolwarm', mask=mask)

   # add the main diagonal to the heatmap
   for i in range(len(data.corr(numeric_only=True))):
      plt.text(i + 0.5, i + 0.5, "1", ha="center", va="center", color="black")

   plt.title("Correlation Matrix")
   plt.show()

.. figure:: images/correlation_matrix.png
   :width: 100%

   Матрица корелисаности обележја
   