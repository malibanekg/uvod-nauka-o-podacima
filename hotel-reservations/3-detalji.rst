.. _detalji:

Опис обележја
================================

У овом поглављу бавићемо се детаљним описом обележја изабраног скупа података, што је кључни корак у разумевању њиховог утицаја на моделе машинског учења. Скуп података који анализирамо претежно садржи нумеричка обележја, која представљају количинске информације, и категоријска обележја, тј. обележја типа *object*, која представљају квалитативне информације. Ова обележја играју различите улоге у анализи података и моделовању, па је неопходно да их размотримо одвојено како бисмо на најбољи начин искористили њихове специфичности. Сходно томе, подела овог поглавља ће бити организована на основу типа података којем обележје припада, омогућавајући нам да дубље истражимо њихове карактеристике и значај у контексту наше анализе.

Нумеричка обележја
------------------------

Како бисмо издвојили сва нумеричка обележја из изабраног скупа података, можемо користити pandas библиотеку за анализу података и изабрати само она обележја чији је тип података нумерички, коришћењем функције ``select_dtypes``.

.. code-block:: python
  :linenos:

  # Select columns that have numerical data type
  data.select_dtypes(include=['number']).head()

.. figure:: images/hr_numeric_all.png
    :width: 100%

    Приказ свих нумеричких обележја у скупу података

Према излазу поменуте команде, уочавамо да одабрани скуп података садржи 14 обележја нумеричког типа *number*:

.. list-table:: Листа свих нумеричких обележја
  :widths: 25 25
  :header-rows: 1

  * - Назив колоне/обележја
    - Тип података
  * - no_of_adults
    - int64
  * - no_of_children
    - int64
  * - no_of_weekend_nights
    - int64
  * - no_of_week_nights
    - int64
  * - required_car_parking_space
    - int64
  * - lead_time
    - int64
  * - arrival_year
    - int64
  * - arrival_month
    - int64
  * - arrival_date
    - int64
  * - repeated_guest
    - int64
  * - no_of_previous_cancellations
    - int64
  * - no_of_previous_bookings_not_canceled
    - int64
  * - avg_price_per_room
    - int64
  * - no_of_special_requests
    - int64

**Нумеричко обележје no_of_adults**

Нумеричко обележје ``no_of_adults`` представља број одраслих особа једне хотелске резервације. Прво ћемо приказати основне дескриптивне статистике за дато обележје.

.. code-block:: python
   :linenos:
    
    data['no_of_adults'].describe()

.. code-block:: none

    # излаз
    count    36275.000000
    mean         1.844962
    std          0.518715
    min          0.000000
    25%          2.000000
    50%          2.000000
    75%          2.000000
    max          4.000000
    Name: no_of_adults, dtype: float64

Да бисмо боље разумели расподелу овог обележја, за почетак ћемо приказати обележје хистограм графиком, коришћењем *matplotlib* и *seaborn* библиотека.

.. code-block:: python
  :linenos:

  import matplotlib.pyplot as plt
  import seaborn as sns

  # Приказ хистограма
  plt.figure(figsize=(10, 5))
  sns.histplot(data['no_of_adults'], kde=True)
  plt.title('Distribution of number of adults')
  plt.xlabel('Number of adults')
  plt.ylabel('Frequency')
  plt.show()


.. _mine-figure:

.. figure:: images/dist_num_of_adults.png

  Хистограм променљиве *number_of_adults*

Citiranje: See :numref:`mine-figure`.

Хистограм или стубичасти дијаграм (енг. *bar charts*). Слика $$ са линијом процене густине кернела приказује да већина хотелских резервација укључује две одрасле особе, што је у складу са просечном вредношћу и квартилима које смо претходно израчунали.

Међутим, ово обележје, обзиром да представља број одраслих особа у резервацији значи да не би требало да садржи вредности које нису целобројне. Обзиром да је претходно генерисани хистограм дијаграм креиран са подразумеваном вредношћу параметра ``binwidth``, на основу знања да се ради о броју одраслих особа, можемо додатно специфицирати вредност за овај параметар на 1 и проширити код како би приказали додатне статистике на самом графику. Функција `plot_histogram` се може користити и за друге колоне, давањем имена колоне као аргумент функцији.

.. code-block:: python
  :linenos:

  import matplotlib.pyplot as plt
  import seaborn as sns

  def plot_histogram(data, column):
    """
    Plots a histogram for the specified column in the dataset.
    
    Parameters:
        data (DataFrame): The dataset containing the column.
        column (str): The name of the column to plot.
    """
    plt.figure(figsize=(10, 5))
    sns.histplot(data[column], kde=True, binwidth=1, 
                 binrange=(min(data[column]), max(data[column]) + 1), 
                 kde_kws={'bw_adjust': 8})
    plt.title(f'Distribution of {column}')
    plt.xlabel(column.replace('_', ' ').capitalize())
    plt.ylabel('Frequency')
    
    # Count the number of records in each bin
    value_counts = data[column].value_counts()
    total_records = len(data[column])
    
    # Display the count and percentage at the center of each bin
    for index, count in value_counts.items():
        percentage = (count / total_records) * 100
        bin_center = index + 0.5  # Calculate the center of the bin
        plt.text(bin_center, count, f"{count}", ha='center', va='bottom')
    
    # Set the x-ticks to be increased by 1
    plt.xticks(range(min(data[column]), max(data[column]) + 1))
    
    plt.show()

  # plot histogram for the column no_of_adults
  plot_histogram(data, "no_of_adults")

Параметар ``binwidth`` у функцији ``sns.histplot`` одређује ширину сваке „корпе“ (енг. *bin*) у хистограму. Хистограм приказује дистрибуцију података тако што групише вредности у одређене интервале, односно корпе, и приказује колико података припада сваком од интервала. Приликом коришћења параметра ``binwidth`` са вредношћу 1 хистограм ће генерисати корпе са опсезима као што су [0-1), [1-2), [2-3) итд. и избројати фреквенцију појављивања сваке од вредности из одређене корпе. Додатно, како би били сигурни да ће се наш хистограм генерисати на исправан начин за вредности којима располажемо, самостално можемо специфицирати и вредност параметра ``binrange`` који ће одређивати у ком опсегу је потребно генерисати корпе. У нашем случају овом параметру задајемо вредности у опсегу од минималне вредности обележја до максималне вредности обележја увећане за 1 (управо из поменутих разлога креирања отвореног или затвореног интервала са једне или друге стране при генерисању корпи).

Као резултат ове измене сада имамо нови хистограм са већим корпама које су сада спојене. Уколико посматрамо функцију густине кернела запажамо очекивано и пожељно понашање. На прелазима између корпи ова функција показује испупчења, док је унутар корпе једнака или тежи нули.

.. figure:: images/dist_num_of_adults_2.png

    Унапређени дијаграм типа хистограм који приказује расподелу обележја *no_of_adults*

Закључујемо да ова променљива има целобројне и јединствене вредности и, додатно, да их нема у великом броју. Опционо можемо проверити које вредности се појављују коришћењем функције ``unique``.

.. code-block:: python
  :linenos:

  # Check the unique values of the no_of_adults column
  data['no_of_adults'].unique()

.. code-block:: none
  
  array([2, 1, 3, 0, 4], dtype=int64)

У наставку ће параметар ``binwidth`` бити постављан на вредност 1 приликом исцртавања хистограм дијаграма уколико се ради о обележјима нумеричког типа која имају слична распон вредности као ово обележје. Такође, у наставку ће бити приказани хистограми налик најновије приказаном како би се приказале додатне статистике о подацима.

**Нумеричко обележје no_of_children**

Ово обележје представља број деце који су део хотелске резервације. Може да садржи вредности од нула па навише, у зависности од тога колико деце гост планира да поведе са собом. У нашем скупу података, те вредности максимално досежу број 10, а у просеку хотелске резервације не укључују децу, чиме закључујемо да су део резервације углавном одрасле особе. Резултат извршавања функције ``describe`` је следећи:

.. code-block:: none

  count    36275.000000
  mean         0.105279
  std          0.402648
  min          0.000000
  25%          0.000000
  50%          0.000000
  75%          0.000000
  max         10.000000
  Name: no_of_children, dtype: float64

На основу хистограма, видимо расподелу вредности обележја и уочавамо да је највише резервација без деце, што се поклапа са претходним запажањима, али уколико постоје деца то су углавном једно или два детета. Хистограм колоне је дат на слици $$.

.. figure:: images/dist_num_of_children.png

    Дијаграм типа хистограм који представља расподелу обележја *no_of_children*.

Такође примећујемо да постоји одређени број записа са изузетно великим бројем деце који ћемо касније проверити.

**Нумеричко обележје no_of_weekend_nights**

Ово обележје показује колико ноћења хотелске резервације укључује викенд, што може бити корисно за разумевање популарности викенд резервација и управљање капацитета хотелима током тих дана. Резултат извршавања функције describe је следећи:

.. code-block:: none

  count    36275.000000
  mean         0.810724
  std          0.870644
  min          0.000000
  25%          0.000000
  50%          1.000000
  75%          2.000000
  max          7.000000
  Name: no_of_weekend_nights, dtype: float64

Примећујемо да је најмања вредност која се појављује 0 ноћења преко викенда, док је највећа вредност чак 7 викенд ноћења. У наставку ћемо проверити како изгледају резервације са 7 викенд ноћења, колико их има и да ли оне заправо представљају регуларне податке или врсту аномалије. Такође, генеришемо хистограм зарад визуелног приказа расподеле вредности обележја (Слика $$).

.. figure:: images/dist_num_of_weekend_days.png

    Хистограм који представља расподелу обележја *no_of_weekend_nights*.

Посматрајући добијени график, долазимо до закључка да су најучесталије хотелске резервације оне које не укључују викенде, а након тога оне које укључују 1 или 2 дана. Хотелске резервације које укључују више од два дана викенда, подразумевају дуже одседање у хотелу и током радних дана.

ZADACI: $$

  no_of_weekend_nights
  required_car_parking_space --> Mora u kategorijske da ide!!! onda promena i books 2a i 2b!!!
  lead_time --> mora funkcija da se menja!!! Lose izgleda
  arrival_year
  arrival_month
  arrival_date
  repeated_guest --> Mora u kategorijske da ide!!! onda promena i books 2a i 2b!!!
  no_of_previous_cancellations
  no_of_previous_bookings_not_canceled --> mora funkcija da se menja!!! Lose izgleda
  avg_price_per_room --> mora funkcija da se menja!!! Lose izgleda
  no_of_special_requests --> Da li mora u kategorijske da ide!!! onda promena i books 2a i 2b!!!

STA JE BILO U SEKCIJI 4, iz negog razloga ovo iznad nisu kategorijske promenljive!!! $$

  type_of_meal_plan
  room_type_reserved
  market_segment_type
  booking_status

Описи категоријских обележја
------------------------

Како би проверили колико колона има тип података object можемо проверити на основу већ коришћене функције ``info``, али је могуће селектовати само оне колоне чији нам тип података одговара коришћењем функције ``select_dtypes`` уз задавање које типове података желимо укључити у нови скуп података на следећи начин:

.. code-block:: python
  :linenos:

  # Select columns that have object data type
  data.select_dtypes(include=['object']).head()

.. figure:: images/hr_categorical.png

Као што се може видети по колонама које су укључене у нови оквир података, закључујемо да овај скуп података има 5 обележја која су типа ``object``:

.. list-table:: Листа свих категоријских обележја
  :widths: 25 25
  :header-rows: 1

  * - Назив колоне/обележја
    - Тип података
  * - Booking_ID
    - object
  * - type_of_meal_plan
    - object
  * - room_type_reserved
    - object
  * - market_segment_type
    - object
  * - booking_status
    - object

У наредним секцијама биће детаљније речи о сваком од наведених категоријских обележја, као и о томе да ли се ради о номиналном или ординалном обележју где је основна разлика између ове две врсте категоријских променљивих то да ли вредности садрже одређени вид редоследа који је битно задржати или не.

**Категоријско обележје Booking_ID**

Ово категоријско обележје представља јединствени идентификатор хотелске резервације. Сходно томе, као што је уочено у претходно описаној анализи, сваки запис у скупу података има различиту (јединствену) вредност овог обележја. На основу тога, приликом припреме података за креирање модела машинског учења оваква обележја нам нису од користи обзиром да није могуће искористити их за потребе учења модела и предикције, па се у пракси одбацују.

**Категоријско обележје type_of_meal_plan**

Категоријско обележје *type_of_meal_plan* представља тип оброка који је клијент одабрао уз своју резервацију. Прво шта ћемо одрадити са овим обележјем је видети колико има јединствених вредности, као и које су то вредности. За ове потребе искористићемо функцију ``value_counts`` на следећи начин:

.. code-block:: python
  :linenos:

  # Display the frequency of each unique value in the column type_of_meal_plan and its percentage
  data['type_of_meal_plan'].value_counts().to_frame().join(
      other=data['type_of_meal_plan'].value_counts(normalize=True).to_frame(),
      lsuffix='_count',
      rsuffix='_percentage'
  )

Наведени код се састоји из више корака како би резултат био више дескриптиван. Наиме, из скупа података се селектује обележје *type_of_meal_plan* и извршава функција ``value_counts`` чији је резултат број појављивања сваке од категорија у скупу података. Затим, како би приказали и проценат, тј. удео сваке од категорија у скупу података, наш излаз претварамо у оквир података и спајамо са излазом ове функције којој је задат параметар ``normalize=True``.

.. list-table:: Листа свих категоријских обележја
  :widths: 25 25 25
  :header-rows: 1
  :stub-columns: 1

  * - Тип оброка
    - count
    - proportion
  * - Meal Plan 1
    - 27835
    - 0.767333
  * - Not Selected
    - 5130
    - 0.141420
  * - Meal Plan 2
    - 3305
    - 0.091110
  * - Meal Plan 3
    - 5
    - 0.000138

Може се уочити да је најзаступљенији тип оброка *Meal Plan 1*, са чак приближно 77% појављивања, док се тип оброка *Meal Plan 3*, појављује само 5 пута у целом скупу података. Ове податке можемо и приказати графички коришћењем стубичастог дијаграма (*bar chart*), али је пре тога потребно укључити две познате библиотеке *Python* програмског језика: *matplotlib* и *seaborn*, на следећи начин.

.. code-block:: python
  :linenos:

  # Import the matplotlib and seaborn libraries
  import seaborn as sns
  import matplotlib.pyplot as plt

  # Plot the frequency of each unique value in the column type_of_meal_plan
  plt.figure(figsize=(10, 6))
  ax = sns.countplot(
      x='type_of_meal_plan',
      data=data,
      palette='Set1',
      hue='type_of_meal_plan'
  )

  # Add count and percentage labels to the top of each bar
  total = len(data['type_of_meal_plan'])
  for p in ax.patches:
      count = p.get_height()
      percentage = '{:.2f}%'.format(100 * count / total)
      x = p.get_x() + p.get_width() / 2
      y = p.get_height()
      ax.annotate(f'{int(count)} ({percentage})', (x, y), ha='center', va='bottom')

  # Add title to the plot
  ax.set_title('Frequency of Each Meal Plan Type')

  # Add grid at the back of the plot
  ax.yaxis.grid(True, linestyle='--', alpha=0.5)

  # Save the plot as a PNG file
  plt.savefig('../reports/images/meal_plan_type_frequency.png')

  # Display the plot
  plt.show()

.. figure:: images/meal_plan_type_frequency.png
  :width: 100%

  Стубичасти дијаграм удела сваке од категорија обележја *type_of_meal_plan*.

На основу прегледа јединствених вредности које се појављују, као и графика који је нацртан закључујемо да се ради о номиналном категоријском обележју. Сада ћемо одредити какав је распоред категорија обележја *type_of_meal_plan* у односу на циљну променљиву *booking_status*. За потребе ове анализе користимо функцију ``crosstab`` из *Pandas* библиотеке на следећи начин:

.. code-block:: python
  :linenos:

  # Cross-tabulation of the column type_of_meal_plan and the column booking_status
  pd.crosstab(
      index=data['type_of_meal_plan'],
      columns=data['booking_status'],
      margins=True,
      margins_name='Total'
  )

.. list-table:: Листа свих категоријских обележја
  :widths: 25 25 25 25
  :header-rows: 1
  :stub-columns: 1

  * - Booking status
    - Canceled
    - Not_Canceled
    - Total
  * - Type of meal plan
    - 
    - 
    - 
  * - Meal Plan 1
    - 8679
    - 19156
    - 27835
  * - Meal Plan 2
    - 1506
    - 1799
    - 3305
  * - Meal Plan 3
    - 1
    - 4
    - 5
  * - Not Selected
    - 1699
    - 3431
    - 5130
  * - Total
    - 11885
    - 24390
    - 36275

Ово поређење такође можемо приказати графички на следећи начин:

.. code-block:: python
  :linenos:

  # Plot the cross-tabulation of the column type_of_meal_plan and the column booking_status
  plt.figure(figsize=(10, 6))
  ax = pd.crosstab(
      index=data['type_of_meal_plan'],
      columns=data['booking_status']
  ).plot(
      kind='bar',
      stacked=False,  # Set stacked to False
      figsize=(10, 6),
      colormap='Set1'  # Use a color scheme instead of specifying colors
  )

  # Rotate the x-axis labels
  ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

  # Set the y-label name to "count"
  ax.set_ylabel('count')

  # Add count labels to the top of each bar
  for p in ax.patches:
      count = p.get_height()
      x = p.get_x() + p.get_width() / 2
      y = p.get_height()
      ax.annotate(f'{int(count)}', (x, y), ha='center', va='bottom')

  # Add title to the plot
  ax.set_title('Meal Plan Type vs. Booking Status')

  # Add grid at the back of the plot
  ax.yaxis.grid(True, linestyle='--', alpha=0.5)

  # Save the plot as a PNG file
  plt.savefig('../reports/images/meal_plan_type_vs_booking_status.png')

  # Display the plot
  plt.show()

.. figure:: images/meal_plan_type_vs_booking_status.png
  :width: 100%

  Однос категорија обележја *type_of_meal_plan* на основу обележја *booking_status*.


Са Сликe $$ можемо закључити да клијенти који су одабрали опцију *Meal Plan 1* у доста већем броју случајева нису отказали своју резервацију што ће нам потенцијално бити од користи у каснијој анализи.

**Категоријско обележје room_type_reserved**

Обележје *room_type_reserved* представља податке о врсти собе коју је купац резервисао у својој резервацији. Ове вредности су кодиране од стране INN хотела. Слично као што је случај са описом обележја изнад, крећемо од прегледа јединствених вредности које се појављују у овом обележју, као и бројности и процентуалног удела:

.. code-block:: python
  :linenos:

  # Display the frequency of each unique value in the column room_type_reserved and its percentage
  data['room_type_reserved'].value_counts().to_frame().join(
      other=data['room_type_reserved'].value_counts(normalize=True).to_frame(),
      lsuffix='_count',
      rsuffix='_percentage'
  )

.. list-table:: Листа свих категоријских обележја
  :widths: 25 25 25
  :header-rows: 1
  :stub-columns: 1

  * - Room type reserved
    - count
    - proportion
  * - Room_Type 1
    - 28130
    - 0.775465
  * - Room_Type 2
    - 692
    - 0.019076
  * - Room_Type 3
    - 7
    - 0.000193
  * - Room_Type 4
    - 6057
    - 0.166975
  * - Room_Type 5
    - 265
    - 0.007305
  * - Room_Type 6
    - 966
    - 0.026630
  * - Room_Type 7
    - 158
    - 0.004356

Слично као и обележје *type_of_meal_plan*, једна категорија јасно доминира овим обележјем такође – *Room_Type 1* са приближно 78% удела одакле закључујемо да је најчешћи избор гостију управо опција *Room_Type 1*. Ове податке графички можемо приказати следећим дијаграмом:

.. figure:: images/room_type_reserved_frequency.png
  :width: 100%

  Стубичасти дијаграм удела сваке од категорија обележја *room_type_reserved*.

На основу прегледа јединствених вредности које се појављују, као и графика који је нацртан закључујемо да се ради о номиналном категоријском обележју. Однос овог и обележја *booking_status* приказан је следећим табеларним приказом и графиком:


.. list-table:: Листа свих категоријских обележја
  :header-rows: 1
  :stub-columns: 1

  * - Booking status
    - Canceled
    - Not_Canceled
    - Total
  * - Room type reserved
    - 
    - 
    - 
  * - Room_Type 1
    - 9072
    - 19058
    - 28130
  * - Room_Type 2
    - 228
    - 464
    - 692
  * - Room_Type 3
    - 2
    - 5
    - 7
  * - Room_Type 4
    - 2069
    - 3988
    - 6057
  * - Room_Type 5
    - 72
    - 193
    - 265
  * - Room_Type 6
    - 406
    - 560
    - 966
  * - Room_Type 7
    - 36
    - 122
    - 158
  * - Total
    - 11885
    - 24390
    - 36275

.. figure:: images/room_type_reserved_vs_booking_status.png
  :width: 100%

  Однос категорија обележја *room_type_reserved* на основу обележја *booking_status*.

**Категоријско обележје market_segment_type**

Обележје *market_segment_type* бележи на који начин је резервација креирана, тј. одакле долази. Извршавањем команде *value_counts*, запажамо пет јединствених вредности: *online*, *offline*, *corporate*, *complementary* и *aviation*, са следећим објашњењима:

.. list-table:: Начин на који је резервација креирана
  :widths: 25 25
  :header-rows: 1
  :stub-columns: 1

  * - Market segment type
    - Опис
  * - online
    - Резервација креирана online
  * - offline
    - Резервација креирана уживо
  * - corporate
    - Резервација креирана преко агенције
  * - complementary
    - Ради се о резервацији коју гост не плаћа већ је она плаћена. Обично у случају отказа летова, одлагања и сл.
  * - aviation
    - Гост ради у индустрији авијације и посећује хотел за време паузе између летова.

На основу прегледа јединствених вредности које се појављују, као и графика који је нацртан $$ закључујемо да се ради о номиналном категоријском обележју. Такође, можемо видети да је најчешћи облик заказивања путем интернета и уживо, док је у знатно мањем броју случајева ради о комплементарном смештају или авијацији. Обзиром на поменуто, занимљиво је видети однос са коначним статусом резервације, тј. да ли је она отказана или не. Претпоставка је да је у случају комплементарног смештаја, као и смештаја из сегмента авијације доста мањи број отказаних резервација $$.

.. figure:: images/market_segment_type_frequency.png
  :width: 100%

  Стубичасти дијаграм удела сваке од категорија обележја *market_segment_type*.

.. figure:: images/market_segment_type_vs_booking_status.png
  :width: 100%

  Однос категорија обележја *market_segment_type* на основу обележја *booking_status*.

Као што је и претпостављено, у случају плаћеног смештаја ниједна резервација није отказана, док је знатно мали број резервација отказан у случају смештаја из сегмента авијације. Занимљиво је приметити да је убедљиво највећи број резервација које су отказане из категорије резервација које су креиране путем интернета, што заправо и представља мотивацију овог истраживања и један од већих проблема са којима се хотели свакодневно срећу.

**Категоријско обележје booking_status**

Обележје *booking_status*, као што му и назив говори, представља коначни исход резервације, тј. да ли је резервација отказана или није. Као што се може и претпоставити, ово обележје има укупно две јединствене вредности: *Not_Canceled* и *Canceled* у следећим односима:

.. figure:: images/booking_status_frequency.png
  :width: 100%

  Стубичасти дијаграм удела сваке од категорија обележја *booking_status*.

Оно што се може закључити са стубичастог дијаграма изнад јесте да је преко 2/3 података категорије *Not_Canceled*. Ово на први поглед може деловати безазлено али се запажа да ове две класе нису балансиране и да ће потенцијално бити потребно користити технике којима би се овај однос довео на приближно једнак.

Обележје *booking_status* представља обележје које се може предвиђати у овом скупу података за потребе креирања модела који предвиђа да ли ће гост отказати своју резервацију или не. Ово обележје представља бинарну номиналну категоријску променљиву обзиром да садржи две вредности које представљају да ли је гост отказао резервацију или не.
