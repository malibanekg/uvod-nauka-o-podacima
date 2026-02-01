.. _anlomaly:

Припрема података кроз анализу нетипичних вредности
================================

Нетипичне вредности (*outliers*) су подаци који значајно одступају од остатка података у скупу. Оне могу бити знатно веће или мање од типичних вредности, и често указују на специфичне или ретке догађаје и грешке приликом уноса података. Њихово препознавање и анализа су важни кораци у анализи података јер могу да утичу на статистичке резултате и моделе машинског учења.

Због свог потенцијалног утицаја на тачност и стабилност модела, неопходно је посветити посебну пажњу идентификацији и третману аномалија. У овом поглављу бавићемо се анализом аномалија за свако од обележја у нашем скупу података, како бисмо идентификовали те вредности и разумели њихову природу и порекло. Ово ће нам омогућити да одлучимо о најбољем начину њиховог третирања, било да се ради о уклањању, корекцији или остављању тих вредности у анализи уколико су оправдане.

Пре него одлучимо да применимо неке од напреднијих техника детекције аномалија, попут *Isolation Forests*, *One-Class SVM* итд., потрудићемо се да на што бољи начин анализирамо графике расподела података одређеног обележја и на тај начин покушамо уочити и уклонити одређени број нетипичних вредности.

Обележје *no_of_children*
------------------------

У нашем скупу података, идентификовани су записи који садрже информације о резервацијама са више од троје деце, конкретно два записа са деветоро деце и један запис са десеторо деце. Иако је могуће да ови записи представљају школске екскурзије или неке друге групне резервације, они значајно одступају од осталих података. Да бисмо осигурали конзистентност и релевантност анализе, ови записи ће бити уклоњени. Избацивањем ових екстремних случајева, смањујемо ризик да ови подаци непотребно утичу на модел машинског учења, резултате и закључке.

Због лакшег разумевања поновићемо још једном хистограм приказан у Секцији $$, на слици $$.

.. figure:: images/histogram_no_of_children.png

    Дијаграм типа хистограм који представља расподелу обележја *no_of_children*.

Са графика изнад примећује се да веома мали број гостију у своју резервацију укључује децу. Ово се може проверити и функцијом ``value_counts``, чији је излаз следећи:

.. code-block:: python
    :linenos:

    # Print the count of occurance of each value in the 'no_of_children' column
    print(data['no_of_children'].value_counts())

.. code-block:: none

    Outputs:

    no_of_children
    0     33565
    1      1618
    2      1058
    3        19
    9         2
    10        1
    Name: count, dtype: int64

Следећи корак који предузимамо је избацивање горе поменутих вредности, конкретно оних записа који садрже број деце једнак девет или десет, зато што оне представљају нетипичне вредности. Најпре селектујемо узорке скупа података са овим вредностима, а онда их бришемо:

.. code-block:: python
    :linenos:

    # Select records from the data where the 'no_of_children' column has values 9 or 10 and get their index
    index_no_children = data[(data['no_of_children'] == 9) | (data['no_of_children'] == 10)].index

    # Show the records with the index
    data.loc[index_no_children]

    # Drop the records with the index
    data.drop(index_no_children, inplace=True)

Zadatak $$ Нацртати сада хистограм да би се проверило да ли су ови редови обрисани.

Сада, проверићемо и да ли постоје записи код којих су и број одраслих и број деце у резервацији једнаки 0 обзиром да би ово значило да је резервација креирана за 0 особа.Такође ћемо да проверимо да ли постоје записи код којих је број одраслих у резервацији једнак нули, а број деце различит од нуле. За ове записе сматрамо да су настали грешком и да су вредности ова два поља погрешно унета, односно замењена.

.. code-block:: python
    :linenos:

    # Check if there are any reservations where number of adults is 0 and number of children is also 0
    data[(data['no_of_adults'] == 0) & (data['no_of_children'] == 0)].shape

    # Check if there are any reservations where number of adults is 0 and number of children is not 0
    data[(data['no_of_adults'] == 0) & (data['no_of_children'] != 0)].shape

.. code-block:: none

    Output:

    (0, 25)
    (139, 25)

Закључујемо да оваквих записа има и одлучујемо да вредности обележја *no_of_adults* и *no_of_children* заменимо у овим случајевима.

.. code-block:: python
    :linenos:

    indices_values_swapped = data[(data['no_of_adults'] == 0) & (data['no_of_children'] != 0)].index

    # Swap the values of 'no_of_adults' and 'no_of_children' columns
    data.loc[indices_values_swapped, ['no_of_adults', 'no_of_children']] = data.loc[indices_values_swapped, ['no_of_children', 'no_of_adults']].values

    # Check if there are any reservations where number of adults is 0 and number of children is not 0
    data[(data['no_of_adults'] == 0) & (data['no_of_children'] != 0)].shape

Међутим, и даље је јасно да записи код којих је број деце једнак један доминирају скупом података у поређењу са свим осталим записима којих укупно има тек преко 2500. Сходно томе, одлучујемо се да обележје *no_of_children* избацимо из нашег скупа података и на његово место креирамо ново, бинарно обележје, *with_children* са вредношћу 0 уколико резервација не укључује децу и 1, у супротном.

У следећем коду креирамо ново обележје под називом *with_children* које узима вредности враћене функцијом ``np.where`` по услову да је број деце већи од нула и одбацујемо колону *no_of_children*.

.. code-block:: python
    :linenos:

    # Convert the 'no_of_children' column to a binary column 'with_children' where 0 means no children and 1 means at least 1 child
    data['with_children'] = np.where(data['no_of_children'] > 0, 1, 0)

    # Drop the 'no_of_children' column
    data.drop(columns=['no_of_children'], inplace=True, axis=1)


.. figure:: images/has_children_distribution.png

    Стубичасти дијаграм обележја *with_children*.


Обележје *no_of_weekend_nights*
------------------------

Даље, посматрамо обележје *no_of_weekend_nights*, које представља број ноћења у хотелској соби током викенда. Графички приказ расподеле за ово обележје на Слика $$ указује да највећи број резервација укључује нула, једно или два ноћења током викенда. Вредности изнад два ноћења преко викенда се знатно ређе јављају, што може указивати на присуство нетипичних вредности.

Као део анализе, истражићемо да ли ове вредности упућују на дуже одседање у хотелу или представљају грешке приликом уноса података у скуп. Како бисмо то проверили, издвојићемо оне узорке чији је број одседања три и четири, и груписати их, као и узорке чији је број одседања током викенда пет и шест, и оне чији  је број одседања седам. Након тога, за те узорке проверићемо број одседања током радних дана.

Коришћењем функције ``apply`` и нешто комплекснијег услова који додељује одређену лабелу у зависности од вредности броја ноћења викендом, креирамо нову променљиву под називом ``grouped_data``.

.. code-block:: python
    :linenos:

    # Get the count of each value in the 'no_of_weekend_nights' column
    data['no_of_weekend_nights'].value_counts()

    # Group the values in the 'no_of_weekend_nights' column into following bins
    # 0: 0 nights
    # 1: 1 night
    # 2: 2 nights
    # 3: 3 and 4 nights
    # 4: 5 and 6 nights
    # 5: 7 or more nights
    grouped_data = data['no_of_weekend_nights'].apply(lambda x: '0' if x == 0 else '1' if x == 1 else '2' if x == 2 else '3-4' if x in [3, 4] else '5-6' if x in [5, 6] else '7')

    grouped_data.value_counts()

.. code-block:: none

    OUTPUT

    no_of_weekend_nights
    0      16864
    1       9990
    2       9069
    3-4      282
    5-6       54
    7          1
    Name: count, dtype: int64

Помоћу ове варијабле сада смо у стању да исцртамо стубичасти дијаграм са груписаним вредностима.

.. code-block:: python
    :linenos:

    # Plot the bar chart for the grouped_data
    plt.figure(figsize=(10, 5))
    sns.barplot(x=grouped_data.value_counts().index, y=grouped_data.value_counts().values, palette='viridis', hue=['0 nights', '1 night', '2 nights', '3-4 nights', '5-6 nights', '7 or more nights'])
    plt.title('Distribution of weekend nights')
    plt.xlabel('Number of weekend nights')
    plt.ylabel('Frequency')
        
    plt.savefig('../reports/images/no_of_weekend_nights_distribution_1.png')
    plt.show()

.. figure:: images/no_of_weekend_nights_distribution_1.png

    Стубичасти дијаграм обележја *no_of_weekend_nights* након груписања.

Питање које се следеће појављује је утврдити да ли су вредности броја ноћења викендом које су веће од два потенцијално лоше унете или не. Како би то проверили, одредићемо јединствене вредности броја ноћења у току радних дана на основу броја ноћења викендом. Следећи код ће приказати описано:

.. code-block:: python
    :linenos:

    weekend_nights = data['no_of_weekend_nights'].value_counts()

    for index, count in weekend_nights.items():
        index_index = data[(data['no_of_weekend_nights'] == index)].index
        value_counts = data.loc[index_index]['no_of_week_nights'].value_counts()

        print(f"Number of weekend nights: {index}")
        print(value_counts)

Приказ комплетног излаза претходних линија кода ћемо овог пута прескочити, због величине исписа, а излаз се свакако може проверити директно извршавањем кода у свесци $$.

Док смо истраживали број одседања током радних дана, за сваки број ноћења током викенда, уочили смо да постоје узорци где је број ноћења и током радних дана и током викенда једнак нули. Укупно постоји 78 узорака са овим понашањем, тако да одлучујемо да их избацимо из скупа података.

.. code-block:: python
    :linenos:

    # Check if there are any records where the 'no_of_weekend_nights' is 0 and the 'no_of_week_nights' is also 0
    data[(data['no_of_weekend_nights'] == 0) & (data['no_of_week_nights'] == 0)]

    # Drop the records where the 'no_of_weekend_nights' is 0 and the 'no_of_week_nights' is also 0
    index = data[(data['no_of_weekend_nights'] == 0) & (data['no_of_week_nights'] == 0)].index
    data.drop(index, inplace=True)

    # Check
    index.shape

Провером вредности за сваки од број ноћења, закључујемо да се нигде није јавила грешка приликом уноса, већ веће вредности броја ноћења током викенда стварно указују на генерално дужи боравак у хотелу. На пример, уколико је број ноћења преко викенда једнак 4 то онда условно одређује да је најмањи број ноћења у току радних дана једнак 5 (викенд, 5 радних дана, викенд), а највећи 15 (5 радних дана, викенд, 5 радних дана, викенд, 5 радних дана).

Обзиром на изглед графика на Слика 28 $$ изнад одлучујемо се да записе код којих је број ноћења једнак 3 или је већи од 3 групишемо у једну групу означену 3+, а касније енкодирати ово обележје.

.. code-block:: python
    :linenos:

    # Create categories for the 'no_of_weekend_nights' column as follows
    # 0: 0 nights
    # 1: 1 night
    # 2: 2 nights
    # 3+: 3 or more nights
    data['no_of_weekend_nights'] = data['no_of_weekend_nights'].apply(lambda x: '0' if x == 0 else '1' if x == 1 else '2' if x == 2 else '3+')

    data['no_of_weekend_nights'].value_counts()

.. code-block:: none

    Output:

    no_of_weekend_nights
    0     16786
    1      9990
    2      9069
    3+      337
    Name: count, dtype: int64

Такође, нацртаћемо стубичасти дијаграм ради боље прегледности добијених категорија.

.. figure:: images/no_of_weekend_nights_distribution_2.png

    Стубичасти дијаграм обележја *no_of_weekend_nights* након креирања нове категорије.

Сада смо записе који су имали вредности броја ноћења викендом веће од 3 груписали у једну категорију која је и даље доста ретка али се може користити у даљем току. Обзиром да смо креирали категоријску променљиву, енкодираћемо је користећи OH технику енкодирања са избацивањем једне колоне. На овај начин креирамо следеће нове колоне које спајамо са скупом података уз избацивање колоне *no_of_weekend_nights*.

Domaci zadatak!!! $$

Обележје *no_of_week_nights*
------------------------

Да бисмо додатно истражили структуру резервација, одлучили смо да анализирамо случајеве када гости нису резервисали ноћења током радних дана, тј. када је вредност обележја *no_of_week_nights* једнака нули. С обзиром на природу хотелског пословања, очекује се да број ноћења током викенда *no_of_weekend_nights* не буде превисок у овим случајевима, конкретно не више од 2 ноћења, јер би дужи боравци обично укључивали и неке радне дане.

Први корак у анализи био је филтрирање података како бисмо издвојили све резервације за које је број ноћења током радних дана једнака нули. Затим, применили смо функцију ``value_counts`` на колону *no_of_weekend_nights*, како бисмо добили број резервација за сваку вредност овог обележја.

.. code-block:: python
    :linenos:

    # Filter the dataset where no_of_week_nights is equal to zero
    week_nights_zero = data[data['no_of_week_nights'] == 0]

    # Count the occurrences of each value in no_of_weekend_nights when no_of_week_nights is 0
    weekend_nights_count = week_nights_zero['no_of_weekend_nights'].value_counts()

    print(weekend_nights_count)

.. code-block:: none

    OUTPUT:

    no_of_weekend_nights
    1    1522
    2     787
    Name: count, dtype: int64

Резултати које смо добили показали су да су вредности овог обележја ограничене на један или два ноћења током викенда, када је број ноћења током радих дана једнак нули. Ово се поклапа са нашим очекивањима, јер би резервације само за викенд у правилу и требале укључивати један или два ноћења.

На основу тога, можемо закључити да у овом делу података нема нетипичних вредности које би указивале на евентуалне грешке у уносу података или неуобичајена понашања гостију.

Домаћи: $$ Нацртати график који је приказан на слици испод.

.. figure:: images/no_of_week_nights_distribution.png

    Стубичасти дијаграм обележја *no_of_week_nights* након креирања јединствене категорије за 6 и више ноћења.

График изнад приказује да је већина вредности сконцентрисана у опсегу од нула до пет ноћења, док се значајно мањи број резервација односи на шест или више ноћења током радних дана. Запажено је да су вредности веће од пет ноћења ретке, што указује на њихову нетипичност и могуће смањење квалитета модела ако би се посматрале као засебне категорије.

На основу ових увида, одлучили смо да све вредности од шест и више ноћења, спојимо у једну категорију означену као 6+. Након ове трансформације, обележје *no_of_week_nights* представља категоријску променљиву, па даље морамо да урадимо енкодирање. Такође, одлучујемо се за OH методу са правилом избацивања једне колоне обзиром да у категоријама овог обележја не уочавамо било какве зависности или рангирање.

Након извршеног енкодирања креирано је додатних 6 колона у скуп података.

.. code-block:: none

    <class 'pandas.core.frame.DataFrame'>
    Index: 36182 entries, 0 to 36262
    Data columns (total 30 columns):
    #   Column                                Non-Null Count  Dtype  
    ---  ------                                --------------  -----  
    0   no_of_adults                          36182 non-null  int64  
    1   no_of_weekend_nights                  36182 non-null  object 
    2   required_car_parking_space            36182 non-null  int64  
    3   lead_time                             36182 non-null  int64  
    ...
    20  market_segment_type_Corporate         36182 non-null  int64  
    21  market_segment_type_Offline           36182 non-null  int64  
    22  market_segment_type_Online            36182 non-null  int64  
    23  with_children                         36182 non-null  int64  
    24  no_of_week_nights_1                   36182 non-null  int64  
    25  no_of_week_nights_2                   36182 non-null  int64  
    26  no_of_week_nights_3                   36182 non-null  int64  
    27  no_of_week_nights_4                   36182 non-null  int64  
    28  no_of_week_nights_5                   36182 non-null  int64  
    29  no_of_week_nights_6+                  36182 non-null  int64  
    dtypes: float64(1), int64(28), object(1)
    memory usage: 8.6+ MB       


Обележје *required_car_parking_space*
------------------------

Обележје *required_car_parking_space* представља небалансирано обележје. Са графика испод се може закључити да скоро 97% записа скупа података има вредност 0, односно да паркинг место није потребно. Са друге стране, само 3% записа садржи другу класу. Оваква расподела обележја нема велики утицај на наше моделе машинског учења, па ћемо ово обележје одбацити.
 
.. code-block:: python
    :linenos:

    # Drop the 'required_car_parking_space' column
    data.drop(columns=['required_car_parking_space'], inplace=True, axis=1)
    data.head()

Задатак, нарцтати график и проверити ово тврђење. $$


Обележје *repeated_guest*
------------------------

Обележје *repeated_guest* служи за идентификацију гостију који су већ боравили у хотелу. На основу анализе расподеле овог обележја, примећујемо да је велика већина гостију (97%) означена вредношћу нула, која иницира је гост нови, док само мали преостали део представља поновљене посетиоце.

Ова неравнотежа у расподели указује на то да ово обележје не пружа значајне информације за даљу анализу, јер мала заступљеност поновљених гостију може отежати доношење релевантних закључака. Поред тога, небалансирана расподела овог обележја, може да негативно утиче на перформансе модела машинског учења, те ћемо ово обележје исто као и претходно, одбацити.

Domaci$$: Проверити тврђење и нацртати график. Избацити ову колону из скупа података. $$

Обележје *no_of_previous_cancellations*
------------------------

Исто као и претходно обележје, и у овом можемо приметити велики дисбаланс у расподели вредности. Већином доминира вредност нула, што значи да је најучесталији случај када је број претходних отказивања хотелских резервација једнак нули. Сходно томе, и ово обележје ћемо као и претходне одбацити.


Обележје *avg_price_per_room*
------------------------

Обзиром да је обележје *avg_price_per_room* реалног типа података, један од најлакших начина на који се могу детектовати нетипичне вредности је приказ боксплот дијаграма.

.. code-block:: python
    :linenos:

    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 6))
    plt.boxplot(data['avg_price_per_room'], vert=False)
    plt.title('Boxplot of avg_price_per_room')
    plt.xlabel('avg_price_per_room')
    plt.ylabel('Price')
    plt.savefig('../reports/images/boxplot_avg_price_per_room.png')
    plt.show()

.. figure:: images/boxplot_avg_price_per_room.png

    Боксплот дијаграм обележја *avg_price_per_room*.

Један од првих уочених проблема јесте присуство вредности нула за просечну цену собе. Ове вредности су неочекиване и могу указивати на грешке у уносу података, промотивне понуде, или посебне случајеве када гост није плаћао собу. Ове нулте вредности се даље морају истражити како би се утврдило да ли су резултат грешке или валидан податак.

Како бисмо истражили претходно запажање, прво ћемо издвојити оне узорке где је просечна цена собе једнака нули. На основу резултата, видимо да таквих узорака има 461.

.. code-block:: python
    :linenos:

    # Filter the data to select rows where the average price per room is zero
    zero_avg_price_per_room = data[data['avg_price_per_room'] == 0]

    # Get the shape of the filtered data
    zero_avg_price_per_room.shape[0]

Даљи корак је да проверимо број узорака где је просечна цена собе једнака нули и где је начин креирања резервације комплементаран (проверавамо са овом категоријом обзиром да овај вид резервације подразумева да је смештај плаћен од стране другог лица тако да гост хотела заправо није платио своју резервацију). Таквих узорака има 335, што значи да постоји 126 узорака где је цена собе нула, а начин плаћања резервације није плаћен од стране другог лица. Ти подаци представљају грешке у уносу података, те ћемо такве узорке избацити.

.. code-block:: python
    :linenos:

    data.shape

    index = zero_avg_price_per_room[~(zero_avg_price_per_room['market_segment_type_Online'] == 0) & (zero_avg_price_per_room['market_segment_type_Offline'] == 0) & (zero_avg_price_per_room['market_segment_type_Corporate'] == 0)].index
    print(index)
    print("Number of records to be deleted:", len(index))

    data = data.drop(index)

    data.shape

.. code-block:: none

    (36182, 28)
    
    Index([ 1046,  1176,  1401,  2748,  2779,  3022,  3103,  3569,  4608,  5343,
            ...
           34526, 34557, 34614, 34659, 34994, 35335, 35949, 36102, 36205, 36238],
           dtype='int64', length=126)
    
    Number of records to be deleted: 126

    (36056, 28)

Такође, на боксплот приказу, јасно се уочава једна екстремна вредност просечне цене собе која прелази вредност 500. Ова вредност се значајно разликује од осталих и сматра се нетипичном. Да би се очувала конзистентност анализе и смањио утицај екстремних вредности на статистичке закључке, одлучили смо да уклонимо ову вредност из даљих анализа.

.. code-block:: python
    :linenos:

    # Find records with avg price over 500
    high_price_records = data[data['avg_price_per_room'] > 500]

    # Drop records with avg price over 500
    data = data[data['avg_price_per_room'] <= 500]

.. code-block:: python
    :linenos:

    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 6))
    plt.boxplot(data['avg_price_per_room'], vert=False)
    plt.title('Boxplot of avg_price_per_room')
    plt.xlabel('avg_price_per_room')
    plt.ylabel('Price')
    plt.savefig('../reports/images/boxplot_avg_price_per_room.png')
    plt.show()

.. figure:: images/boxplot_avg_price_per_room_v2.png

    Боксплот дијаграм обележја *avg_price_per_room* након након уклањања велике једне нетипичне вредности.

Додатно, тестираћемо нормалност расподеле обележја просечне цене собе. Да бисмо утврдили да ли је ово обележје нормално распоређено, применили смо Колмогоров-Смирнов тест, обзиром да наш скуп података садржи велики број узорака. 

.. code-block:: python
    :linenos:

    from scipy.stats import kstest, norm

    # Perform the Kolmogorov-Smirnov test
    kstest_result = kstest(data['avg_price_per_room'], 'norm')

    # Get the test statistic and p-value
    test_statistic = kstest_result.statistic
    p_value = kstest_result.pvalue

    # Define the significance level
    alpha = 0.05

    # Check if the p-value is less than the significance level
    if p_value < alpha:
        print("The values for 'avg_price_per_room' are not normally distributed.")
    else:
        print("The values for 'avg_price_per_room' are normally distributed.")
    
    print(f"p_value: {p_value}, test_statistic: {test_statistic}")

.. code-block:: none

    The values for 'avg_price_per_room' are not normally distributed.

    p_value: 0.0, test_statistic: 1.0

У коду који је примењен, користили смо 0.05 вредност за ниво значајности и уграђену ``scipy.stats`` библиотеку која у себи садржи функцију ``kstest`` за тестирање обележја *Колмогоров-Смирнововим* тестом нормалности. Тест је показао :math:`p`-вредност мању од нивоа значајности, што значи да се нулта хипотеза о нормалности расподеле одбацује.


Обележје *no_of_special_requests*
------------------------

За обележје *no_of_special_requests*, које представља број специјалних захтева које гости имају приликом резервације, уочена је расподела која показује да већина вредности припада интервалу од нула до два захтева.

.. figure:: images/histogram_no_of_special_requests.png

    Дијаграм типа хистограм који представља расподелу обележја *no_of_special_requests*.

Као што је приказано на хистограму, ретке су вредности које премашују два захтева. С обзиром на то да су такви случајеви ретки, и да бисмо смањили сложеност модела, одлучили смо да групишемо све вредности које су једнаке, или веће од два захтева, у категорију 2+. Затим смо применили OH енкодирање на нове категорије, што је омогућило да се ове категорије претворе у бинарне карактеристике.


Детектовање аномалија коришћењем *Isolation Forest* алгоритма
------------------------

Како бисмо додатно детектовали аномалије, одлучили смо се да пробамо и коришћење *Isolation Forest* алгоритма, који изолира аномалије уместо да профилише нормалне податке и користи *Isolation Tree* стабла, која су слична стандардним стаблима одлучивања.

У имплементацији *Isolation Forest* алгоритма, користили смо хиперпараметар контаминације са вредношћу 0.075, што значи да се очекује да око 7.5% података у нашем скупу буде означено као нетипично. Овај проценат је изабран на основу претпоставке удела аномалија у скупу података.

Следећи код представља креирање инстанце класе *Isolation Forest*. Након креирање инстанце, користили смо методу ``fit_predict``, како бисмо детектовали нетипичне вредности у подацима. Као улазне податке користимо све колоне из скупа података осим циљне колоне, јер она не би требала да буде укључена у анализу нетипичних вредности. Тачке које су идентификоване као нетипичне вредности означене су са -1, док су остале тачке означене са 1. Коначно, издвојили смо све вредности које су означене као нетипичне.

.. code-block:: python
    :linenos:

    # Detect the outliers in each column using the IsoForest algorithm
    from sklearn.ensemble import IsolationForest

    # Create an instance of the IsolationForest class
    iso_forest = IsolationForest(contamination=0.075, random_state=0)

    # Use fit predict to detect outliers in the data
    outliers = iso_forest.fit_predict(data.drop(columns=['booking_status'], axis=1))
    outliers_iso_forest = outliers[outliers == -1]

Како бисмо приказали нетипичне вредности у нашем скупу података, морали смо да искористимо *t-SNE (t-distributed Stochastic Neighbor Embedding)* алгоритам за редукцију димензија. Параметар *n_components* постављамо на 2 обзиром да желимо да прикажемо нетипичне вредности на дводимензионалном графику. Приказ нетипичних вредности радимо на стандардни начин коришћењем тачкастог дијаграма.

.. code-block:: python
    :linenos:

    # Detect why the outliers are outliers
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt

    # Reduce the dimensionality of the data
    tsne = TSNE(n_components=2)
    data_reduced = tsne.fit_transform(data)

    # Plot the data
    plt.figure(figsize=(10, 8))
    plt.scatter(data_reduced[:, 0], data_reduced[:, 1], c=outliers, cmap='viridis')
    plt.colorbar()
    plt.title('Outliers detected by Isolation Forest')
    plt.xticks([])
    plt.yticks([])
    plt.savefig('../reports/images/outliers_iso_forest.png')
    plt.show()


.. figure:: images/outliers_iso_forest.png

    Графички приказ нетипичних вредности добијених помоћу *Isolation Forest* алгоритма.

Љубичастом бојом на графику, приказане су тачке које су алгоритмом *Isolation Forest* oзначене као нетипичне у нашем скупу података. Ових вредности има 2596. Слично као и са осталим нетипичним вредностима, одлучујемо се да ове вредности избацимо из нашег скупа података.

Додатно, детаљнијом анализом одлучили смо се да проверимо да ли постоје записи код којих је датум пристизања 29. фебруар. Обзиром да се ради о годинама 2017 и 2018, које нису преступне, овакви записи би се сматрали грешком. На једноставан начин закључили смо да ових записа укупно има 28, и одбацили их.
