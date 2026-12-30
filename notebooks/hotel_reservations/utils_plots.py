import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os


IMAGE_PATH = '../../hotel-reservations/images'
os.makedirs(IMAGE_PATH, exist_ok=True)


# ВИЗУЕЛИЗАЦИЈА ПОДАТАКА ===================================================================
def plot_histogram(data, column, kde=True, binwidth=1, add_percentage=True, label_font_size=12, save_file=True, file_name=None):
    """
    Plots a histogram for the specified column in the dataset.

    Parameters:
        data (DataFrame): The dataset containing the column.
        column (str): The name of the column to plot.
        file_name (str, optional): Custom file name to save the plot as (e.g. 'my_plot.png').
            If not provided, defaults to 'histogram_{column}.png'.
    """
    plt.figure(figsize=(10, 5))
    sns.histplot(data[column], kde=kde, binwidth=binwidth,
                 binrange=(min(data[column]), max(data[column]) + 1), 
                 kde_kws={'bw_adjust': 8})
    plt.title(f'Расподела колоне {column}')
    plt.xlabel(column.replace('_', ' ').capitalize(), fontsize=label_font_size)
    plt.ylabel('Фреквенција', fontsize=label_font_size)
    
    # Count the number of records in each bin
    value_counts = data[column].value_counts()
    total_records = len(data[column])
    
    # Display the count and percentage at the center of each bin
    for index, count in value_counts.items():
        percentage = (count / total_records) * 100
        bin_center = index + 0.5  # Calculate the center of the bin
        label = f"{count} ({percentage:.2f}%)" if add_percentage else f"{count}"
        plt.text(bin_center, count, label, ha='center', va='bottom')
    
    # Set the x-ticks to be increased by 1 (only for integer columns)
    if data[column].dtype in ['int64', 'int32']:
        plt.xticks(range(int(min(data[column])), int(max(data[column])) + 1))

    if save_file:
        plt.savefig(
            os.path.join(IMAGE_PATH, file_name or f'histogram_{column}.png'),
            bbox_inches='tight',
            dpi=150
        )

    plt.show()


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


def plot_barplot(data, column, title=None, hue_labels=None, show_legend=True, label_font_size=12, legend_font_size=None, save_file=True, file_name=None):
    """
    Plots a bar plot (count plot) for the specified column in the dataset.

    Parameters:
        data (DataFrame): The dataset containing the column.
        column (str): The name of the column to plot.
        title (str, optional): The title for the plot.
        hue_labels (dict, optional): Mapping of hue values to legend labels,
            e.g. {0: 'Not Canceled', 1: 'Canceled'}.
        show_legend (bool, optional): Whether to display the legend. Defaults to True.
        legend_font_size (int, optional): Font size for the legend text and title.
            Defaults to label_font_size if not provided.
        save_file (bool, optional): Whether to save the plot as a PNG file. Defaults to True.
        file_name (str, optional): Custom file name to save the plot as (e.g. 'my_plot.png').
            If not provided, defaults to 'barplot_{column}.png'.
    """
    legend_font_size = legend_font_size or label_font_size
    plot_data = data.copy()

    hue_col = column
    if hue_labels is not None:
        hue_col = f'__{column}_label__'
        plot_data[hue_col] = plot_data[column].map(hue_labels)

    order = plot_data[column].value_counts().index.tolist()

    # Исцртавање фреквенције сваке јединствене вредности у колони column
    plt.figure(figsize=(12, 6))
    ax = sns.countplot(
        x=column,
        data=plot_data,
        palette='viridis',
        hue=hue_col,
        order=order
    )

    ax.margins(y=0.10)

    if show_legend:
        ax.legend(title=column.replace('_', ' ').capitalize(), fontsize=legend_font_size, title_fontsize=legend_font_size)
    else:
        ax.legend_.remove() if ax.legend_ else None

    # Add a title to the plot
    # додавање наслова графикону
    if title:
        ax.set_title(title, fontsize=15)
    else:        
        ax.set_title(f'Учесталост сваке врсте {column.replace("_", " ").capitalize()}', fontsize=15)

    # Add count and percentage labels on top of each bar
    # додавање ознака броја и процента на врх сваке траке
    total = len(plot_data[column])
    for p in ax.patches:
        count = p.get_height()
        if count == 0:
            continue
        percentage = '{:.2f}%'.format(100 * count / total)
        x = p.get_x() + p.get_width() / 2
        y = p.get_height()
        ax.annotate(f'{int(count)} ({percentage})', (x, y), ha='center', va='bottom', fontsize=12)

    ax.yaxis.grid(False)
    ax.set_facecolor('white')

    # Show the plot
    # приказивање графикона
    ax.set_xlabel(ax.get_xlabel(), fontsize=label_font_size)
    ax.set_ylabel(ax.get_ylabel(), fontsize=label_font_size)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    # Save the plot as a PNG file
    # чување графикона као PNG фајла
    if save_file:
        plt.savefig(
            os.path.join(IMAGE_PATH, file_name or f'barplot_{column}.png'),
            bbox_inches='tight',
            dpi=150
        )

    plt.show()


def plot_crosstab_distribution(data, column, save_file=True, label_font_size=10, add_percentage=True):
    """
    Plots the distribution of a categorical column against the booking status.
    Parameters:
        data (DataFrame): The dataset containing the column.
        column (str): The name of the categorical column to plot.
        save_file (bool): Whether to save the plot as a PNG file. Default is True.
        label_font_size (int): The font size for the labels. Default is 10.
        add_percentage (bool): Whether to display the row percentage (share within
            each category of `column`) below the count on top of each bar. Default is True.
    """

    plt.figure(figsize=(10, 6))
    crosstab = pd.crosstab(
        index=data[column],
        columns=data['booking_status']
    )
    ax = crosstab.plot(
        kind='bar',
        stacked=False,  # Set stacked to False
        figsize=(10, 6),
        width=0.9,  # Wider bars for a fuller look
        colormap='Set1'  # Use a color scheme instead of specifying colors
    )

    # Add extra headroom above the tallest bar so its label doesn't
    # get clipped by the top border of the plot
    # Додавање додатног простора изнад највишег стуба да се његова
    # ознака не би сецкала на горњој ивици графика
    ax.margins(y=0.15)

    # Rotate x-axis labels
    # Ротација ознака x-осе
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

    # Set the y-axis label to "count"
    # Постављање назива y-ознаке на "count"
    ax.set_ylabel('count', fontsize=12)

    # Set the x-axis label font size to match the y-axis label
    # Постављање величине фонта x-ознаке да одговара y-ознаци
    ax.set_xlabel(ax.get_xlabel(), fontsize=12)

    # Row (per-category) percentages, so that even categories with a small total
    # get a meaningful percentage instead of a near-zero share of the whole dataset
    # Процент унутар реда (категорије), да и категорије са малим бројем
    # појављивања добију смислен проценат, а не занемарљив удео у целом скупу
    row_percentages = crosstab.div(crosstab.sum(axis=1), axis=0) * 100

    # Add count (and, optionally, row percentage) labels on top of each bar.
    # The label is placed ABOVE the bar (not inside it) and split into two short
    # lines, so it stays legible even for very narrow/short bars.
    # Додавање ознака броја (и, опционо, процента унутар реда) на врх сваке траке.
    # Ознака се исписује ИЗНАД траке (не унутар ње) и у два кратка реда,
    # тако да остаје читљива и за уске/ниске траке.
    for container, col in zip(ax.containers, crosstab.columns):
        for bar, category in zip(container, crosstab.index):
            count = bar.get_height()
            if count == 0:
                continue
            x = bar.get_x() + bar.get_width() / 2
            y = bar.get_height()
            if add_percentage:
                percentage = row_percentages.loc[category, col]
                label = f'{int(count)}\n({percentage:.1f}%)'
            else:
                label = f'{int(count)}'
            ax.annotate(
                label, (x, y),
                ha='center', va='bottom',
                fontsize=label_font_size,
                linespacing=1.4
            )

    # Add a title to the plot
    # Додавање наслова графикону
    ax.set_title(f'{column.replace("_", " ").capitalize()} vs. Booking Status')

    # Add gridlines to the plot background
    # Додавање мреже у позадини графикона
    ax.yaxis.grid(True, linestyle='--', alpha=0.5)

    # Save the plot as a PNG file
    # Чување графикона као PNG фајла
    if save_file:
        plt.savefig(
            os.path.join(IMAGE_PATH, f'crosstab_{column}.png'),
            bbox_inches='tight',
            dpi=150
        )

    # Show the plot
    # Приказивање графикона
    plt.show()
