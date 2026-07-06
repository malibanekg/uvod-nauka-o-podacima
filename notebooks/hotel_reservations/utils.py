import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from IPython.display import display


# ВИЗУЕЛИЗАЦИЈА ПОДАТАКА ============================================================
def plot_histogram(data, column, kde=True, binwidth=1, add_percentage=True):
    """
    Plots a histogram for the specified column in the dataset.
    
    Parameters:
        data (DataFrame): The dataset containing the column.
        column (str): The name of the column to plot.
    """
    plt.figure(figsize=(10, 5))
    sns.histplot(data[column], kde=kde, binwidth=binwidth,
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
        label = f"{count} ({percentage:.2f}%)" if add_percentage else f"{count}"
        plt.text(bin_center, count, label, ha='center', va='bottom')
    
    # Set the x-ticks to be increased by 1
    plt.xticks(range(min(data[column]), max(data[column]) + 1))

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


def plot_boxplot(data, column, title=None, filename=None, hue_labels=None, show_legend=True):
    """
    Plots a boxplot for the specified column in the dataset.

    Parameters:
        data (DataFrame): The dataset containing the column.
        column (str): The name of the column to plot.
        title (str, optional): The title for the plot.
        filename (str, optional): The name of the file to save the plot as a PNG image.
        value_labels (dict, optional): Mapping of original values to display labels,
            e.g. {0: 'No', 1: 'Yes'}.
        hue (str, optional): Column name to use as hue (grouping). Defaults to column itself.
        hue_labels (dict, optional): Mapping of hue values to legend labels,
            e.g. {0: 'Not Canceled', 1: 'Canceled'}.
    """
    plot_data = data.copy()

    hue_col = column
    if hue_labels is not None:
        hue_col = f'__{column}_label__'
        plot_data[hue_col] = plot_data[column].map(hue_labels)

    order = plot_data[column].value_counts().index.tolist()

    # Исцртавање фреквенције сваке јединствене вредности у колони column
    plt.figure(figsize=(10, 5))
    ax = sns.countplot(
        x=column,
        data=plot_data,
        palette='viridis',
        hue=hue_col,
        order=order
    )

    if show_legend:
        ax.legend(title=column.replace('_', ' ').capitalize())
    else:
        ax.legend_.remove() if ax.legend_ else None

    # Add a title to the plot
    # додавање наслова графикону
    if title:
        ax.set_title(title, fontsize=14)
    else:        
        ax.set_title(f'Учесталост сваке врсте {column.replace("_", " ").capitalize()}', fontsize=14)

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
        ax.annotate(f'{int(count)} ({percentage})', (x, y), ha='center', va='bottom', fontsize=10)

    ax.yaxis.grid(False)
    ax.set_facecolor('white')

    # Save the plot as a PNG file
    # чување графикона као PNG фајла
    if filename:
        plt.savefig(f'../reports/images/{filename}.png')

    # Show the plot
    # приказивање графикона
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.show()


def plot_crosstab_distribution(data, column, save_file=False):
    """
    Plots the distribution of a categorical column against the booking status.
    Parameters:
        data (DataFrame): The dataset containing the column.
        column (str): The name of the categorical column to plot.
        save_file (bool): Whether to save the plot as a PNG file. Default is False.
    """

    plt.figure(figsize=(10, 6))
    ax = pd.crosstab(
        index=data[column],
        columns=data['booking_status']
    ).plot(
        kind='bar',
        stacked=False,  # Set stacked to False
        figsize=(10, 6),
        colormap='Set1'  # Use a color scheme instead of specifying colors
    )

    # Rotate x-axis labels
    # Ротација ознака x-осе
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

    # Set the y-axis label to "count"
    # Постављање назива y-ознаке на "count"
    ax.set_ylabel('count')

    # Add count labels on top of each bar
    # Додавање ознака броја на врх сваке траке
    for p in ax.patches:
        count = p.get_height()
        if count == 0:
            continue
        x = p.get_x() + p.get_width() / 2
        y = p.get_height()
        ax.annotate(f'{int(count)}', (x, y), ha='center', va='bottom')

    # Add a title to the plot
    # Додавање наслова графикону
    ax.set_title(f'{column.replace("_", " ").capitalize()} vs. Booking Status')

    # Add gridlines to the plot background
    # Додавање мреже у позадини графикона
    ax.yaxis.grid(True, linestyle='--', alpha=0.5)

    # Save the plot as a PNG file
    # Чување графикона као PNG фајла
    if save_file:
        plt.savefig(f'../reports/images/{column}_vs_booking_status.png')

    # Show the plot
    # Приказивање графикона
    plt.show()


# ТРАНСФОРМАЦИЈА ПОДАТАКА ===============================================================


def apply_ohe(train, test, column, drop='first', handle_unknown='ignore', show_head=False):
    """
    Fits OneHotEncoder on train, transforms both train and test,
    and replaces the original column with the encoded columns.

    Parameters:
        train (DataFrame): Training dataset.
        test (DataFrame): Test dataset.
        column (str): Column name to encode.
        drop (str): Category dropping strategy. Default 'first'.
        handle_unknown (str): How to handle unknown categories in test. Default 'ignore'.
        show_head (bool): Whether to display head() of both DataFrames after encoding.

    Returns:
        (train, test, encoder): Updated DataFrames and the fitted encoder.

    Example:
        train, test, enc = apply_ohe(train, test, 'no_of_weekend_nights')
        train, test, enc = apply_ohe(train, test, 'type_of_meal_plan', show_head=True)
    """
    enc = OneHotEncoder(drop=drop, handle_unknown=handle_unknown, sparse_output=False)
    enc.fit(train[[column]])

    col_names = enc.get_feature_names_out([column])

    train_encoded = pd.DataFrame(
        enc.transform(train[[column]]).astype('int64'),
        columns=col_names,
        index=train.index
    )
    train = pd.concat([train, train_encoded], axis=1).drop(column, axis=1)

    test_encoded = pd.DataFrame(
        enc.transform(test[[column]]).astype('int64'),
        columns=col_names,
        index=test.index
    )
    test = pd.concat([test, test_encoded], axis=1).drop(column, axis=1)

    if show_head:
        display(train.head())
        display(test.head())

    return train, test, enc
