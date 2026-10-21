import pandas as pd
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder


# ТРАНСФОРМАЦИЈА ПОДАТАКА ================================================================


def apply_one_hot_encoding(train, test, column, drop='first', handle_unknown='ignore', show_head=False):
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
        train, test, enc = apply_one_hot_encoding(train, test, 'no_of_weekend_nights')
        train, test, enc = apply_one_hot_encoding(train, test, 'type_of_meal_plan', show_head=True)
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


def apply_ordinal_encoding(train, test, column, mapping, show_head=True):
    """
    Applies ordinal encoding to a specified column in both train and test datasets.

    Parameters:
        train (DataFrame): Training dataset.
        test (DataFrame): Test dataset.
        column (str): Column name to encode.
        mapping (dict): Mapping of original values to ordinal values.
        show_head (bool): Whether to display head() of both DataFrames after encoding.
    """

    ordinal_encoder = OrdinalEncoder(categories=[list(mapping.keys())])

    ordinal_encoder.fit(train[[column]])
    print(f"Ordinal encoding mapping for '{column}': {mapping}")

    # примени на тест скуп
    train[column] = ordinal_encoder.transform(train[[column]])
    test[column] = ordinal_encoder.transform(test[[column]])

    if show_head:
        display(train.head())
        display(test.head())

    return train, test, ordinal_encoder
