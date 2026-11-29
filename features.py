import pandas as pd

TARGET = "is_misplaced"
DROP_COLS = tuple(("item_id", TARGET))


def get_feature_columns(df):
    return tuple(c for c in df.columns if c not in DROP_COLS)


def split_xy(df):
    cols = list(get_feature_columns(df))
    return df[cols], df[TARGET]
