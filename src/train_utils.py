import pandas as pd
import numpy as np

def load_bank_marketing_dataframe(path="./datasets/bank+marketing/bank/bank-full.csv"):
    """
    Load bank marketing CSV. Convert target 'y' to {0,1} and return DataFrame.
    """
    df = pd.read_csv(path, sep=';', quotechar='"', skipinitialspace=True, encoding='utf-8',) 
    if 'y' not in df.columns:
        raise ValueError("target column 'y' not found")
    if df['y'].dtype == object:
        df['y'] = df['y'].map({'yes': 1, 'no': 0})
    return df

def get_feature_column_lists(df, target_col='y'):
    """
    Return (num_cols, cat_cols) lists based on dtypes and known schema.
    """
    feat_cols = [c for c in df.columns if c != target_col]
    num_cols = df[feat_cols].select_dtypes(include=['int64','float64']).columns.tolist()
    cat_cols = df[feat_cols].select_dtypes(include=['object','category']).columns.tolist()
    return num_cols, cat_cols

def load_dry_bean_dataframe(path):
    """
    Load Dry Bean dataset from Excel or CSV file and return a cleaned DataFrame.
    """
    if path.endswith(".xlsx"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    return df


def get_dry_bean_feature_columns(df, target_col="Class"):
    """
    Split dry bean dataframe into numeric features X and label y.
    Return X (numpy array), y (numpy array).
    """
    X = df.drop(columns=[target_col]).astype(float).values
    y = df[target_col].astype(str).values
    return X, y