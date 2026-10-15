import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(columns, path = 'PS_2026.10.07_04.29.46.csv', skip = 96):
    df = pd.read_csv(path, skiprows=skip)
    df = df[columns]
    return df


def preprocess(df, features, log_features):
    # filter out double planets based on default flag parameter
    df = df.drop(df.index[df['default_flag'] == 0])
    # drop rows that dont have all features
    df = df.dropna()
    # applies log10 and sets mean 0 and variance 1 for given features
    df[log_features] = np.log10(df[log_features])
    # giving features is essential so that e.g. str dont make a problem
    df[features] = StandardScaler().fit_transform(df[features])
    return df