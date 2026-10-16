import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV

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


def aic_bic_gridsearch(df, features, n_components = 11):
    df_fitting = df[features]

    # criteria
    def gmm_bic_score(estimator, df):
        return -estimator.bic(df)

    def gmm_aic_score(estimator, df):
        return -estimator.aic(df)

    scoring = {"BIC": gmm_bic_score, "AIC": gmm_aic_score}
    param_grid = {
        "n_components": range(1, n_components),
        "covariance_type": ["spherical", "tied", "diag", "full"],
    }

    grid_search = GridSearchCV(
        GaussianMixture(), 
        param_grid=param_grid, 
        scoring=scoring, 
        refit = False
    )

    grid_search.fit(df_fitting)

    df_results_grid_search = pd.DataFrame(grid_search.cv_results_)[
        ["param_n_components", "param_covariance_type", "mean_test_BIC", "mean_test_AIC"]
    ]
    
    df_results_grid_search["mean_test_BIC"] = -df_results_grid_search["mean_test_BIC"]
    df_results_grid_search["mean_test_AIC"] = -df_results_grid_search["mean_test_AIC"]
    df_results_grid_search.sort_values(by="mean_test_BIC").head()

    return df_results_grid_search