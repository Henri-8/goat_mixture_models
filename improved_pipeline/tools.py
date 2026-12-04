import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy import linalg
import itertools
import seaborn as sns
from scipy.stats import f_oneway

from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture, BayesianGaussianMixture
from sklearn.model_selection import GridSearchCV
from sklearn.mixture._gaussian_mixture import _compute_precision_cholesky
from sklearn.manifold import TSNE


colorlist = [
    '#01BAEF', 
    '#E71D36', 
    '#FFE066', 
    '#68B677', 
    '#FF7A33', 
    '#4F359B', 
    '#A9FBD7',
    '#F5B700'
]



'''
FUNCTIONS PREPROCESS
'''

def load_data(columns, path, comment='#'):
    df = pd.read_csv(path, comment = comment)
    df = df[columns]
    return df

def preprocess(df, features, log_features):
    # filter out all non default parameters:
    df = df.drop(df.index[df['default_flag'] == 0])
    # filter out controversial planets:
    df = df.drop(df.index[df['pl_controv_flag'] == 1])
    # filter out limit flags:
    lim_features = [feature + "lim" for feature in features]
    df = df.drop(df.index[(df[lim_features] != 0).any(axis=1)])
    # drop planets missing any features
    df = df.dropna(subset=features)

    scaled_features = [f'{col}_scaled' for col in features]
    log_scaled_features = [f'{col}_scaled' for col in log_features]
    df[scaled_features] = df[features].copy()
    
    # apply log transform 
    df[log_scaled_features] = np.log10(df[log_scaled_features])
    # standardscaler 
    scaler = StandardScaler()
    df[scaled_features] = scaler.fit_transform(df[scaled_features])
    
    params = pd.DataFrame({
        'feature': scaler.feature_names_in_,
        'mean': scaler.mean_,
        'std': scaler.scale_
    })
    params.to_csv('data/scaler_params.csv')

    return df


'''
FUNCTIONS TRUE LABEL
'''

def true_label(dataframe):
    df = dataframe.copy()
    m_jup = df['pl_masse'] / 317.9
    r_jup = df['pl_rade'] / 11.209

    condition_list = [
        # BD
        m_jup > 13,
        # HJ
        (m_jup <= 13) & (r_jup.between(0.74, 2.3)) & (df['pl_orbper'] < 10),
        # WJ       
        (m_jup <= 13) & (r_jup.between(0.74, 2.3)) & (df['pl_orbper'].between(10, 100, inclusive = 'left')),
        # CJ
        (m_jup <= 13) & (r_jup.between(0.74, 2.3)) & (df['pl_orbper'] >= 100),
        # S
        r_jup.between(0.455, 0.74, inclusive = 'left'),
        # N
        r_jup.between(0.276, 0.455, inclusive = 'left'),
        # SN
        r_jup.between(0.17, 0.276, inclusive = 'left'),
        # E
        r_jup < 0.17,
    ]

    choice_list = [
        'BD',
        'HJ',
        'WJ',
        'CJ',
        'S',
        'N',
        'SN',
        'T',
    ]

    df['true_label'] = np.select(condition_list, choice_list, default= 'unassigned')

    return df


'''
FUNCTIONS
'''


def aic_bic_gridsearch(df, features, n_components = 10):
    # criteria    
    
    df_fitting = df[features]

    results = []

    for covariance_type in ["spherical", "tied", "diag", "full"]:
        for n_component in range(n_components):

            gmm = GaussianMixture(
                covariance_type=covariance_type, 
                n_components=n_component+1,
                n_init=20,
                random_state=42,
                max_iter= 100
                )

            gmm.fit(df_fitting)

            results.append({
                'n_components': (n_component+1),
                'covariance_types': covariance_type,
                'BIC': gmm.bic(df_fitting),
                'AIC': gmm.aic(df_fitting),
                #'log_likelihood': gmm.score(df_fitting) * len(df_fitting),
            })

    df_results_grid_search = pd.DataFrame(results)
    return df_results_grid_search



def modelling(dataframe, features, model, n_components):
    df_fit = dataframe[features].copy()
    model = model.fit(df_fit)
    dataframe['predictions'] = model.predict(df_fit)
    probabilities_n = [f'prob_{i}' for i in range(n_components)]
    dataframe[probabilities_n] = np.round(model.predict_proba(df_fit), 3) # maybe no rounding later
    dataframe['max_prob'] = dataframe[probabilities_n].max(axis=1)
    return dataframe, model



def visualize_clusters_simple(dataframe, axis_1 = 0, axis_2 = 1, log = False, colorlist = colorlist):
    fig, ax = plt.subplots(figsize=(10, 6), dpi = 300)

    sns.scatterplot(
        data=dataframe,
        x=axis_1,
        y=axis_2,
        hue = 'predictions',
        palette=colorlist,
        s=30,
        alpha=0.7,
        ax=ax,
    )


    if log:
        plt.xscale('log')
        plt.yscale('log')

    plt.xlabel(axis_1, size = 15)
    plt.ylabel(axis_2, size = 15)
    plt.legend()
    plt.xticks(size = 15)
    plt.yticks(size = 15)

    plt.savefig('plots/clusters')


def comp_true_label_and_cluster_assignment(df, n_components, choice_list, feature = 'predictions'):
    cluster_compositions = []

    for n in range(n_components):

        cluster = df[df[feature] == n]
        label_counts = cluster['true_label'].value_counts()

        cluster_compositions.append({
            'Cluster': n,
            **{label: label_counts.get(label, 0) for label in choice_list}
        })

    return pd.DataFrame(cluster_compositions).set_index('Cluster')
