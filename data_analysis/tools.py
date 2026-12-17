import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy import linalg
import itertools
import seaborn as sns

from scipy.stats import f_oneway, multivariate_normal
from scipy.special import logsumexp
from scipy.optimize import linear_sum_assignment

from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture, BayesianGaussianMixture
from sklearn.model_selection import GridSearchCV
from sklearn.mixture._gaussian_mixture import _compute_precision_cholesky
from sklearn.metrics import adjusted_rand_score, confusion_matrix, normalized_mutual_info_score, homogeneity_completeness_v_measure
from sklearn.linear_model import LinearRegression

from config import colorlist, SEED, GMM_KWARGS, choice_list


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

def true_label(dataframe, choice_list = choice_list):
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

    df['true_label'] = np.select(condition_list, choice_list, default= 'unassigned')

    return df


'''
FUNCTIONS
'''


def aic_bic_gridsearch(df, features, n_components=10, seeds=range(10), n_init=5):
    X = df[features]
    results = []
    for covariance_type in ["spherical", "tied", "diag", "full"]:
        for k in range(1, n_components + 1):
            for seed in seeds:
                gmm = GaussianMixture(covariance_type=covariance_type, n_components=k,
                                      random_state=seed, n_init=n_init, max_iter=200).fit(X)
                results.append({'n_components': k, 'covariance_types': covariance_type,
                                'seed': seed, 'BIC': gmm.bic(X), 'AIC': gmm.aic(X)})

    df_raw = pd.DataFrame(results)
    df_summary = (df_raw.groupby(['covariance_types', 'n_components'])[['BIC', 'AIC']]
                        .agg(['mean', 'std']).reset_index())
    df_summary.columns = ['covariance_types', 'n_components',
                          'BIC_mean', 'BIC_std', 'AIC_mean', 'AIC_std']
    return df_summary, df_raw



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

# compare 'true' and assigned label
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


# linear regression
def lin_fit(df, x, y):
    X = df[x].to_numpy(dtype=float)
    Y = df[y].to_numpy(dtype=float)
    reg = LinearRegression().fit(X, Y)

    # covariance of the parameters: s^2 (A^T A)^-1, with an intercept column
    A = np.column_stack([np.ones(len(X)), X])
    resid = Y - reg.predict(X)
    dof = len(X) - A.shape[1]
    s2 = resid @ resid / dof
    cov = s2 * np.linalg.inv(A.T @ A)
    err = np.sqrt(np.diag(cov))

    return reg.score(X, Y), reg.coef_, err[1:]


# assignment stability (adjusted rand index / score)
def assignment_stability(
        X, 
        n_components, 
        n_runs=20, 
        mode="seed",
        predict=None, 
        ref_seed=SEED, 
        kw = GMM_KWARGS
    ):
    pred = predict or (lambda g, A: g.predict(A))
    rng = np.random.default_rng(ref_seed)

    ref_gmm = GaussianMixture(n_components, random_state=ref_seed, **kw).fit(X)
    ref = pred(ref_gmm, X)

    labels = []
    for r in range(n_runs):
        if mode == 'seed':
            g = GaussianMixture(n_components, random_state=r, **kw).fit(X)
        elif mode == 'bootstrap':
            idx = rng.integers(0, len(X), len(X))
            g = GaussianMixture(n_components, random_state=r, **kw).fit(X.iloc[idx])
        
        labels.append(pred(g, X))

    ari_ref = np.array([adjusted_rand_score(ref, l) for l in labels])
    ari_pair = np.array([adjusted_rand_score(labels[i], labels[j])
                         for i in range(n_runs) for j in range(i + 1, n_runs)])

    summary = {
        'mode': mode, 
        'n_components': n_components,
        'ari_ref_mean': ari_ref.mean(), 
        'ari_ref_std': ari_ref.std(),
        'ari_ref_min': ari_ref.min(),
        'ari_pair_mean': ari_pair.mean(), 
        'ari_pair_min': ari_pair.min()
    }
    return {'summary': summary, 'ari_ref': ari_ref, 'ari_pair': ari_pair}


# sampling comaprison - checking how relevant each feature is for cluster assignments
def sampling_comparison(gmm, X, groups, n_repeats=200, random_state=SEED):
    rng = np.random.default_rng(random_state)
    cols = list(X.columns)
    predict = lambda A: gmm.predict(pd.DataFrame(A, columns=cols))
    X = np.asarray(X, dtype=float)
    n = len(X)
    ref = predict(X)

    rows = []
    for name, features in groups.items():
        idx = [cols.index(f) for f in features]
        scores = np.empty(n_repeats)
        for r in range(n_repeats):
            X_edited = X.copy()
            k = rng.choice(gmm.n_components, size=n, p=gmm.weights_)
            for c in np.unique(k):
                m = k == c
                mu = gmm.means_[c, idx]
                cov = gmm.covariances_[c][np.ix_(idx, idx)]
                X_edited[np.ix_(m, idx)] = rng.multivariate_normal(mu, cov, size=m.sum())
            
            scores[r] = adjusted_rand_score(ref, predict(X_edited))
        rows.append({"group": name, "mean_ari": scores.mean(), "std_ari": scores.std()})
    return pd.DataFrame(rows).sort_values("mean_ari").reset_index(drop=True)


# determine cluster medians
def cluster_medians(df, features, feature = 'predictions'):
    cluster_median = df.groupby(feature)[features].median()
    cluster_median['n'] = df[feature].value_counts().sort_index()
    return cluster_median

# marginalization
def marginalize_gmm(gmm, X, marginalize):
    cols = list(X.columns)
    keep = [c for c in cols if c not in marginalize]
    idx = [cols.index(c) for c in keep]
    X_keep = X[keep].to_numpy()

    log_p = np.column_stack([
        np.log(gmm.weights_[k]) + multivariate_normal(
            mean=gmm.means_[k, idx],
            cov=gmm.covariances_[k][np.ix_(idx, idx)]
        ).logpdf(X_keep)
        for k in range(gmm.n_components)
    ])
    proba = np.exp(log_p - logsumexp(log_p, axis=1, keepdims=True))
    return log_p.argmax(axis=1), proba


# membership confidence
def membership_conf(df, membership = 'predictions', max_prob = 'max_prob', threshold = 0.9):
    group = df.groupby(membership)[max_prob]
    val = pd.DataFrame({
        'n': group.size(),
        'median_prob': group.median(),
        f'frac_above_{threshold}': group.apply(lambda s: (s > threshold).mean())
    })
    return val


# match labels to clusters
def match_labels(ref, labels, n_components):
    cm = confusion_matrix(ref, labels, labels=range(n_components))
    row, col = linear_sum_assignment(-cm)         
    mapping = dict(zip(col, row))
    return np.array([mapping[l] for l in labels])

# cluster stability
def cluster_stability(df, n_components, n_runs=50, mode='bootstrap', pred=None, SEED=SEED, GMM_KWARGS=GMM_KWARGS):
    pred = pred or (lambda g, A: g.predict(A))
    rng = np.random.default_rng(SEED)

    ref_gmm = GaussianMixture(n_components, random_state=SEED, **GMM_KWARGS).fit(df)
    ref = pred(ref_gmm, df)

    jac = np.full((n_runs, n_components), np.nan)
    for r in range(n_runs):
        if mode == 'bootstrap':
            idx = rng.integers(0, len(df), len(df))
            g = GaussianMixture(n_components, random_state=r, **GMM_KWARGS).fit(df.iloc[idx])
        else:
            g = GaussianMixture(n_components, random_state=r, **GMM_KWARGS).fit(df)

        lab = match_labels(ref, pred(g, df), n_components)
        for c in range(n_components):
            a, b = ref == c, lab == c
            union = (a | b).sum()
            if union:
                jac[r, c] = (a & b).sum() / union

    return pd.DataFrame({
        'cluster': range(n_components),
        'n': np.bincount(ref, minlength=n_components),
        'jaccard_mean': np.nanmean(jac, axis=0),
        'jaccard_std': np.nanstd(jac, axis=0),
        'jaccard_min': np.nanmin(jac, axis=0),
        'frac_dissolved': (jac < 0.5).mean(axis=0),
    })

# agreemnt with true labels
def label_agreement(df, cluster_types=('predictions', 'cluster_marg'), true_col='true_label'):
    assigned = df[true_col] != 'unassigned'
    print(f"unassigned: {(~assigned).sum()} of {len(df)}")

    true = df.loc[assigned, true_col]
    rows = []
    for ct in cluster_types:
        p = df.loc[assigned, ct]
        h, c, v = homogeneity_completeness_v_measure(true, p)
        rows.append({'comparison': f'{true_col} vs {ct}',
                     'ARI': adjusted_rand_score(true, p),
                     'NMI': normalized_mutual_info_score(true, p),
                     'homogeneity': h, 'completeness': c, 'V': v})

    a, b = df[cluster_types[0]], df[cluster_types[1]]
    h, c, v = homogeneity_completeness_v_measure(a, b)
    rows.append({'comparison': f'{cluster_types[0]} vs {cluster_types[1]}',
                 'ARI': adjusted_rand_score(a, b),
                 'NMI': normalized_mutual_info_score(a, b),
                 'homogeneity': h, 'completeness': c, 'V': v})
    return pd.DataFrame(rows)


# implementing f oneway again


def ftest(df, features, pred = 'predictions'):
    results = []
    for feature in features:
        groups = [group[feature] for _, group in df.groupby(pred)]
        F,p = f_oneway(*groups, equal_var=False)
        results.append({
            'feature': feature,
            'F_stat': F,
            'p_val': p
        })
    return(pd.DataFrame(results))