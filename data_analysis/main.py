import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score
from sklearn.linear_model import LinearRegression
from sklearn.manifold import TSNE

from scipy.stats import multivariate_normal
from scipy.special import logsumexp

import seaborn as sns

from Archive.tools import *
from plots import *
from config import *


"""""""""""""""""""""""""""""""""
preprocessing and data loading
"""""""""""""""""""""""""""""""""

# adding some more lists of features
lim_features = [f"{feature}lim" for feature in full_features]
import_columns = columns + lim_features

scaled_features = [f"{feature}_scaled" for feature in full_features]

# preprocessing and data loading
df_full = preprocess(load_data(import_columns, filename), full_features, full_log_features)


"""""""""""""""""""""""""""""""""
feature reduction 
(more detailed: workflow/preprocessing_and_feature_selection.ipynb)
"""""""""""""""""""""""""""""""""
# correlation plots
df_corr_full = df_full[scaled_features].copy()

plot_cor(df = df_corr_full)

# eccentricity
plot_eccen(df=df_full)

print('Percent of planets with eccen = 0:', (df_full['pl_orbeccen'] == 0).mean())

# linear regression in log space
# (see deriviation in workflow/preprocessing_and_feature_selection.ipynb)
df_log = np.log10(df_full[full_log_features])

x_semi = ['st_mass', 'pl_orbper']
x_temp = ['st_teff', 'st_rad', 'pl_orbsmax']
x_rad_stel = ['st_mass']

a, b, c = lin_fit(df_log, x_semi, 'pl_orbsmax')
d, e, f = lin_fit(df_log, x_temp, 'pl_eqt')

print('semi-major axis;', 'fit:', a, 'error:', c, 'coeff:', b, 'theory coeff:', 1/3, 2/3)
print('temp;', 'fit:', d, 'error', f, 'coeff:', e, 'theory coeff:', 1, 0.5, -0.5)
print('rad_stel:', lin_fit(df_log, x_rad_stel, 'st_rad'))


"""""""""""""""""""""""""""""""""
Number of components
"""""""""""""""""""""""""""""""""

# Determining number of compoenents
scaled_sampling_features = [f"{feature}_scaled" for feature in sampling_features]
df_sampling = preprocess(load_data(import_columns, filename), sampling_features, sampling_log_features)

print('Number of planets', len(df_sampling))


# AIC and BIC check
df_grid_search, df_raw = aic_bic_gridsearch(df_sampling, scaled_sampling_features, n_components= 20)
plot_aic_bic(df=df_grid_search, path= 'AIC_BIC_sampling')

# assignment stability

rows = [assignment_stability(X = df_sampling[scaled_sampling_features], n_components= k, mode=i)["summary"] 
        for k in range(2, 10) for i in ["seed", "bootstrap"]]
df_stability = pd.DataFrame(rows).round(4)
print(df_stability)

plot_stability(df=df_stability, path='stability_sampling')

# number of components (originally determined in notebook so here i can let it all run in one go)
n_components = 4


"""""""""""""""""""""""""""""""""
evaluating scaled sampling features

- impact
- cluster medians
- true and cluster assignment comparison
- TSNE
- feature feature visualization
"""""""""""""""""""""""""""""""""

# feature impact
gmm = GaussianMixture(
    n_components=n_components, 
    random_state=SEED, 
    **GMM_KWARGS
    ).fit(df_sampling[scaled_sampling_features])

groups = {
    "star group":    ["st_mass_scaled", "st_teff_scaled", "st_rad_scaled"],
    "radius":  ["pl_rade_scaled"],
    "mass":    ["pl_masse_scaled"],
    "period":  ["pl_orbper_scaled"],
    "met":     ["st_met_scaled"],

    "st_mass": ["st_mass_scaled"],
    "st_teff": ["st_teff_scaled"],
    "st_rad":  ["st_rad_scaled"],
}

print('feature impact')
impact = sampling_comparison(gmm, df_sampling[scaled_sampling_features], groups)
print(impact)

# reset gmm for fitting on features
gmm = GaussianMixture(n_components=n_components, random_state=SEED, **GMM_KWARGS)

df_results, gmm = modelling(
    dataframe = df_sampling,
    model = gmm,
    features = scaled_sampling_features,
    n_components = n_components
)

# add true labels to planets
df_results = true_label(df_results)
# compare true and assigned labels
df_comp = comp_true_label_and_cluster_assignment(
    df_results, 
    n_components=n_components,
    choice_list = choice_list
)

print(df_comp)

# median feature per cluster
cluster_med_sample = cluster_medians(df=df_results, features=sampling_features).round(3)
cluster_med_sample.to_csv('data/cluster_med_sample.csv')


# TSNE
df_fitting = df_results[scaled_sampling_features]
tsne = ['tsne_1', 'tsne_2']

df_results[tsne] = TSNE(
        n_components=2, 
        learning_rate='auto',
        init='random', 
        perplexity=50,
        random_state=SEED
        ).fit_transform(df_fitting)

plot_tsne(df=df_results, pred='predictions', path = 'TSNE_sampling')

# feature comp
plot_feature_comparison(df=df_results, features=sampling_features, pred='predictions', path = 'features_sampling')

# cluster stability
sampled_pred = lambda g, A: g.predict(A)
print(cluster_stability(df = df_results[scaled_sampling_features], n_components= n_components, pred=sampled_pred))

# membership
print(membership_conf(df=df_results))


"""""""""""""""""""""""""""""""""
Marginalization of stellar features

evaluating marginalized clusters

- cluster medians
- true and cluster assignment comparison

- feature feature visualization
"""""""""""""""""""""""""""""""""

# Marginalization
stellar = ["st_mass_scaled", "st_teff_scaled", "st_rad_scaled", "st_met_scaled"]
planetary_scaled = ["pl_rade_scaled", "pl_masse_scaled", "pl_orbper_scaled"]
planetary = ["pl_rade", "pl_masse", "pl_orbper"]

labels, proba = marginalize_gmm(gmm, df_results[scaled_sampling_features], stellar)

df_results["cluster_marg"] = labels
probs_mag = [f'prob_{i}_marg' for i in range(n_components)]
df_results[probs_mag] = proba
df_results["max_prob_marg"] = proba.max(axis=1)

# compare true to assigned labels
df_comp = comp_true_label_and_cluster_assignment(
    df_results, 
    n_components=n_components,
    feature='cluster_marg',
    choice_list = choice_list
)

print(df_comp)

# cluster medians marginalization
cluster_med_marg = cluster_medians(df=df_results, features=sampling_features, feature='cluster_marg').round(3)
cluster_med_marg.to_csv('data/cluster_med_marg.csv')

# feature comp
plot_feature_comparison(df=df_results, features=planetary, pred='cluster_marg', path = 'features_marg')

# cluster stability
marg_pred = lambda g, A: marginalize_gmm(g, A, stellar)[0]
print('cluster stab')
print(cluster_stability(df = df_results[scaled_sampling_features], n_components= n_components, pred = marg_pred))


# agreement with true labels pred and marg
print('label agreement')
label_agreement = label_agreement(df=df_results)
label_agreement.to_csv('data/label_agreement.csv')
plot_label_agreement(df_agree=label_agreement)


# membership results
print(membership_conf(df=df_results, membership='cluster_marg', max_prob='max_prob_marg'))
plot_membership_confidence(df=df_results, n_components=n_components)

# TSNE
# TSNE
df_fitting = df_results[planetary_scaled]
tsne = ['tsne_1_marg', 'tsne_2_marg']

df_results[tsne] = TSNE(
        n_components=2, 
        learning_rate='auto',
        init='random', 
        perplexity=50,
        random_state=SEED
        ).fit_transform(df_fitting)

plot_tsne(df=df_results, pred='cluster_marg', path = 'TSNE_marg')



"""""""""""""""""""""""""""""""""
save results as csv

also store values for comparison with marcs model
"""""""""""""""""""""""""""""""""
# save results as csv
df_results.to_csv('data/df_results.csv')

# save means of model for comparison with marcs work
# only form second preprocess with sampling features
means_for_marc = pd.DataFrame(gmm.means_)
means_for_marc.to_csv('data/marcs_means.csv')


"""""""""""""""""""""""""""""""""
discovery method

"""""""""""""""""""""""""""""""""

for method, group in df_results.groupby('discoverymethod'):
    print(method, len(group))



"""""""""""""""""""""""""""""""""
fscore oneway

"""""""""""""""""""""""""""""""""

ftest_sampling = ftest(df = df_results, features = scaled_sampling_features, pred = 'predictions')
plot_ftest(df = ftest_sampling, path = 'ftest_sampling')

ftest_marg = ftest(df = df_results, features = scaled_sampling_features, pred = 'cluster_marg')
plot_ftest(df = ftest_marg, path = 'ftest_marg')
