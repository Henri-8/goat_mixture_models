import pandas as pd
import numpy as np
import functools

# JAX
import jax
import jax.numpy as jnp

# numpyro
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS


# sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

# arviz
import arviz as az


############################################################
#################          DEFAULTS        #################
############################################################

DEFAULT_PATH = './data/PS_2026.11.04_09.11.13.csv'


DEFAULT_COLS = [
    "pl_name",
    "hostname",
    "default_flag",
    "pl_rade",
    "pl_masse",
    "pl_orbper",
    "pl_orbsmax",
    'st_teff',
    "st_mass",
    "st_rad",
    "st_met",
    'pl_eqt'
    ]

DEAFULT_FEATS = [
    'pl_orbper',
    'pl_orbsmax',
    'pl_rade',
    'pl_masse',
    'pl_eqt',
    'st_teff',
    'st_rad',
    'st_mass',
    'st_met'
]

DEAFULT_LOG_FEATS = [
    "pl_orbper",
    "pl_orbsmax",
    "pl_rade",
    "pl_masse",
    "pl_eqt",

    "st_rad",
    'st_mass',
    'st_teff',
    ]


############################################################
#################          HELPERS        #################
############################################################


def load_data(columns=DEFAULT_COLS, path = DEFAULT_PATH):
    df = pd.read_csv(path, comment='#')
    df = df[columns]
    return df


def preporcessing(raw_data, features=DEAFULT_FEATS, drop_na=True, normalize=True, log_axes=DEAFULT_LOG_FEATS):    
    # Remove duplicates
    df = raw_data.loc[raw_data['default_flag'] == True, features].copy()
    # Drop rows with missing values
    if drop_na:
        df = df.dropna()
    if log_axes != None:
        df[log_axes] = np.log10(df[log_axes])
        df = df.rename(columns=lambda x: x + '_log' if x in log_axes else x)
    if normalize:
        df[df.columns] = StandardScaler().fit_transform(df[df.columns])

    print(df.shape)
    return df

def base_values(gmm: GaussianMixture, jitter_cov=1e-6):
    weights = jnp.asarray(gmm.weights_)
    covariances = jnp.asarray(gmm.covariances_)
    means = jnp.asarray(gmm.means_)

    K, D = means.shape

    covs = covariances + jitter_cov * jnp.eye(D)
    sigmas = jnp.sqrt(jnp.diagonal(covs, axis1=-2, axis2=-1))
    corrs = covs / (sigmas[...,:,None] * sigmas[..., None, :])
    corrs = .5 * (corrs + jnp.swapaxes(corrs, axis1=-1, axis2=-2))
    L_corr = jnp.linalg.cholesky(corrs)
    
    return {
        'w': weights,
        'mu': means,
        'sigma': sigmas,
        'L_corr': L_corr
    }


def init_jittered_em(site=None, *, base_values, scale=.1, jitter_cov=1e-6):
    if site is None:
        return functools.partial(init_jittered_em, base_values=base_values, scale=scale, jitter_cov=jitter_cov)

    if site['type'] == 'sample' and not site['is_observed']:
        name = site['name']
        if name not in base_values:
            return None

        value = base_values[name]
        rng_key = site['kwargs'].get('rng_key')
        if rng_key is None:
            return value

        match name:
            case 'w':
                return jax.nn.softmax(jnp.log(value) + scale * jax.random.normal(rng_key, value.shape))
            case 'mu':
                return value + scale * base_values['sigma'] * jax.random.normal(rng_key, value.shape)
            case 'sigma':
                return value * jnp.exp( scale * jax.random.normal(rng_key, value.shape))
            case 'L_corr':
                return value

    return None


def save_model(model: MCMC, label):
    idata = az.from_numpyro(model, log_likelihood=True)

    idata.to_netcdf(f'mcmc_results_{label}.nc')

def run_mcmc(k, base_vals, X):
    kernel = NUTS(
        mv_gmm_full,
        target_accept_prob=.9,
        init_strategy=init_jittered_em(base_values=base_vals, scale=.1)
    )

    mcmc = MCMC(
        kernel,
        num_warmup=1000,
        num_samples=1000,
        num_chains=8,
        chain_method='vectorized',
        progress_bar=False
    )

    print(f'Start Sampling for K={k}')

    mcmc.run(jax.random.PRNGKey(42), K=k, data=X)

    print('Save Model')
    save_model(mcmc, f'k_{k}')


def mcmc_sample_for_k(Ks):
    raw_data = load_data()

    data = preporcessing(raw_data)

    X = jnp.asarray(data)

    for k in Ks:
        print(k)

        gmm = GaussianMixture(
                n_components=k, 
                covariance_type='full',
                n_init=10,
                max_iter=200,
                random_state=42
            )

        gmm.fit(X)

        base_vals = base_values(gmm)
        run_mcmc(k, base_vals=base_vals, X=X)



############################################################
#################          MODEL           #################
############################################################

def mv_gmm_full(K, data):
    '''
        Multivariate Gaussian Mixture Model with 
        - weights ~ Dirichlet(1.0)
        - mu ~ Normal(0.0, 5.0)
        - sigma ~ LogNormal(0.0, 0.7)
        - L_corr ~ Cholesky

    '''
    N, D = data.shape
    # 1. define priors

    weights = numpyro.sample('w', dist.Dirichlet(jnp.full(K, 1.0)))

    with numpyro.plate('components', K):
        mus = numpyro.sample('mu', dist.Normal(0.0, 5.0).expand([D]).to_event(1))
        sigmas = numpyro.sample('sigma', dist.LogNormal(0.0, 0.7).expand([D]).to_event(1))
        L_corr = numpyro.sample("L_corr", dist.LKJCholesky(D, concentration=2.0))

    scale_tril = sigmas[..., None] * L_corr
    # for some reason the cholesky correction

    # 2. define mixture
    mixture = dist.MixtureSameFamily(
        mixing_distribution = dist.Categorical(weights),
        component_distribution = dist.MultivariateNormal(mus, scale_tril=scale_tril)
    )

    with numpyro.plate('obs', N):
        numpyro.sample('x', mixture, obs=data)



