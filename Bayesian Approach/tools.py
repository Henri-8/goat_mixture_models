import os
import time
import zarr
import warnings
import shutil
from pathlib import Path
import xarray as xr
import inspect

import pandas as pd
import numpy as np
import functools

# JAX
import jax
import jax.numpy as jnp

# numpyro
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, log_likelihood


# sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

# arviz
import arviz as az
from arviz_stats.manipulation import thin


############################################################
#################          DEFAULTS        #################
############################################################

DEFAULT_PATH = './data/PS_2026.11.04_09.11.13.csv'


DEFAULT_COLS = [
    # identification  
    "pl_name",
    "hostname",
    "default_flag",
    "pl_controv_flag",
    # planetary feautres
    "pl_orbper",
    "pl_orbsmax",
    "pl_rade",
    "pl_masse",
    "pl_orbeccen",
    "pl_eqt",
    # stellar features
    "st_teff",
    "st_rad",
    "st_mass",
    "st_met",
]

DEFAULT_FEATS = [
    "pl_orbper",
    "pl_rade",
    "pl_masse",
    
    "st_teff",
    "st_rad",
    "st_mass",
    'st_met'
    ]

DEFAULT_LOG_FEATS = [
    "pl_orbper",
    "pl_rade",
    "pl_masse",
    
    "st_rad",
    "st_teff",
    "st_mass",
    ]


############################################################
###############  LOADING AND PREPROCESSING  ################
############################################################


def load_data(columns=DEFAULT_COLS, path=DEFAULT_PATH, comment='#'):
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
    params.to_csv('./scaler_params.csv')

    return df


def compute_thin_factor(idata: az.InferenceData, min_draws_per_chain: int = 100) -> int:
    """Estimate worst-case integrated autocorrelation time across all parameters."""
    n_draws = idata.posterior.sizes["draw"]

    # Relative ESS = ESS / total_draws = 1 / tau
    ress_bulk = az.ess(idata, method="bulk", relative=True).to_array().min().item()
    ress_tail = az.ess(idata, method="tail", relative=True).to_array().min().item()
    min_ress = min(ress_bulk, ress_tail)

    if not np.isfinite(min_ress) or min_ress <= 0:
        return 1

    tau_max = int(np.ceil(1.0 / min_ress))

    # Cap thinning so each chain retains at least `min_draws_per_chain` draws
    max_allowed_thin = max(1, n_draws // min_draws_per_chain)
    return max(1, min(tau_max, max_allowed_thin))

############################################################
#################    SAVING THE MODEL      #################
############################################################


def total_summary(dt, label, base_output_dir):
    # Compute Summary Statistics
    with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="invalid value encountered in scalar divide",
                category=RuntimeWarning,
            )
            summary_df = az.summary(dt)

    # Handle Path
    output_dir = Path(base_output_dir) / str(label)
    output_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir = Path(os.environ.get("TMPDIR", "/tmp"))
    safe_label = str(label).replace("/", "_")
    local_summary_csv = scratch_dir / f"{safe_label}_mcmc_summary_full.csv"

    # Save Summary Statistics
    summary_df.to_csv(local_summary_csv)
    shutil.move(str(local_summary_csv), str(output_dir / "mcmc_summary_full.csv"))

def thin_chains(dt, min_ss):
    n_draws = dt["posterior"].sizes["draw"]
    n_chains = dt["posterior"].sizes["chain"]

    # az.ess returns total ESS across all chains; divide by n_chains for per-chain ESS
    ess_per_chain = az.ess(dt["posterior"]).ds.to_array().min().item() / n_chains
    factor = max(1, min(int(n_draws / ess_per_chain), n_draws // min_ss))

    posterior_thinned = thin(dt["posterior"], factor=factor)

    dt_out = dt.copy()
    dt_out["posterior"] = posterior_thinned
    return dt_out

def eval_ll(dt):
    # 1. Extract only the 4 latent sites from dt["posterior"]
    latent_sites = ["w", "mu", "sigma", "L_corr"]
    posterior_samples = {
        k: jnp.asarray(dt["posterior"][k].values)
        for k in latent_sites
    }

    # 2. Use dt["observed_data"]["x"] (DataTree uses dict indexing, not dot access, and x is observed_data)
    obs_da = dt["observed_data"]["x"]
    X = jnp.asarray(obs_da.values)
    K = posterior_samples["w"].shape[-1]

    # 3. Pass posterior_samples as 2nd arg, and use batch_ndims=2 (plural)
    ll = log_likelihood(
        mv_gmm_full,
        posterior_samples,
        K=K,
        data=X,
        batch_ndims=2,
        parallel=True,
    )

    # 4. Attach log_likelihood node back to the DataTree
    obs_dim = obs_da.dims[0]
    ll_ds = az.dict_to_dataset(
        ll,
        inference_library=numpyro,
        dims={"x": [obs_dim]},
        coords={obs_dim: obs_da.coords[obs_dim]},
    )
    dt["log_likelihood"] = xr.DataTree(ll_ds)

    return dt

def save_dt(dt, label, base_output_dir):
    # Handling Path
    output_dir = Path(base_output_dir) / str(label)
    output_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir = Path(os.environ.get("TMPDIR", "/tmp"))
    safe_label = str(label).replace("/", "_")
    local_zarr_dir = scratch_dir / f"{safe_label}_mcmc_results.zarr"

    if local_zarr_dir.exists():
        shutil.rmtree(local_zarr_dir)

    # 1. If legacy InferenceData is ever passed, convert to DataTree
    if hasattr(dt, "to_datatree"):
        dt = dt.to_datatree()

    # 2. Only pass zarr_format if this xarray version's DataTree.to_zarr accepts it
    to_zarr_params = inspect.signature(dt.to_zarr).parameters
    if "zarr_format" in to_zarr_params:
        dt.to_zarr(str(local_zarr_dir), zarr_format=3)
    else:
        dt.to_zarr(str(local_zarr_dir))

    archive_path = shutil.make_archive(
        base_name=str(scratch_dir / f"{safe_label}_mcmc_results.zarr"),
        format="zip",
        root_dir=str(local_zarr_dir),
    )
    shutil.rmtree(local_zarr_dir)
    shutil.move(archive_path, str(output_dir / "mcmc_results.zarr.zip"))

    # # Convert to zarr
    # dt.to_zarr(str(local_zarr_dir), zarr_format=3)
    


def post_processing(mcmc, label: str, base_output_dir: str = "/cluster/home/mklemm", min_ss: int = 100):
    print('###############################################')
    print('Performing Post Processing')
    t0 = time.perf_counter()
    dt = az.from_numpyro(
        mcmc, 
        log_likelihood=True,
        # posterior_predictive={}, # possibly remove this
        )
    print(f'Conversion to datatree took {time.perf_counter() - t0:.2f}')
    # 1. convert to arviz datatree (NO LOG_LIKELIHOOD EVALUATION)
    # 2. compute summary statistics -> save summary statistics

    save_dt(dt, label=label, base_output_dir=base_output_dir)
    return None


    print('Calculating Summary Statistics')
    total_summary(dt, label=label, base_output_dir=base_output_dir)
    t1 = time.perf_counter()
    print(f'Saving Summary Statistics took {t1 - t0:.2f}s')

    # 3. thin the chains by auto-correlation time (with minimal number of samples)
    dt_thinned = thin(dt) # thin_chains(dt, min_ss)
    t2 = time.perf_counter()
    print(f'Thining chain took {t2 - t1:.2f}s')
    
    # 5. evaluate the log_likelihood -> enable parallel
    dt_thin_w_ll = eval_ll(dt_thinned)
    t3 = time.perf_counter()
    print(f'Evaluating Log Likelihood took {t3 - t2:.2f}s')


    # 6. save the resulting datatree
    save_dt(dt_thin_w_ll, label=label, base_output_dir=base_output_dir)
    t_end = time.perf_counter()
    print(f'Saving DataTree took {t_end - t3:.2f}s')
    print(f'Post Processing took {t_end - t0:.2f}s')
    print('###############################################')
    # -> not relabled yet

############################################################
#################  MODEL INITIALIZATION    #################
############################################################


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

    order = jnp.argsort(means[:, 0])
    weights = weights[order]
    means = means[order]
    sigmas = sigmas[order]
    L_corr = L_corr[order]

    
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

############################################################
#################          SAMPLING        #################
############################################################

def run_mcmc(k, 
             base_vals, 
             X, 
             num_warmup=1000, 
             num_samples=1000, 
             chains=8, 
             chain_method='parallel', 
             base_output_dir: str = "/cluster/home/mklemm"
             ):
    kernel = NUTS(
    mv_gmm_full,
    target_accept_prob=0.8,
    max_tree_depth=8,
    init_strategy=init_jittered_em(base_values=base_vals, scale=0.05),
    )


    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=chains,
        chain_method=chain_method,
        progress_bar=False
    )

    print(f'Start Sampling for K={k}')

    mcmc.run(jax.random.PRNGKey(42), K=k, data=X)

    print('Save Model')
    post_processing(mcmc, f'k_{k}', base_output_dir=base_output_dir)
    # save_model(mcmc, f'k_{k}')


def mcmc_sample_for_k(Ks, X, num_warmup=500, num_samples=2500, chains=16, chain_method='parallel', base_output_dir: str = "/cluster/home/mklemm"):

    for k in Ks:

        gmm = GaussianMixture(
                n_components=k, 
                covariance_type='full',
                n_init=10,
                max_iter=200,
                random_state=42
            )

        gmm.fit(X)

        base_vals = base_values(gmm)
        run_mcmc(
            k, 
            base_vals=base_vals, 
            X=X, 
            num_warmup=num_warmup, 
            num_samples=num_samples, 
            chains=chains,
            chain_method=chain_method,
            base_output_dir=base_output_dir
            )

############################################################
#################          MODEL           #################
############################################################

def mv_gmm_full(K, data):
    '''
        Multivariate Gaussian Mixture Model with 
        - weights ~ Dirichlet(1.0)
        - mu ~ Normal(0.0, 5.0)
        - sigma ~ LogNormal(0.0, 0.7)
        - L_corr ~ LKJ(eta=2.0)

    '''
    N, D = data.shape

    # 1. define priors
    weights = numpyro.sample('w', dist.Dirichlet(jnp.full(K, 1.0)))

    with numpyro.plate('components', K):
        mus = numpyro.sample('mu', dist.Normal(0.0, 5.0).expand([D]).to_event(1))
        sigmas = numpyro.sample('sigma', dist.LogNormal(0.0, 0.7).expand([D]).to_event(1))
        L_corr = numpyro.sample("L_corr", dist.LKJCholesky(D, concentration=1.0))

    scale_tril = sigmas[..., None] * L_corr

    # 2. define mixture
    mixture = dist.MixtureSameFamily(
        mixing_distribution = dist.Categorical(weights),
        component_distribution = dist.MultivariateNormal(mus, scale_tril=scale_tril)
    )

    with numpyro.plate('obs', N):
        numpyro.sample('x', mixture, obs=data)

