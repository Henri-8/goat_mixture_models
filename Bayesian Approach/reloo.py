os.environ["JAX_PLATFORMS"] = "cpu"

import numpyro
num_chains = int(os.environ.get("SLURM_CPUS_PER_TASK", 16))
numpyro.set_host_device_count(num_chains)

from tools import load_data, base_values, init_jittered_em, mv_gmm_full

import arviz as az

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from numpyro.infer import Predictive, log_likelihood

import tempfile
import zipfile

import pandas as pd
import numpy as np

import xarray as xr

import numpyro
from numpyro.infer import MCMC, NUTS, log_likelihood
numpyro.set_host_device_count(16)

from sklearn.mixture import GaussianMixture


###################
# Functions

def from_zarr_zip(path):
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(path, "r") as zf:
            zf.extractall(tmpdir)
        dt = xr.open_datatree(tmpdir, engine="zarr").load()
        return dt

class NumPyroGMMWrapper(az.SamplingWrapper):
    def __init__(self, model, K, data, mcmc_kwargs=None, **kwargs):
        self.K = K
        self.data = jnp.asarray(data)
        self.mcmc_kwargs = mcmc_kwargs or {
            "num_warmup": 1000,
            "num_samples": 1000,
            "num_chains": num_chains,
            'chain_method': 'parallel',
            "progress_bar": False,
        }
        # Pass the model function as `model` to SamplingWrapper
        super().__init__(model=model, **kwargs)

    def sel_observations(self, idx):
        """Splits data into training (excluding idx) and held-out (at idx)."""
        # Create a boolean mask to drop the problematic observation(s)
        mask = np.ones(len(self.data), dtype=bool)
        mask[idx] = False
        
        train_data = jnp.asarray(self.data[mask])
        test_data = jnp.asarray(self.data[idx])
        
        # Ensure test_data keeps 2D shape (N_dropped, D) even if 1 point is dropped
        if test_data.ndim == 1:
            test_data = test_data[None, :]
            
        return {"K": self.K, "data": train_data}, {"K": self.K, "data": test_data}

    def sample(self, modified_observed_data):
        """Refits the NumPyro model on the training subset."""
        
        print('Resampling...')
        K = modified_observed_data['K']
        X = modified_observed_data['data']
        gmm = GaussianMixture(
                        n_components=K,
                        covariance_type='full',
                        n_init=10,
                        max_iter=200,
                        random_state=42
                    )

        gmm.fit(X)

        base_vals = base_values(gmm)

        kernel = NUTS(
            self.model,
            target_accept_prob=0.8,
            max_tree_depth=8,
            init_strategy=init_jittered_em(base_values=base_vals, scale=0.05),
            )
        mcmc = MCMC(kernel, **self.mcmc_kwargs)
        # Use a fresh PRNGKey for refitting
        mcmc.run(jax.random.PRNGKey(42), **modified_observed_data)
        return mcmc

    def get_inference_data(self, fitted_model):
        """Converts the refitted MCMC object into an ArviZ DataTree."""
        posterior_samples = fitted_model.get_samples(group_by_chain=True)
        return az.from_dict({"posterior": posterior_samples})


    def log_likelihood__i(self, excluded_obs, idata__i):
        """Computes log-likelihood of the excluded data using the refitted posterior."""
        posterior = idata__i.posterior
        n_chains = posterior.sizes["chain"]
        n_draws = posterior.sizes["draw"]

        flat_samples = {
            var: posterior[var].values.reshape((n_chains * n_draws,) + posterior[var].shape[2:])
            for var in posterior.data_vars
        }

        ll_dict = log_likelihood(self.model, flat_samples, **excluded_obs)
        ll_x = ll_dict["x"].reshape((n_chains, n_draws, -1))

        return xr.DataArray(
            ll_x,
            dims=["chain", "draw", "obs"],
        )



# if __name__ == '__main__':
dt = from_zarr_zip('./8_feats/k_1/mcmc_results.zarr.zip')
# dt = rename_dt_cols(dt)

print('Calculating initial loo...')
loo = az.loo(
    dt,
    pointwise=True,
    )

wrapper = NumPyroGMMWrapper(
    model=mv_gmm_full,
    K=1,
    data=dt['observed_data']['x'],
    idata_orig=dt,
)

print('Starting Reloo...')
reloo_res = az.reloo(
    wrapper,
    loo,
)


print('Saving...')

# Collect available pointwise DataArrays
data_vars = {}
for attr in ["elpd_i", "pareto_k", "p_loo_i", "log_weights"]:
    val = getattr(reloo_res, attr, None)
    if val is not None:
        data_vars[attr] = val

ds = xr.Dataset(
    data_vars=data_vars,
    attrs={
        "kind": reloo_res.kind,
        "elpd": float(reloo_res.elpd),
        "se": float(reloo_res.se),
        "p": float(reloo_res.p),
        "n_samples": int(reloo_res.n_samples),
        "n_data_points": int(reloo_res.n_data_points),
        "scale": reloo_res.scale,
        "warning": int(reloo_res.warning),
        "good_k": float(reloo_res.good_k),
    },
)

ds.to_netcdf("reloo_results_k_1.nc")