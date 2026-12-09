import os
os.environ["JAX_PLATFORMS"] = "cpu"

import numpyro
num_chains = int(os.environ.get("SLURM_CPUS_PER_TASK", 16))
numpyro.set_host_device_count(num_chains)

from tools import *

print("Devices:", jax.local_device_count())


# from tools import *

# numpyro.set_host_device_count(4)

columns = [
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

full_features = [
     # "pl_orbsmax",
    # "pl_orbeccen",
    # "pl_eqt",
    
    "pl_orbper",
    "pl_rade",
    "pl_masse",
    
    "st_teff",
    "st_rad",
    "st_mass",
    "st_met",

    ]

full_log_features = [
    # "pl_eqt",
    # "pl_orbsmax",
    
    "pl_orbper",
    "pl_rade",
    "pl_masse",
    
    "st_rad",
    "st_teff",
    "st_mass"
    ]

lim_features = [f"{feature}lim" for feature in full_features]
import_columns = columns + lim_features


PATH = '/cluster/scratch/mklemm/data/PS_2026.11.04_09.11.13.csv'


scaled_features = [f"{feature}_scaled" for feature in full_features]
df_full = preprocess(load_data(import_columns, PATH), full_features, full_log_features)
df_corr_full = df_full[scaled_features].copy()

X = jnp.asarray(df_corr_full)

mcmc_sample_for_k(
    [1,2,3,4,5,6,7,8,9,10],
    X,
    chain_method="parallel",
    num_warmup=500,
    num_samples=2000,
    chains=int(num_chains/2),
)



