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

# standard settings of gmm
SEED = 42
GMM_KWARGS = dict(covariance_type = 'full', n_init = 20, max_iter = 200)

# data path
filename = 'data/PS_2026.11.04_09.11.13.csv'

# columns and features for preprocessing (and analysis obv)
columns = [
    # identification  
    "pl_name",
    "hostname",
    "default_flag",
    "pl_controv_flag",
    "discoverymethod",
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
    "pl_orbper",
    "pl_orbsmax",
    "pl_rade",
    "pl_masse",
    "pl_orbeccen",
    "pl_eqt",
    
    "st_teff",
    "st_rad",
    "st_mass",
    "st_met",
    ]

full_log_features = [
    "pl_orbper",
    "pl_orbsmax",
    "pl_rade",
    "pl_masse",
    "pl_eqt",
    
    "st_rad",
    "st_teff",
    "st_mass"
    ]


# reduced feature set
sampling_features = [
    "pl_orbper",
    "pl_rade",
    "pl_masse",
    
    "st_teff",
    "st_rad",
    "st_mass",
    "st_met",
    ]

sampling_log_features = [
    "pl_orbper",
    "pl_rade",
    "pl_masse",
    
    "st_rad",
    "st_teff",
    "st_mass"
    ]