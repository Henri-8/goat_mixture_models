import numpy as np
import numpy.typing as npt
import pandas as pd

import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV, ShuffleSplit

########################################################################################
###############                    Pre-Processing                        ###############
########################################################################################

phyical_cols = [
    # System
    # 'sy_snum',
    # 'sy_pnum',
    # Planet
    'pl_orbper',
    # 'pl_orbsmax',
    'pl_rade',
    'pl_masse',
    # 'pl_orbeccen',
    # 'pl_insol',
    # 'pl_eqt',
    # Star
    # 'st_spectype',
    'st_teff',
    # 'st_rad',
    # 'st_mass',
    'st_met',
    # 'st_logg'
]

def prep(raw_data, drop_na=True, normalize=True, log_axes=['pl_orbper', 'pl_rade', 'pl_masse']):    
    # Consider only Confirmed Discoveries
    # df = raw_data[raw_data['soltype'] == "Published Confirmed"]
    # df = df.drop(columns=['soltype'])
    # Remove duplicates
    df = raw_data[raw_data['default_flag'] == True]
    # Remove unphysical columns and errors
    df = df[phyical_cols]
    # Drop rows with missing values
    if drop_na:
        df = df.dropna()
    if log_axes != None:
        df[log_axes] = np.log10(df[log_axes])
        df.rename(columns=lambda x: x + '_log' if x in log_axes else x, inplace=True)
    if normalize:
        df[df.columns] = StandardScaler().fit_transform(df[df.columns])

    print(df.shape)
    return df

def plotter(data, cols, comp=None):
    x, y = cols

    fig, ax = plt.subplots(figsize=(8,6))


    ax.scatter(data[x], data[y], c=comp)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    plt.show()