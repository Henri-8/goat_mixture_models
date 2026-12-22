from os import walk
from os.path import join
from pathlib import Path
import tempfile
import zipfile
import inspect

import arviz as az
import arviz_plots as azp
import arviz_stats as azs
import arviz_base as azb
azb.rcParams["stats.ci_kind"] = "hdi" # Use HPD interval by default

from arviz_stats.utils import ELPDData
import xarray as xr
import pandas as pd
import numpy as np



try:
    from arviz_stats.utils import ELPDDataLOO as ELPDContainer
except ImportError:
    ELPDContainer = ELPDData

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from cycler import cycler


# Plotting Style
az.rcParams['plot.max_subplots']=100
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
plt.rcParams["axes.prop_cycle"] = cycler(color=colorlist)



full_features = [
    "pl_orbper",
    "pl_rade",
    "pl_masse",
    "st_teff",
    "st_rad",
    "st_mass",
    "st_met",
    ]

full_log_features = [
    "pl_orbper",
    "pl_rade",
    "pl_masse",
    
    "st_rad",
    "st_teff",
    "st_mass"
    ]



class DTContainer:
    def __init__(
        self,
        dir_path: str | Path | None = None,
        rescale_path: str | Path | None = None,
        feat_names: list[str] | None = None,
        feat_log: list[str] | None = None,
    ) -> None:
        self.dts_: dict[str, xr.DataTree] = {}
        self.dts_rescaled_: dict[str, xr.DataTree] = {}
        self.loos_: dict[str, xr.DataTree] = {}
        self.models_: dict[str, ELPDContainer] = {}
        self.labels_ = feat_names
        self.log_feats_ = feat_log or []

        self.scale_means_: list[float] = []
        self.scale_stds_: list[float] = []

        if dir_path is not None:
            for file_path in sorted(Path(dir_path).rglob("*.zarr.zip")):
                model_name = file_path.parent.name
                print(f"Adding model {model_name}: {file_path}")
                self.dts_[model_name] = self.from_zarr_zip(file_path)
            self.load_elpd_from_dir(dir_path)


        if rescale_path is not None and self.dts_:
            if self.labels_ is None:
                raise ValueError("feat_names must be provided when rescaling.")
            means, stds = self._load_scaler(rescale_path)
            self.scale_means_ = means
            self.scale_stds_ = stds
            self.dts_rescaled_ = {
                name: self.rescale_dt(dt, means, stds)
                for name, dt in self.dts_.items()
            }


    #################################################################
    ###############      Data Loading          ######################
    #################################################################

    def from_zarr_zip(self, path: str | Path) -> xr.DataTree:
        with tempfile.TemporaryDirectory() as tmpdir:
            with zipfile.ZipFile(path, "r") as zf:
                zf.extractall(tmpdir)
            dt = xr.open_datatree(tmpdir, engine="zarr").load()

        # print(f'Number of Chains: {dt.chain}')

        if self.labels_ is not None:
            dt = self.rename_dt_cols(dt)
        return dt

    def _load_scaler(self, rescale_path: str | Path) -> tuple[xr.DataArray, xr.DataArray]:
        scaler_df = pd.read_csv(rescale_path, index_col=0)
        scaler_df["feature_clean"] = scaler_df["feature"].str.replace("_scaled", "", regex=False)
        scaler_df = scaler_df.set_index("feature_clean").loc[self.labels_]

        means = xr.DataArray(
            scaler_df["mean"].values,
            dims=["feature"],
            coords={"feature": self.labels_},
        )
        stds = xr.DataArray(
            scaler_df["std"].values,
            dims=["feature"],
            coords={"feature": self.labels_},
        )
        return means, stds

    def load_elpd_from_dir(self, dir_path: str | Path):
        for file_path in sorted(Path(dir_path).rglob("*.nc")):
            dir_name = file_path.parent.name
            model_name = rf"$K={dir_name.split('_')[1]}$"

            self.loos_[model_name] = self.load_elpd_from_netcdf(file_path)


    def load_elpd_from_netcdf(self, path: str):
        with xr.open_dataset(path) as ds:
            ds = ds.load()

        candidate_kwargs = {
            "elpd": float(ds.attrs["elpd"]),
            "se": float(ds.attrs["se"]),
            "p": float(ds.attrs["p"]),
            "n_samples": int(ds.attrs["n_samples"]),
            "n_data_points": int(ds.attrs["n_data_points"]),
            "scale": ds.attrs["scale"],
            "warning": bool(ds.attrs["warning"]),
            "good_k": float(ds.attrs["good_k"]),
            "elpd_i": ds["elpd_i"] if "elpd_i" in ds else None,
            "pareto_k": ds["pareto_k"] if "pareto_k" in ds else None,
            "p_loo_i": ds["p_loo_i"] if "p_loo_i" in ds else None,
            "log_weights": ds["log_weights"] if "log_weights" in ds else None,
        }

        # Keep only parameters accepted by your installed ELPDDataLOO.__init__
        valid_params = inspect.signature(ELPDContainer.__init__).parameters
        filtered_kwargs = {k: v for k, v in candidate_kwargs.items() if k in valid_params}

        return ELPDContainer(**filtered_kwargs)


    #################################################################
    ###############      Helper Functions      ######################
    #################################################################

    def rename_dt_cols(self, dt: xr.DataTree) -> xr.DataTree:
        post = dt["posterior"].to_dataset()

        dim_map = {
            k: v
            for k, v in {
                "mu_dim_1": "feature",
                "sigma_dim_1": "feature",
                "L_corr_dim_1": "feature",
                "L_corr_dim_2": "feature_2",
            }.items()
            if k in post.dims
        }

        post = post.drop_vars(list(dim_map.keys()), errors="ignore")
        post = post.rename_dims(dim_map)

        coords = {
            dim: self.labels_
            for dim in ("feature", "feature_2")
            if dim in post.dims
        }
        post = post.assign_coords(coords)

        dt_copy = dt.copy()
        dt_copy["posterior"] = xr.DataTree(post)
        return dt_copy


    def rescale_dt(self, dt: xr.DataTree, means: xr.DataArray, stds: xr.DataArray) -> xr.DataTree:
        post = dt["posterior"].to_dataset().copy()

        mu_unscaled = post["mu"] * stds + means
        sigma_unscaled = post["sigma"] * stds

        is_log = mu_unscaled["feature"].isin(self.log_feats_)
        ln10 = np.log(10.0)

        mu_ln = mu_unscaled * ln10
        sigma_ln = sigma_unscaled * ln10

        mu_linear = np.exp(mu_ln)
        post["mu"] = xr.where(is_log, mu_linear, mu_unscaled)

        sigma_linear = post["mu"] * np.sqrt(np.expm1(sigma_ln ** 2))
        post["sigma"] = xr.where(is_log, sigma_linear, sigma_unscaled)
        
        dt_copy = dt.copy()
        dt_copy["posterior"] = xr.DataTree(post)
        return dt_copy

    #################################################################
    ###############      Model Comparison      ######################
    #################################################################

    def print_model_summaries(
        self,
        core_vars_only: bool = True,
        var_names: list[str] | None = None,
        use_rescaled: bool = True,
    ) -> pd.DataFrame:
        '''Print and return MCMC diagnostic summaries for each loaded model.'''
        dts = self.dts_rescaled_ if use_rescaled else self.dts_
        if not dts:
            raise ValueError("No DataTrees available to summarize.")

        rows = []
        for model_name, dt in dts.items():
            post = dt["posterior"].to_dataset()
            n_chains = int(post.sizes["chain"])
            n_draws = int(post.sizes["draw"])
            n_samples = n_chains * n_draws

            if var_names is not None:
                selected_vars = [v for v in var_names if v in post.data_vars]
            elif core_vars_only:
                selected_vars = [v for v in ("w", "mu", "sigma") if v in post.data_vars]
            else:
                selected_vars = list(post.data_vars)

            summary = azs.summary(
                post,
                var_names=selected_vars,
                kind="diagnostics",
            )

            # Drop NaNs (e.g. constant diagonal elements in L_corr)
            rhat = summary["r_hat"].dropna()
            ess_bulk = summary["ess_bulk"].dropna()
            ess_tail = summary["ess_tail"].dropna()

            row = {
                "model": model_name,
                "chains": n_chains,
                "draws_per_chain": n_draws,
                "total_samples": n_samples,
                "rhat_min": rhat.min(),
                "rhat_max": rhat.max(),
                "rhat_max_param": rhat.idxmax(),
                "ess_bulk_min": ess_bulk.min(),
                "ess_bulk_max": ess_bulk.max(),
                "ess_tail_min": ess_tail.min(),
                "ess_tail_max": ess_tail.max(),
                "divergences": int(dt.sample_stats['diverging'].sum()),
            }
            rows.append(row)

        return pd.DataFrame(rows).set_index("model")

    def pair_plot_mu(self, comp_num: str = 'k_1', feature: str = 'pl_orbper'):
        azp.plot_pair(
            self.dts_rescaled_[comp_num]['posterior'].sel(feature=feature),
            var_names=['mu'],
            visuals={"contourf": True,
                    "contour": {"color":"black"},
                    "scatter":False,
                    },
            backend='matplotlib'
        )
        plt.show()

    def plot_autocorr(self, comp_num: str = 'k_1', var_name: list[str] = ['mu'], feature: str | None = None):
        dt = self.dts_rescaled_[comp_num]['posterior'].sel(feature=feature) if feature != None else self.dts_rescaled_[comp_num]['posterior']
        az.plot_autocorr(
            self.dts_rescaled_[comp_num]['posterior'],
            var_names=var_name,
            col_wrap=int(len(self.labels_)),
            figure_kwargs={"layout": "constrained", "figsize": (18, 10)},
        )
        plt.show()

    def compare(self, visuals: dict[str, str] | None = None):
        cmp_df = azs.compare(self.loos_)
        self.cmp_df = cmp_df

        pc = az.plot_compare(
            cmp_df,
            rotated=True,
            relative_scale=True,
            visuals=visuals,
            figure_kwargs={"layout": "constrained", "figsize": (6, 4)},
            # visuals={**kwargs},
        )
        plt.show()
        return cmp_df, pc


    ########################################################################
    ##############              Corner Plots              ##################
    ########################################################################


    def corner_by_feature(self, var_name: str = 'sigma', component: int = 0, path: str | Path = './plots/'):
        comp_labeller = az.labels.MapLabeller(
        var_name_map={
            'sigma': r'$\sigma$',
            'mu': r'$\mu$',
            'w': r'$\pi$'
            },
        coord_map={
            'feature': {
                "pl_orbper": r'$P$ [$d$]',
                "pl_rade": r'$R$ [$R_\oplus$]',
                "pl_masse": r'$M$ [$M_\oplus$]',
                "st_teff": r'$T_\text{eff}$ [$\text{K}$]',
                "st_rad": r'$R_\star$ [$R_\odot$]',
                "st_mass": r'$M_\star$ [$M_\odot$]',
                "st_met": r'$[\text{Fe}/\text{H}]$ [$\text{dex}$]',
                },
        }
        )
        
        posterior_sub = self.dts_rescaled_["k_4"]["posterior"].sel(components=component)

        pc = azp.plot_pair(
            posterior_sub,
            var_names=[var_name],
            labeller=comp_labeller,
            visuals={
                "contourf": False,
                "contour": {"color": "black", "lw": 1},
                "scatter": {
                    "s": 3,
                    "alpha": 0.2,
                    "color": colorlist[0],
                    "label": "MCMC",
                    "rasterized": True,
                },
                "credible_interval": True,
            },
            backend="matplotlib",
            figure_kwargs={
                # Removed layout="constrained" so subplots_adjust(wspace=0, hspace=0) works
                "figsize": (10, 6),
            },
        )

        axes = pc.viz["plot"].values
        n_rows, n_cols = axes.shape

        for i in range(n_rows):
            # 1. Handle the diagonal (marginal) plots
            ax_diag = axes[i, i]
            if ax_diag is not None:
                # Keep ticks/numbers on the right side, but put the y-label on the left
                ax_diag.yaxis.tick_right()
                ax_diag.yaxis.set_label_position("left")
                ax_diag.tick_params(axis="y", left=False, labelleft=False, right=True, labelright=True)
                ax_diag.autoscale(axis="y")

            # 2. Share y-axis ONLY among the joint (off-diagonal) plots in the same row
            joint_axes = [axes[i, j] for j in range(i) if axes[i, j] is not None]
            if len(joint_axes) > 1:
                ref_ax = joint_axes[0]
                for ax in joint_axes[1:]:
                    ax.sharey(ref_ax)
                    ax.tick_params(axis="y", labelleft=False)

        fig = axes[0, 0].get_figure()

        # Remove all spacing between subplots
        fig.subplots_adjust(wspace=.2, hspace=.2)

        # bbox_inches="tight" prevents labels at the edges from getting clipped
        save_path = join(path, f"corner_{var_name}_comp_{component}.pdf")
        fig.savefig(save_path, format="pdf", bbox_inches="tight")