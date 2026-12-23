import matplotlib.pyplot as plt
import seaborn as sns
from config import colorlist
import numpy as np
from matplotlib.ticker import MultipleLocator


# plot of correlations
def plot_cor(df, path = 'correlation_all_features'):
    path = "plots/" + path

    df_corr = df.rename(columns = short)

    fig, axes = plt.subplots(1, 2, figsize=(20, 7), dpi=300)
    sns.heatmap(
        df_corr.corr(method='pearson'),
        vmin = -1,
        vmax = 1,
        cmap = 'RdBu_r',
        fmt= '.2f',
        annot=True,
        ax = axes[0]
    )
    axes[0].set_title('Pearson correlation', size = 20)

    sns.heatmap(
        df_corr.corr(method='spearman'),
        vmin = -1,
        vmax = 1,
        cmap = 'RdBu_r',
        fmt= '.2f',
        annot=True,
        ax = axes[1]
    )
    axes[1].set_title('Spearman correlation', size = 20)

    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight')
    plt.close(fig)

# plot eccentricity (hardcoded)
def plot_eccen(df, path = 'eccentricity'):
    path = "plots/" + path
    fig, ax = plt.subplots(figsize = (10,5), dpi = 300)
    plt.hist(df['pl_orbeccen'], bins = 50)
    plt.xlabel('Eccentricity', size = 15)
    plt.ylabel('Counts', size = 15)
    plt.yticks(fontsize = 15)
    plt.xticks(fontsize = 15)
    plt.savefig(path, bbox_inches='tight')
    plt.close(fig)

# plot aic bic 
def plot_aic_bic(df, path = 'AIC_BIC'):
    path = "plots/" + path
    colors = {
        'spherical' : colorlist[0],
        'tied' : colorlist[1],
        'diag' : colorlist[2],
        'full' : colorlist[3]
    }

    fig, ax = plt.subplots(figsize=(12, 6), dpi = 300)

    for covariance_type, group in df.groupby('covariance_types'):
        group = group.sort_values('n_components')
        if covariance_type == 'full':
            ax.errorbar(group['n_components'], group['BIC_mean'], yerr=group['BIC_std'],
                color=colorlist[0], linestyle='--', marker='o', capsize=3, label=f'BIC')# {covariance_type}')
            ax.errorbar(group['n_components'], group['AIC_mean'], yerr=group['AIC_std'],
                        color= colorlist[1], linestyle='--', marker='o', capsize=3, label=f'AIC')# {covariance_type}')

    # colors[covariance_type]

    ax.xaxis.set_major_locator(MultipleLocator(2)) 
    plt.xlabel('Number of components K', fontsize = 15)
    plt.ylabel('Test score', fontsize = 15)

    plt.yticks(fontsize = 15)
    plt.xticks(fontsize = 15)

    #ax.legend(ncols=len(covariance_type), bbox_to_anchor=(0.5, 1),
    #            loc='lower center', fontsize=15)
    ax.legend(fontsize = 15)

    ax.grid(True)
    plt.savefig(path, bbox_inches='tight')
    plt.close(fig)


# plot stability (ari)
def plot_stability(df, path = 'stability'):
    df_ari = df.copy()
    path = "plots/" + path
    i = 0
    fig, ax = plt.subplots(figsize = (10,5), dpi = 300)
    for mode, df_ari in df_ari.groupby('mode'):
        plt.errorbar(df_ari['n_components'], df_ari['ari_ref_mean'], df_ari['ari_ref_std'], marker = 'o', capsize=3, label= mode, alpha = 0.8, color = colorlist[i+3])
        i += 1

    plt.xlabel('Number of components K', size = 15)
    plt.ylabel('Adjusted Rand index', size = 15)
    plt.xticks(size = 15)
    plt.yticks(size = 15)
    plt.grid(True)
    plt.legend()
    plt.savefig(path, bbox_inches='tight')
    plt.close(fig)


# plot TSNE
def plot_tsne(df, pred, path = 'TSNE'):
    path = "plots/" + path      
    fig, ax = plt.subplots(figsize=(12, 7), dpi=300)

    sns.scatterplot(
        data=df,
        x='tsne_1',
        y='tsne_2',
        style='true_label',                  
        hue=pred,      
        palette=colorlist,
        s=60,
        alpha=0.7,
        ax=ax
    )

    ax.set_xlabel(r't-SNE component 1', size = 15)
    ax.set_ylabel(r't-SNE component 2', size = 15)

    handles, labels = ax.get_legend_handles_labels()
    rename = {pred: 'Prediction', 'true_label': 'Reference label'}
    labels = [rename.get(l, l) for l in labels]

    ax.legend(
        handles, labels,
        bbox_to_anchor=(1.05, 1),
        loc='upper left',
        title='',
        fontsize = 15
    )

    plt.xticks(size=15)
    plt.yticks(size=15)

    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight')
    plt.close(fig)


# labels for plots
FEATURE_LABELS = {
    'pl_orbper':  'Orbital period [d]',
    'pl_rade':    r'Planet radius [$\text{R}_\oplus$]',
    'pl_masse':   r'Planet mass [$\text{M}_\oplus$]',
    'pl_orbsmax': 'Semi-major axis [AU]',
    'pl_eqt':     'Equilibrium temperature [K]',
    'pl_orbeccen':'Eccentricity',
    'st_teff':    'Stellar effective temperature [K]',
    'st_rad':     r'Stellar radius [$\text{R}_\odot$]',
    'st_mass':    r'Stellar mass [$\text{M}_\odot$]',
    'st_met':     'Stellar metallicity [dex]',
}

def label(f):
    return FEATURE_LABELS.get(f, f)

LABELS = {
    'pl_orbper':   'P',
    'pl_orbsmax':  'a',
    'pl_rade':     'r',
    'pl_masse':    'm',
    'pl_orbeccen': 'e',
    'pl_eqt':      r'$T_{\rm eq}$',
    'st_teff':     r'$T_{\rm eff}$',
    'st_rad':      r'$R_\star$',
    'st_mass':     r'$M_\star$',
    'st_met':      '[Fe/H]'
}

def short(name):
    return LABELS.get(name.removesuffix('_scaled'), name)


# plot feature-feature labels
def plot_feature_comparison(df, features, pred, path = 'feature_comparison'):
    path = "plots/" + path

    for x in features:
        for y in features:
            fig, ax = plt.subplots(figsize=(12, 7), dpi=300)
            sns.scatterplot(
                data=df,
                x=x,
                y=y,
                style='true_label',                   # Color = true label
                hue=pred,       # Marker = GMM cluster
                palette=colorlist,
                s=60,
                alpha=0.7,
                ax=ax
            )


            ax.set_xlabel(label(x), size=15)
            ax.set_ylabel(label(y), size=15)

            if x != 'st_met':
                ax.set_xscale('log')
            if y != 'st_met':
                ax.set_yscale('log')

            plt.xticks(size=15)
            plt.yticks(size=15)

            handles, labels = ax.get_legend_handles_labels()
            rename = {pred: 'Prediction', 'true_label': 'Reference label'}
            labels = [rename.get(l, l) for l in labels]

            ax.legend(
                handles, labels,
                bbox_to_anchor=(1.05, 1),
                loc='upper left',
                title='',
                fontsize = 15
            )

            individual_path = path +'_' + x + '_' + y
            plt.tight_layout()
            plt.savefig(individual_path, bbox_inches='tight')
            plt.close(fig)


# plot membership confidence
def plot_membership_confidence(df, n_components, path='membership_confidence'):
    path = "plots/" + path
    bins = np.linspace(1 / n_components, 1, 30)   
    panels = [('predictions', 'max_prob', 'Full model'),
              ('cluster_marg', 'max_prob_marg', 'Marginalized')]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300, sharey=True)
    for ax, (cl, pr, title) in zip(axes, panels):
        groups = [df.loc[df[cl] == c, pr] for c in range(n_components)]
        ax.hist(groups, bins=bins, stacked=True,
                color=colorlist[:n_components],
                label=[f'Cluster {c}' for c in range(n_components)])
        #ax.axvline(0.9, color='k', linestyle='--', linewidth=1)
        ax.set_title(title, size=15)
        ax.set_xlabel('Max membership probability', size=15)
    axes[0].set_ylabel('Counts', size=15)
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight')
    plt.close(fig)

# plot label agreements
def plot_label_agreement(df_agree, path='label_agreement'):
    path = "plots/" + path
    metrics = ['ARI', 'NMI', 'homogeneity', 'completeness']
    rows = {'Full model': df_agree.iloc[0], 'Marginalised': df_agree.iloc[1]}

    x = np.arange(len(metrics))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    for i, (name, r) in enumerate(rows.items()):
        vals = r[metrics].astype(float).values
        bars = ax.bar(x + (i - 0.5) * w, vals, w, label=name, color=colorlist[i])
        ax.bar_label(bars, fmt='%.2f', fontsize=12, padding=2)

    ax.set_xticks(x, ['ARI', 'NMI', 'Homogeneity', 'Completeness'], fontsize=14)
    ax.set_ylim(0, 1)
    ax.set_ylabel('Agreement with true labels', fontsize=14)
    ax.tick_params(axis='y', labelsize=12)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(fontsize=13, frameon=False, loc='upper left')
    plt.savefig(path, bbox_inches='tight')
    plt.close(fig)


# plot anova/ftest oneway
def plot_ftest(df, path='ftest'):
    path = "plots/" + path 
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    ax.bar([short(f) for f in df['feature']], df['F_stat'], color=colorlist[0])
    ax.set_ylabel("Welch's F-statistic", size=15)
    ax.tick_params(labelsize=15)
    plt.savefig(path, bbox_inches='tight')
    plt.close(fig)