import matplotlib.pyplot as plt
import seaborn as sns
from config import colorlist

# plot of correlations
def plot_cor(df, path = 'correlation_all_features'):
    path = "plots/" + path
    fig, axes = plt.subplots(1, 2, figsize=(20, 7), dpi=300)
    sns.heatmap(
        df.corr(method='pearson'),
        vmin = -1,
        vmax = 1,
        cmap = 'RdBu_r',
        fmt= '.2f',
        annot=True,
        ax = axes[0]
    )
    axes[0].set_title('Pearson correlation', size = 20)

    sns.heatmap(
        df.corr(method='spearman'),
        vmin = -1,
        vmax = 1,
        cmap = 'RdBu_r',
        fmt= '.2f',
        annot=True,
        ax = axes[1]
    )
    axes[1].set_title('Spearman correlation', size = 20)

    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)

# plot eccentricity (hardcoded)
def plot_eccen(df, path = 'eccentricity'):
    path = "plots/" + path
    fig, ax = plt.subplots(figsize = (10,5), dpi = 300)
    plt.hist(df['pl_orbeccen'], bins = 50)
    plt.xlabel('Eccentricity')
    plt.ylabel('Counts')
    plt.savefig(path)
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

        ax.plot(group['n_components'],group['BIC'], color = colors[covariance_type], linestyle = '--', marker = 'o', label = f'BIC {covariance_type}')
        ax.plot(group['n_components'],group['AIC'], color = colors[covariance_type], linestyle = ':', marker = 'x', label = f'AIC {covariance_type}')

    plt.xlabel('Number of components', fontsize = 15)
    plt.ylabel('Test score', fontsize = 15)

    plt.yticks(fontsize = 15)
    plt.xticks(fontsize = 15)

    ax.legend(ncols=len(covariance_type), bbox_to_anchor=(0.5, 1),
                loc='lower center', fontsize=15)

    ax.grid(True)
    plt.savefig(path)
    plt.close(fig)


# plot stability (ari)
def plot_stability(df, path = 'stability'):
    df_ari = df.copy()
    path = "plots/" + path
    i = 0
    fig, ax = plt.subplots(figsize = (10,5), dpi = 300)
    for mode, df_ari in df_ari.groupby('mode'):
        plt.errorbar(df_ari['n_components'], df_ari['ari_ref_mean'], df_ari['ari_ref_std'], marker = 'o', capsize=3, label= mode, alpha = 0.5, color = colorlist[i])
        i += 1

    plt.xlabel('Number of components', size = 15)
    plt.ylabel('Adjusted Rand index', size = 15)
    plt.xticks(size = 15)
    plt.yticks(size = 15)
    plt.legend()
    plt.savefig(path)
    plt.close(fig)


# plot TSNE
def plot_tsne(df, pred, path = 'TSNE'):
    path = "plots/" + path      
    fig, ax = plt.subplots(figsize=(10, 7), dpi=300)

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

    ax.set_xlabel(r'TSNE component 1', size = 15)
    ax.set_ylabel(r'TNSE component 2', size = 15)

    ax.legend(
        bbox_to_anchor=(1.05, 1),
        loc='upper left',
        title='',
    )
    plt.xticks(size=15)
    plt.yticks(size=15)

    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)


# plot feature-feature labels
def plot_feature_comparison(df, features, pred, path = 'feature_comparison'):
    path = "plots/" + path
    for x in features:
        for y in features:
            fig, ax = plt.subplots(figsize=(10, 7), dpi=300)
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


            ax.set_xlabel(x, size = 15)
            ax.set_ylabel(y, size = 15)

            ax.legend(
                bbox_to_anchor=(1.05, 1),
                loc='upper left',
                title='',
            )
            plt.xticks(size=15)
            plt.yticks(size=15)

            individual_path = path +'_' + x + '_' + y
            plt.tight_layout()
            plt.savefig(individual_path)
            plt.close(fig)

