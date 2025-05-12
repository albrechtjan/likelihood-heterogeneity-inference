"""Tools needed for plotting.

May 2025
Jan Albrecht
jan.albrecht@uni-potsdam.de
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
import seaborn as sns

import tools.misc_tools as mt
import tools.pdf as pdf


def plot_kldiv(xs, kl_arrs_llh, kl_arrs_2s, tex_names, xlabel):
    """Plot
    xs: array of floats. Quantity on x axis. Will be plotted logarithmically.
    kl_arrs_llh: num_para x num_x x num_real array of floats. KL divergences
        based on likelihood approach.
    kl_arrs_2s: num_para x num_x x num_real array of floats. KL divergences
        based on two-step approach.
    tex_names: list of strings. Names of parameters to plot.

    """
    assert np.all(np.shape(kl_arrs_llh) == np.shape(kl_arrs_2s))
    num_param, num_x, num_real = np.shape(kl_arrs_2s)
    assert num_param == len(tex_names)
    figsize_y = num_param * 2.3 + 0.1
    fig, axs = plt.subplots(ncols=num_param, figsize=(figsize_y, 2),
                            tight_layout=True, sharey='row', squeeze=False)
    axs = axs[0]

    s = 15
    alpha = 0.7
    # iterate over parameters and plot average
    for i in range(len(kl_arrs_llh)):
        axs[i].plot(np.log10(xs), np.mean(kl_arrs_llh[i], axis=1),
                    c='#40908e', label="from full likelihood")
        axs[i].plot(np.log10(xs), np.mean(kl_arrs_2s[i], axis=1),
                    c='#e13342', linestyle=(0, (0.7, 1.2, 2.1, 1.2)),
                    label="from $\\{\\hat{\\boldsymbol{\\eta}}^n\\}$")
        # iterate over nts and plot realizations
        for j, x in enumerate(xs):
            axs[i].scatter(np.ones(num_real) * np.log10(x),
                           kl_arrs_llh[i][j],
                           c='#7dba91', zorder=-1, s=s, marker='x',
                           alpha=alpha)
            axs[i].scatter(np.ones(num_real) * np.log10(x),
                           kl_arrs_2s[i][j],
                           c='#f37651', zorder=-1, s=s, marker='+',
                           alpha=alpha)

        axs[i].set_xlabel("$\\mathrm{{log}}_{{10}}\\, {}$".format(xlabel))

        if i == 0:
            axs[i].set_ylabel("$D_{{\\mathrm{{KL}}}}" +
                              "(\\Gamma("
                              "\\hat{{\\boldsymbol{{\\theta}}}}"
                              "_{{\\boldsymbol{{\\eta}}}})|"
                              "\\Gamma(\\hat{{\\boldsymbol{{\\theta}}}}))"
                              "$")
        if i == 2:
            axs[i].legend(loc=0)
        axs[i].set_yscale('log')
        axs[i].set_ylim([1E-5, 10])
        axs[i].set_title("${}$-heterogeneity".format(tex_names[i]))

    return fig

def plot_kldiv_single_frame(kl_arrs, tex_names, xlabel):
    """Plot
    xs: array of floats. Quantity on x axis. Will be plotted logarithmically.
    kl_arrs_llh: num_para x num_x x num_real array of floats. KL divergences
        based on likelihood approach.
    kl_arrs_2s: num_para x num_x x num_real array of floats. KL divergences
        based on two-step approach.
    tex_names: list of strings. Names of parameters to plot.

    """
    num_param, num_x, num_real = np.shape(kl_arrs)
    assert num_param == len(tex_names)
    figsize_y = num_param * 2.3 + 0.1
    fig, axs = plt.subplots(ncols=3, figsize=(figsize_y, 2),
                            tight_layout=True, sharey='row')

    s = 15
    alpha = 0.7
    # iterate over parameters and plot average
    for i in range(len(kl_arrs)):

        axs[i].set_xlabel("$\\mathrm{{log}}_{{10}}\\, {}$".format(xlabel))

        if i == 0:
            axs[i].set_ylabel("$D_{{\\mathrm{{KL}}}}" +
                              "(\\Gamma("
                              "\\hat{{\\boldsymbol{{\\theta}}}}"
                              "_{{\\boldsymbol{{\\eta}}}})|"
                              "\\Gamma(\\hat{{\\boldsymbol{{\\theta}}}}))"
                              "$")

        axs[i].set_yscale('log')
        axs[i].set_ylim([1E-5, 10])
        axs[i].set_title("${}$-heterogeneity".format(tex_names[i]))

    return fig

def plot_kldiv_single_addarrs(fig, xs, kl_arrs, label,
                              color1='#40908e', color2='#7dba91'):

    axs = fig.axes
    num_param, num_x, num_real = np.shape(kl_arrs)
    s = 15
    alpha = 0.7
    # iterate over parameters and plot average
    for i in range(len(kl_arrs)):
        axs[i].plot(np.log10(xs), np.mean(kl_arrs[i], axis=1),
                    c=color1, label=label)

        # iterate over nts and plot realizations
        for j, x in enumerate(xs):
            axs[i].scatter(np.ones(num_real) * np.log10(x),
                           kl_arrs[i][j],
                           c=color2, zorder=-1, s=s, marker='x',
                           alpha=alpha)



def plot_hist_pdf(xs, theta_llh, theta_2s, tex_names, para_true, theta_ft,
                  xlabel, bins=30):
    """
    dts: array of floats. dt values

    """
    pal = sns.color_palette('crest')
    colors_fL = pal.as_hex()
    colors_fL.reverse()
    pal = sns.color_palette('rocket')
    colors_MLE = pal.as_hex()
    #colors_MLE.reverse()

    color_hist = 'powderblue'
    figs = []


    for ind, name in enumerate(tex_names):
        ind_eff = 2 * ind
        fig = plt.figure(figsize=(2.5, 2.), tight_layout=True)
        ax = fig.add_subplot(111)

        para_true_ind = para_true[:, ind]
        ax.hist(para_true_ind, density=True, bins=bins, color=color_hist)
        theta_fL_pi = theta_llh[:, ind_eff:ind_eff + 2]
        theta_MLE_pi = theta_2s[:, ind_eff:ind_eff + 2]

        z_max = 1.1 * np.max(para_true_ind)
        zs = np.linspace(0, z_max, 500)
        axs_llh = []
        axs_2s = []
        for time_ind, nt in enumerate(xs):
            p_llh, = ax.plot(zs, pdf.gamma(zs, theta_fL_pi[time_ind]),
                           color=colors_fL[2 * time_ind + 1])
            p_2s, = ax.plot(zs, pdf.gamma(zs, theta_MLE_pi[time_ind]),
                             color=colors_MLE[2 * time_ind + 1],
                             linestyle=(0, (0.7, 1.2, 2.1, 1.2)))
            axs_llh.append(p_llh)
            axs_2s.append(p_2s)
        p_eta, = ax.plot(zs, pdf.gamma(zs, theta_ft[ind_eff: ind_eff + 2]),
                color='black', linestyle=':')
        ax.set_ylabel('PDF')
        ax.set_xlabel('${}$'.format(tex_names[ind]))
        ax.set_ylim([0, 0.35])
        artists = [(axs_llh[k], axs_2s[k]) for k in range(3)]
        labels = ['${}={}$'.format(xlabel, x) for x in xs]
        artists.append(p_eta)
        labels.append('$\\hat{{\\boldsymbol{{\\theta}}}}'
                      '_{{\\boldsymbol{{\\eta}}}}$')
        ax.legend(artists, labels,
                  handler_map={tuple: HandlerTuple(ndivide=None)},
                  handlelength=1.8, handletextpad=0.4)
        ax.set_title("${}$-heterogeneity".format(tex_names[ind]))

        figs.append(fig)

    return figs


def save_fig(fig, resultsdir, filename_base, args=None):
    """Saves a given figure as .pdf and .png. In addition, it saves a dict of
    arguments as a .txt file if arguments are given.

    """
    filepath_png = mt.secure_fp(os.path.join(resultsdir,
                                             filename_base + '.png'))
    filepath_pdf = os.path.splitext(filepath_png)[0] + '.pdf'
    fig.savefig(filepath_png)
    fig.savefig(filepath_pdf)

    if args is not None:
        filepath_txt = os.path.splitext(filepath_png)[0] + '.txt'
        with open(filepath_txt, 'w') as f:
            f.write(mt.pretty_dict(args))
    print("Saved to {}".format(filepath_png))