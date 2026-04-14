"""
Jan Albrecht
jan.albrecht@uni-potsdam.de
September 2025
"""


import numpy as np
import os.path
import matplotlib.pyplot as plt
import seaborn as sns

import tools.misc_tools as mt
import tools.plot_tools as pt
import tools.model_handler as mh
import tools.EM_algo as EM
import tools.loglh_machinery as llm
import tools.pdf as pdf
import tools.plot_tools as pt

from plot_asymp_norm_MHat_ga3 import mdsampling_from_args, load_samples
from plot_EM_MHat_ga3 import parse_args_nt_single
from EM_MHat_ga3 import my_parser


def plot_me_single_old(axs, theta_diff, std, v, color, linestyle, alpha, label):
    for i in range(3):
        j = 2 * i
        theta_diff_para = theta_diff[j:j+2]
        # Hessian from likelihood
        para_columns = ~np.all(v[j:j + 2] == 0, axis=0)
        R = v[j:j + 2, para_columns]
        w = std[para_columns]
        ellipse = mt.ellipse(w, R, theta_diff_para, 100)

        axs[i].plot(*ellipse, color=color, linestyle=linestyle, alpha=alpha,
                    marker='', label=label)


def plot_me_N_old(axs, results_dict_N, theta_true, N,
              color, linestyle, alpha):
    i = 0
    for seed_dict in results_dict_N.values():
        if i==0:
            label = 'N = {}'.format(N)
        else:
            label = None
        theta_diff = seed_dict['theta'] - theta_true
        plot_me_single_old(axs, theta_diff, seed_dict['std'], seed_dict['v'], color, linestyle,
                       alpha, label)
        i+=1


def plot_me_old(results_dict, theta_true, colors, linestyles, tex_names, alpha):
    """
    Create scatter plot including Fisher Info and sample mean.
    """
    fig, axs = plt.subplots(ncols=3, figsize=(10, 2.8), tight_layout=True)

    for i, N in enumerate(results_dict.keys()):
        results_dict_N = results_dict[N]
        plot_me_N_old(axs, results_dict_N, theta_true, N,
                  colors[i], linestyles[i], alpha)

    for i, ax in enumerate(axs):
        j = 2 * i
        ax.plot(0,0, marker='x', color='black')
        ax.set_xlabel(r"$\alpha$")
        ax.set_title("${}$-heterogeneity".format(tex_names[i]))

    axs[0].set_ylabel(r"$\beta$")
    axs[0].legend(ncol=1, loc=0)


    return fig

def plot_me(i, results_dict, theta_true, colors, linestyles, tex_names, alpha):
    fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(4.2, 2.5),
                            tight_layout=True)
    ax_pdf= axs[1]
    ax_ps= axs[0]

    j = 2 * i

    al_true = theta_true[j]
    bet_true = theta_true[j+1]

    zs = np.linspace(
        0, al_true / bet_true + 2 * (al_true / bet_true**2), 200)

    for n, nt in enumerate(results_dict.keys()):
        theta = results_dict[nt]['theta']
        std = results_dict[nt]['std']
        v = results_dict[nt]['v']
        al_i = theta[j]
        bet_i = theta[j+1]
        # get ellise
        para_columns = ~np.all(v[j:j + 2] == 0, axis=0)
        R = v[j:j + 2, para_columns]
        w = std[para_columns]
        ellipse_coarse = mt.ellipse(w, R, [al_i, bet_i], 10)
        ellipse_fine = mt.ellipse(w, R, [al_i, bet_i], 100)
        #ax_pdf.plot(zs, pdf.gamma(zs, theta[j:j+2]),
        #            color=colors[n], linestyle=linestyles[n], zorder=100)
        for albet in ellipse_coarse.T:
            ax_pdf.plot(zs, pdf.gamma(zs, albet), color=colors[n], alpha=alpha)
        ax_ps.plot(*ellipse_fine, color=colors[n], linestyle=linestyles[n],
                   label='$M^n={}$'.format(nt-1))
        ax_ps.plot(al_i, bet_i, color=colors[n], marker='o')

    ax_pdf.plot(zs, pdf.gamma(zs, [al_true, bet_true]), color='black',
                zorder=101)
    ax_ps.plot(al_true, bet_true, marker='x', color='black',
               linestyle=' ', label='$\\boldsymbol{{\\theta^*_{{\\gamma}}}}$')
    ax_pdf.set_ylabel('PDF')
    ax_pdf.set_xlabel('${}$'.format(tex_names[i]))
    ax_ps.set_xlabel('$\\alpha_{{ {} }}$'.format(tex_names[i]))
    ax_ps.set_ylabel('$\\beta_{{ {} }}$'.format(tex_names[i]))
    ax_ps.legend()

    ax_pdf.set_xlim([0, np.max(zs)])
    ylims = ax_pdf.get_ylim()
    ax_pdf.set_ylim([0, ylims[1]])
    xlims = ax_ps.get_xlim()
    #ax_ps.set_xlim([xlims[0]-1.5, xlims[1]])

    return fig



def parse_args_N_dep():
    """

    :return:
    """
    parser = my_parser()

    msg = "Number of realizations to compute. Default: 20."
    parser.add_argument("-nr", "--num_real", help=msg, default=20,
                        type=int)

    msg = "Number of trajectories. Default: 20."
    parser.add_argument("-Ns", "--Ns", nargs='+', help=msg,
                        default=[50, 100, 200], type=int)

    return parser.parse_args()


def old_main():
    args = parse_args_N_dep()
    args_dict = vars(args)
    del args_dict['N']
    del args_dict['jitit']
    del args_dict['sm']
    del args_dict['target_dir']
    del args_dict['seed']
    Ns = args.Ns
    theta_true = np.array([
        args.alg_true,
        args.betg_true,
        args.alvr_true,
        args.betvr_true,
        args.alD_true,
        args.betD_true
    ])
    print(mt.pretty_dict(args_dict))

    script_name = 'EM_MHat_ga3'
    # where to search for data
    target_dir_samples = os.path.join('..', 'data', 'EM_MHat_ga3',
                                      str(args.type_llh), 'samples')
    # where to save the plots
    resultsdir = os.path.join('..', 'results',
                              'plot_uncertainty_MHat_ga3_cluster',
                              str(args.type_llh), 'N_dep')
    os.makedirs(resultsdir, exist_ok=True)

    # setup model
    model = mh.Model()
    if args.type_llh == 'trGau':
        model.set_mot_model(3, llm.llh_MHat_trGau_core, 'intMHat_trGau')
    else:
        raise ValueError("Unknown type_llh")
    model.set_heterogeneity_by_name('ga3')
    model.Estep_IS = EM.Estep_IS_gamma3
    model.hm.Mstep = EM.Mstep_gamma3

    # load seed values from file
    with open('entropies.dat', 'r') as f:
        seeds_str = f.readlines()
    seeds = [int(i) for i in seeds_str[:args.num_real]]

    results_dict = {}
    reg_func_params = {'reg_exp': args_dict['reg_exp'],
                       'reg_shift': args_dict['reg_shift'],
                       'reg_fac': args_dict['reg_fac']}
    for N in Ns:
        print('calculating results for N={}'.format(N))
        results_dict[N] = {}
        results_dict_N = results_dict[N]
        # load samples and calculate estimate with uncertainty
        check_dict = args_dict.copy()
        del check_dict['Ns']
        check_dict['N'] = N
        for i, seed in enumerate(seeds):
            print('\tsearching samples for {} of {} seeds'.format(i + 1,
                                                                len(seeds)))
            check_dict['seed'] = seed
            metadata = mdsampling_from_args(check_dict)
            print('\t\tloading...')
            flag, samples = load_samples(target_dir_samples, metadata)
            if flag == 1:
                print('samples not found for seed {}.'.format(seed))
                return
            theta_ini = np.ones(6, dtype=float)
            print('\tcalculate...')
            thetas, weights = EM.EM_IS_core(
                theta_ini, samples, model, reg_func_params,
                args_dict['epsilon'])
            H = EM.Hessian_IS_log_gamma3(N, samples, weights,
                                         model.hm, thetas[-1])
            w, v = np.linalg.eigh(H)
            std = 1 / np.sqrt(-w)
            results_dict_N[seed] = {
                'theta' : thetas[-1],
                'std' : std,
                'v' : v
            }
    colors = ['xkcd:sky blue', 'xkcd:kelly green', 'xkcd:indigo']
    linestyles = ['-', '--', ':']
    tex_names = ['\\gamma', 'v_r', 'D']
    fig = plot_me(results_dict, theta_true, colors, linestyles, tex_names,
                      alpha=0.7)

    plt.show()

def main():
    args = parse_args_nt_single()
    args_dict = vars(args)
    # remove keys that are only relevant for EM_MHat_ga3.py
    del args_dict['nt']
    del args_dict['jitit']
    del args_dict['sm']
    del args_dict['target_dir']
    del args_dict['seed']
    nts = args.nts_single
    theta_true = np.array([
        args.alg_true,
        args.betg_true,
        args.alvr_true,
        args.betvr_true,
        args.alD_true,
        args.betD_true
    ])
    print(mt.pretty_dict(args_dict))

    script_name = 'EM_MHat_ga3'
    # where to search for data
    target_dir_samples = os.path.join('..', 'data', 'EM_MHat_ga3',
                                      str(args.type_llh), 'samples')
    # where to save the plots
    resultsdir = os.path.join('..', 'results',
                              'plot_uncertainty_MHat_ga3_cluster',
                              str(args.type_llh), 'nt_dep')
    os.makedirs(resultsdir, exist_ok=True)

    # setup model
    model = mh.Model()
    if args.type_llh == 'trGau':
        model.set_mot_model(3, llm.llh_MHat_trGau_core, 'intMHat_trGau')
    else:
        raise ValueError("Unknown type_llh")
    model.set_heterogeneity_by_name('ga3')
    model.Estep_IS = EM.Estep_IS_gamma3
    model.hm.Mstep = EM.Mstep_gamma3

    # load seed values from file
    with open('entropies.dat', 'r') as f:
        seeds_str = f.readlines()
    seeds = [int(i) for i in seeds_str]
    seed = seeds[args.seed_nr]

    results_dict = {}
    reg_func_params = {'reg_exp': args_dict['reg_exp'],
                       'reg_shift': args_dict['reg_shift'],
                       'reg_fac': args_dict['reg_fac']}

    for nt in nts:
        print('calculating results for nt={}'.format(nt))
        # load samples and calculate estimate with uncertainty
        check_dict = args_dict.copy()
        del check_dict['nts_single']
        check_dict['nt'] = nt

        check_dict['seed'] = seed
        metadata = mdsampling_from_args(check_dict)
        print('\t\tloading...')
        flag, samples = load_samples(target_dir_samples, metadata)
        if flag == 1:
            print('samples not found for seed {}.'.format(seed))
            return
        theta_ini = np.ones(6, dtype=float)
        print('\tcalculate...')
        thetas, weights = EM.EM_IS_core(
            theta_ini, samples, model, reg_func_params,
            args_dict['epsilon'])
        H = EM.Hessian_IS_log_gamma3(args_dict['N'], samples, weights,
                                     model.hm, thetas[-1])
        w, v = np.linalg.eigh(H)
        std = 1 / np.sqrt(-w)
        results_dict[nt] = {
            'theta': thetas[-1],
            'std': std,
            'v': v
        }


    #colors = ['xkcd:sky blue', 'xkcd:kelly green', 'xkcd:indigo']
    colors = sns.color_palette('colorblind', len(nts))
    linestyles = [':', '--', '-', '-']
    tex_names = ['\\gamma', 'v_r', 'D']
    alpha=0.3

    args_string = \
        ("seednr{}dim{}nts{}N{}dt{:.3f}eps{}ns{}" +
         "ag{:.2f}bg{:.2f}av{:.2f}bv{:.2f}aD{:.2f}bD{:.2f}ty{}").format(
            args.seed_nr,
            2, mt.convert(args.nts_single, '-'), args.N, args.dt,
            args.epsilon, args.ns,
            args.alg_true, args.betg_true,
            args.alvr_true, args.betvr_true,
            args.alD_true, args.betD_true,
            str(args.type_llh))
    base = 'nt_uncert_' + args_string
    names = ['gam', 'vr', 'D']
    for i in range(len(tex_names)):
        fig = plot_me(i, results_dict, theta_true, colors, linestyles, tex_names, alpha)
        pt.save_fig(fig, resultsdir, base + '_{}'.format(names[i]), args_dict)
        plt.show()

if __name__ == '__main__':
    SMALLER_SIZE = 8
    SMALL_SIZE = 9
    MEDIUM_SIZE = 11
    plt.rc('axes', titlesize=MEDIUM_SIZE)  # fontsize of the axes title
    plt.rc('axes', labelsize=MEDIUM_SIZE)  # fontsize of the x and y labels
    plt.rc('xtick', labelsize=SMALL_SIZE)  # fontsize of the tick labels
    plt.rc('ytick', labelsize=SMALL_SIZE)  # fontsize of the tick labels
    plt.rc('legend', fontsize=SMALLER_SIZE)  # legend fontsize
    plt.rc('figure', titlesize=MEDIUM_SIZE)  # fontsize of the figure title
    plt.rc('text', usetex=True)
    plt.rc('text.latex', preamble=r'\usepackage{amsmath}')
    main()