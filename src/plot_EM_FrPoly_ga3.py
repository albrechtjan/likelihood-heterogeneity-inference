"""Plot the results of the parameter sweep.
Plot KL divergence as a function of number of trajectories in dataset.

Jan Albrecht
jan.albrecht@uni-potsdam.de
"""

import sys
import numpy as np
import os.path
from deepdiff import DeepDiff
import pickle
import matplotlib.pyplot as plt
from EM_FrPoly_ga3 import my_parser

import tools.misc_tools as mt
import tools.plot_tools as pt

def parse_args_nt_dep():
    """
    Pass the command line arguments
    (use 'python3 EM_FrPoly_ga3.py --help' for a list of available
    arguments).
    """

    parser = my_parser()

    msg = "Number of realizations to compute. Default: 20."
    parser.add_argument("-nr", "--num_real", help=msg, default=20,
                        type=int)

    msg = "Number of points in time per trajectory. Default: 51"
    parser.add_argument("-nts", "--nts", nargs='+', help=msg,
                        default=[11, 21, 51, 101, 201, 501], type=int)


    return parser.parse_args()

def parse_args_nt_single():
    """
    Pass the command line arguments
    (use 'python3 EM_FrPoly_ga3.py --help' for a list of available
    arguments).
    """

    parser = my_parser()

    msg = "Number of the realization that is used. Default: 0."
    parser.add_argument("-sn", "--seed_nr", help=msg, default=0,
                        type=int)

    msg = "Number of points in time per trajectory. Default: 51"
    parser.add_argument("-nts_single", "--nts_single", nargs='+', help=msg,
                        default=[11, 51, 201], type=int)

    return parser.parse_args()


def parse_args_dt_dep():
    """
    Pass the command line arguments
    (use 'python3 EM_FrPoly_ga3.py --help' for a list of available
    arguments).
    """

    parser = my_parser()

    msg = "Number of realizations to compute. Default: 20."
    parser.add_argument("-nr", "--num_real", help=msg, default=20,
                        type=int)

    msg = "Number of points in time per trajectory. Default: 51"
    parser.add_argument("-dts", "--dts", nargs='+', help=msg,
                        default=[0.005, 0.01, 0.02, 0.05, 0.1], type=float)

    msg = "Recording time of trajectory. Default: 2"
    parser.add_argument("-T", "--T", help=msg, default=2.0, type=float)


    return parser.parse_args()


def parse_args_dt_single():
    """
    Pass the command line arguments
    (use 'python3 EM_FrPoly_ga3.py --help' for a list of available
    arguments).
    """

    parser = my_parser()

    msg = "Number of the realization that is used. Default: 0."
    parser.add_argument("-sn", "--seed_nr", help=msg, default=0,
                        type=int)

    msg = "Number of points in time per trajectory. Default: [0.1, 0.02, 0.005]"
    parser.add_argument("-dts_single", "--dts_single", nargs='+', help=msg,
                        default=[0.1, 0.02, 0.005], type=int)

    msg = "Recording time of trajectory. Default: 2"
    parser.add_argument("-T", "--T", help=msg, default=2.0, type=float)

    return parser.parse_args()

def plot_nt_dependence():
    args = parse_args_nt_dep()
    args_dict = vars(args)
    # remove keys that are only relevant for EM_FrPoly_ga3.py
    del args_dict['nt']
    del args_dict['jitit']
    del args_dict['sm']
    del args_dict['target_dir']
    del args_dict['seed']
    nts = args.nts
    print(mt.pretty_dict(args_dict))

    script_name = 'EM_FrPoly_ga3'
    # where to search for data
    targetdir = os.path.join('..', 'results', script_name,
                             str(args.type_llh))
    # where to save plots
    resultsdir = os.path.join('..', 'results',
                              'plot_EM_FrPoly_ga3_cluster',
                              str(args.type_llh), 'nt_dep')
    os.makedirs(resultsdir, exist_ok=True)

    # load seed values from file
    with open('entropies.dat', 'r') as f:
        seeds_str = f.readlines()
    seeds = [int(i) for i in seeds_str[:args.num_real]]

    # Create dict to collect results
    results_dict = {}
    for nt in nts:
        results_dict["nt{}".format(nt)] = []

    # Create reference to search for results
    check_dict = args_dict.copy()
    del check_dict['num_real']
    del check_dict['nts']

    # run through folder and collect results
    pickle_files = [fn for fn in os.listdir(targetdir) if fn.endswith('.pkl')]
    for nt in nts:
        check_dict['nt'] = nt
        collected_seeds = []
        for j in pickle_files:
            with open(os.path.join(targetdir, j), 'rb') as f:
                loaded_results = pickle.load(f)
                diff_dict = DeepDiff(loaded_results.args_dict, check_dict,
                                     exclude_paths=["root['jitit']",
                                                    "root['sm']",
                                                    "root['seed']",
                                                    "root['target_dir']"])
                #print(diff_dict)
                #sys.exit()
                loaded_seed = loaded_results.args_dict['seed']
                if (len(diff_dict) == 0 and
                        loaded_seed in seeds and
                        loaded_seed not in collected_seeds):
                    results_dict["nt{}".format(nt)].append(loaded_results)
                    collected_seeds.append(loaded_seed)

    for key in results_dict.keys():
        print(key, len(results_dict[key]))

    # create arrays
    kl_arrs_llh = np.zeros((3, len(args.nts), args.num_real))
    kl_arrs_2s = np.zeros((3, len(args.nts), args.num_real))

    # run through keys and extract values
    for i, nt in enumerate(args.nts):
        for k in range(args.num_real):
            albet_llh = results_dict["nt{}".format(nt)][k].theta_likelihood
            albet_2s = results_dict["nt{}".format(nt)][k].theta_twostep
            albet_bpg = results_dict["nt{}".format(nt)][k].theta_fromtrue
            for para_ind in range(3):
                para_ind_eff = 2 * para_ind
                # calculate D_KL(theta_bpg|theta_bay)
                kl_arrs_llh[para_ind, i, k] = (
                    mt.kldiv_gamma(albet_bpg[para_ind_eff:para_ind_eff + 2],
                                   albet_llh[para_ind_eff:para_ind_eff + 2]))
                kl_arrs_2s[para_ind, i, k] = (
                    mt.kldiv_gamma(albet_bpg[para_ind_eff:para_ind_eff + 2],
                                   albet_2s[para_ind_eff:para_ind_eff + 2]))


    # sweep over nts on x-axis
    tex_names = ['\\gamma', '\\kappa', 'D']
    Ms = np.array(args.nts) - 1

    args_string = \
        ("dim{}nts{}N{}dt{:.3f}eps{}ns{}" +
         "ag{:.2f}bg{:.2f}akap{:.2f}bkap{:.2f}aD{:.2f}bD{:.2f}ty{}").format(
            2, mt.convert(args.nts, '-'), args.N, args.dt,
            args.epsilon, args.ns,
            args.alg_true, args.betg_true,
            args.alkap_true, args.betkap_true,
            args.alD_true, args.betD_true,
            str(args.type_llh))
    base = 'nt_dep_' + args_string
    fig = pt.plot_kldiv(Ms, kl_arrs_llh, kl_arrs_2s,
                         tex_names, 'M^n')

    pt.save_fig(fig, resultsdir, base, args_dict)

    plt.show()

def plot_dt_dependence():
    args = parse_args_dt_dep()
    args_dict = vars(args)
    # remove keys that are only relevant for EM_FrPoly_ga3.py
    del args_dict['dt']
    del args_dict['nt']
    del args_dict['jitit']
    del args_dict['sm']
    del args_dict['target_dir']
    del args_dict['seed']
    dts = args.dts
    print(mt.pretty_dict(args_dict))

    script_name = 'EM_FrPoly_ga3'
    # where to search for data
    targetdir = os.path.join('..', 'results', script_name,
                             str(args.type_llh))
    # where to save plots
    resultsdir = os.path.join('..', 'results',
                              'plot_EM_FrPoly_ga3_cluster',
                              str(args.type_llh), 'dt_dep')
    os.makedirs(resultsdir, exist_ok=True)

    # load seed values from file
    with open('entropies.dat', 'r') as f:
        seeds_str = f.readlines()
    seeds = [int(i) for i in seeds_str[:args.num_real]]

    # Create dict to collect results
    results_dict = {}
    for dt in dts:
        results_dict["dt{}".format(dt)] = []

    # Create reference to search for results
    check_dict = args_dict.copy()
    del check_dict['num_real']
    del check_dict['dts']
    del check_dict['T']

    # run through folder and collect results
    pickle_files = [fn for fn in os.listdir(targetdir) if fn.endswith('.pkl')]
    for dt in dts:
        check_dict['dt'] = dt
        check_dict['nt'] = int(np.rint(args.T / dt)) + 1
        collected_seeds = []
        for j in pickle_files:
            with open(os.path.join(targetdir, j), 'rb') as f:
                loaded_results = pickle.load(f)
                diff_dict = DeepDiff(loaded_results.args_dict, check_dict,
                                     exclude_paths=["root['jitit']",
                                                    "root['sm']",
                                                    "root['seed']",
                                                    "root['target_dir']"])
                #print(diff_dict)
                #sys.exit()
                loaded_seed = loaded_results.args_dict['seed']
                if (len(diff_dict) == 0 and
                        loaded_seed in seeds and
                        loaded_seed not in collected_seeds):
                    results_dict["dt{}".format(dt)].append(loaded_results)
                    collected_seeds.append(loaded_seed)

    for key in results_dict.keys():
        print(key, len(results_dict[key]))

    # create arrays
    kl_arrs_llh = np.zeros((3, len(args.dts), args.num_real))
    kl_arrs_2s = np.zeros((3, len(args.dts), args.num_real))

    # run through keys and extract values
    for i, dt in enumerate(args.dts):
        for k in range(args.num_real):
            albet_llh = results_dict["dt{}".format(dt)][k].theta_likelihood
            albet_2s = results_dict["dt{}".format(dt)][k].theta_twostep
            albet_bpg = results_dict["dt{}".format(dt)][k].theta_fromtrue
            for para_ind in range(3):
                para_ind_eff = 2 * para_ind
                # calculate D_KL(theta_bpg|theta_bay)
                kl_arrs_llh[para_ind, i, k] = (
                    mt.kldiv_gamma(albet_bpg[para_ind_eff:para_ind_eff + 2],
                                   albet_llh[para_ind_eff:para_ind_eff + 2]))
                kl_arrs_2s[para_ind, i, k] = (
                    mt.kldiv_gamma(albet_bpg[para_ind_eff:para_ind_eff + 2],
                                   albet_2s[para_ind_eff:para_ind_eff + 2]))


    # sweep over dts on x-axis
    tex_names = ['\\gamma', '\\kappa', 'D']

    args_string = \
        ("dim{}dts{}N{}T{:.2f}eps{}ns{}" +
         "ag{:.2f}bg{:.2f}ak{:.2f}bk{:.2f}aD{:.2f}bD{:.2f}ty{}").format(
            2, mt.convert(args.dts, '-'), args.N, args.T,
            args.epsilon, args.ns,
            args.alg_true, args.betg_true,
            args.alkap_true, args.betkap_true,
            args.alD_true, args.betD_true,
            str(args.type_llh))
    base = 'dt_dep_' + args_string
    fig = pt.plot_kldiv(dts, kl_arrs_llh, kl_arrs_2s,
                         tex_names, '\\tau')

    pt.save_fig(fig, resultsdir, base, args_dict)

    plt.show()

def plot_nt_single():
    args = parse_args_nt_single()
    args_dict = vars(args)
    # remove keys that are only relevant for EM_FrPoly_ga3.py
    del args_dict['nt']
    del args_dict['jitit']
    del args_dict['sm']
    del args_dict['target_dir']
    del args_dict['seed']
    nts = args.nts_single
    print(mt.pretty_dict(args_dict))

    script_name = 'EM_FrPoly_ga3'
    # where to search for data
    targetdir = os.path.join('..', 'results', script_name,
                             str(args.type_llh))
    # where to save plots
    resultsdir = os.path.join('..', 'results',
                              'plot_EM_FrPoly_ga3_cluster',
                              str(args.type_llh), 'nt_single')
    os.makedirs(resultsdir, exist_ok=True)

    # load seed values from file
    with open('entropies.dat', 'r') as f:
        seeds_str = f.readlines()
    seed = int(seeds_str[args.seed_nr])

    # Create dict to collect results
    results_dict = {}
    for nt in nts:
        results_dict["nt{}".format(nt)] = []

    # Create reference to search for results
    check_dict = args_dict.copy()
    del check_dict['seed_nr']
    del check_dict['nts_single']

    # run through folder and collect results
    pickle_files = [fn for fn in os.listdir(targetdir) if fn.endswith('.pkl')]
    for nt in nts:
        check_dict['nt'] = nt
        check_dict['seed'] = seed
        for j in pickle_files:
            with open(os.path.join(targetdir, j), 'rb') as f:
                loaded_results = pickle.load(f)
                diff_dict = DeepDiff(loaded_results.args_dict, check_dict,
                                     exclude_paths=["root['jitit']",
                                                    "root['sm']",
                                                    "root['target_dir']"])
                # print(diff_dict)
                # sys.exit()
                loaded_seed = loaded_results.args_dict['seed']
                if len(diff_dict) == 0:
                    results_dict["nt{}".format(nt)].append(loaded_results)

    print('key\trealizations')
    for key in results_dict.keys():
        l = len(results_dict[key])
        print(key, l)
        if l > 1:
            print('several realizations for same seed found. '
                  'Only first one will be used.')

    # run through keys and extract values
    para_true = []
    theta_fromtrue = []
    theta_likelihood = []
    theta_twostep = []
    for i, nt in enumerate(args.nts_single):
        key = "nt{}".format(nt)
        para_true.append(np.array(results_dict[key][0].para_true))
        theta_fromtrue.append(
            np.array(results_dict[key][0].theta_fromtrue))
        theta_likelihood.append(np.array(results_dict[key][0].theta_likelihood))
        theta_twostep.append(np.array(
            results_dict[key][0].theta_twostep))
        if i > 0:
            #print(para_true[i - 1], para_true[i])
            assert np.all(para_true[i - 1] == para_true[i])

    # plotting
    tex_names = ['\\gamma', '\\kappa', 'D']
    Ms = np.array(args.nts_single) - 1

    figs = pt.plot_hist_pdf(Ms, np.array(theta_likelihood),
                         np.array(theta_twostep),
                         tex_names, para_true[0], theta_fromtrue[0], 'M^n')
    ylims = [[0, 0.35],
             [0, 0.61],
             [0, 0.15]]
    for fig, ylim in zip(figs, ylims):
        ax = fig.axes[0]
        ax.set_ylim(ylim)

    args_string = \
        ("dim{}nts{}N{}dt{:.3f}eps{}ns{}" +
         "ag{:.2f}bg{:.2f}ak{:.2f}bk{:.2f}aD{:.2f}bD{:.2f}ty{}").format(
            2, mt.convert(args.nts_single, '-'), args.N, args.dt,
            args.epsilon, args.ns,
            args.alg_true, args.betg_true,
            args.alkap_true, args.betkap_true,
            args.alD_true, args.betD_true,
            str(args.type_llh))
    base = 'nt_single_' + args_string

    names = ['gam', 'kap', 'D']
    for name, fig in zip(names, figs):
        pt.save_fig(fig, resultsdir, base + '_{}'.format(name), args_dict)

    plt.show()

def plot_dt_single():
    args = parse_args_dt_single()
    args_dict = vars(args)
    # remove keys that are only relevant for EM_FrPoly_ga3.py
    del args_dict['dt']
    del args_dict['nt']
    del args_dict['jitit']
    del args_dict['sm']
    del args_dict['target_dir']
    del args_dict['seed']
    dts = args.dts_single
    print(mt.pretty_dict(args_dict))

    script_name = 'EM_FrPoly_ga3'
    # where to search for data
    targetdir = os.path.join('..', 'results', script_name,
                             str(args.type_llh))
    # where to save plots
    resultsdir = os.path.join('..', 'results',
                              'plot_EM_FrPoly_ga3_cluster',
                              str(args.type_llh), 'dt_single')
    os.makedirs(resultsdir, exist_ok=True)

    # load seed values from file
    with open('entropies.dat', 'r') as f:
        seeds_str = f.readlines()
    seed = int(seeds_str[args.seed_nr])

    # Create dict to collect results
    results_dict = {}
    for dt in dts:
        results_dict["dt{}".format(dt)] = []

    # Create reference to search for results
    check_dict = args_dict.copy()
    del check_dict['seed_nr']
    del check_dict['dts_single']
    del check_dict['T']

    # run through folder and collect results
    pickle_files = [fn for fn in os.listdir(targetdir) if fn.endswith('.pkl')]
    for dt in dts:
        check_dict['dt'] = dt
        check_dict['nt'] = int(np.rint(args.T / dt)) + 1
        check_dict['seed'] = seed
        for j in pickle_files:
            with open(os.path.join(targetdir, j), 'rb') as f:
                loaded_results = pickle.load(f)
                diff_dict = DeepDiff(loaded_results.args_dict, check_dict,
                                     exclude_paths=["root['jitit']",
                                                    "root['sm']",
                                                    "root['target_dir']"])
                # print(diff_dict)
                # sys.exit()
                loaded_seed = loaded_results.args_dict['seed']
                if len(diff_dict) == 0:
                    results_dict["dt{}".format(dt)].append(loaded_results)

    print('key\trealizations')
    for key in results_dict.keys():
        l = len(results_dict[key])
        print(key, l)
        if l > 1:
            print('several realizations for same seed found. '
                  'Only first one will be used.')

    # run through keys and extract values
    para_true = []
    theta_fromtrue = []
    theta_likelihood = []
    theta_twostep = []
    for i, dt in enumerate(args.dts_single):
        key = "dt{}".format(dt)
        para_true.append(np.array(results_dict[key][0].para_true))
        theta_fromtrue.append(
            np.array(results_dict[key][0].theta_fromtrue))
        theta_likelihood.append(np.array(results_dict[key][0].theta_likelihood))
        theta_twostep.append(np.array(
            results_dict[key][0].theta_twostep))
        if i > 0:
            #print(para_true[i - 1], para_true[i])
            assert np.all(para_true[i - 1] == para_true[i])

    # plotting
    tex_names = ['\\gamma', '\\kappa', 'D']

    figs = pt.plot_hist_pdf(dts, np.array(theta_likelihood),
                         np.array(theta_twostep),
                         tex_names, para_true[0], theta_fromtrue[0], 'M^n')
    ylims = [[0, 0.35],
             [0, 0.55],
             [0,0.15]]
    for fig, ylim in zip(figs, ylims):
        ax = fig.axes[0]
        ax.set_ylim(ylim)

    args_string = \
        ("dim{}dts{}N{}T{:.2f}eps{}ns{}" +
         "ag{:.2f}bg{:.2f}ak{:.2f}bk{:.2f}aD{:.2f}bD{:.2f}ty{}").format(
            2, mt.convert(args.dts_single, '-'), args.N, args.T,
            args.epsilon, args.ns,
            args.alg_true, args.betg_true,
            args.alkap_true, args.betkap_true,
            args.alD_true, args.betD_true,
            str(args.type_llh))
    base = 'dt_single_' + args_string

    names = ['gam', 'kap', 'D']
    for name, fig in zip(names, figs):
        pt.save_fig(fig, resultsdir, base + '_{}'.format(name), args_dict)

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

    plot_nt_dependence()
    #plot_nt_single()
    #plot_dt_dependence()
    #plot_dt_single()