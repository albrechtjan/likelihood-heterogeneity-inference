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
from EM_OUP_logn import my_parser

import tools.misc_tools as mt
import tools.plot_tools as pt

def parse_args_nt_dep():
    """
    Pass the command line arguments
    (use 'python3 EM_OUP_logn.py --help' for a list of available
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


def parse_args_dt_dep():
    """
    Pass the command line arguments
    (use 'python3 EM_OUP_logn.py --help' for a list of available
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


def plot_nt_dependence():
    args = parse_args_nt_dep()
    args_dict = vars(args)
    # remove keys that are only relevant for EM_OUP_logn.py
    del args_dict['nt']
    del args_dict['jitit']
    del args_dict['sm']
    del args_dict['target_dir']
    del args_dict['seed']
    nts = args.nts
    print(mt.pretty_dict(args_dict))

    script_name = 'EM_OUP_logn'
    # where to search for data
    targetdir = os.path.join('..', 'results', script_name,
                             str(args.type_llh))
    # where to save plots
    resultsdir = os.path.join('..', 'results',
                              'plot_EM_OUP_logn_cluster',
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
    kl_arrs_llh = np.zeros((len(args.nts), args.num_real))
    kl_arrs_2s = np.zeros((len(args.nts), args.num_real))

    # run through keys and extract values
    for i, nt in enumerate(args.nts):
        for k in range(args.num_real):
            theta_llh = results_dict["nt{}".format(nt)][k].theta_likelihood
            theta_2s = results_dict["nt{}".format(nt)][k].theta_twostep
            theta_bpg = results_dict["nt{}".format(nt)][k].theta_fromtrue
            # calculate D_KL(theta_bpg|theta_bay)
            kl_arrs_llh[i, k] = mt.kldiv_logn(2, theta_bpg, theta_llh)
            kl_arrs_2s[i, k] = mt.kldiv_logn(2, theta_bpg, theta_2s)


    # sweep over nts on x-axis
    tex_names = ['\\gamma \\text{ and } D']
    Ms = np.array(args.nts) - 1

    args_string = \
        ("dim{}nts{}N{}dt{:.3f}eps{}ns{}" +
         "mg{:.2f}mD{:.2f}sgg{:.2f}sDD{:.2f}sgD{:.2f}ty{}").format(
            2, mt.convert(args.nts, '-'), args.N, args.dt,
            args.epsilon, args.ns,
            args.mug_true, args.muD_true,
            args.Siggg_true, args.SigDD_true, args.SiggD_true,
            str(args.type_llh))
    base = 'nt_dep_' + args_string
    fig = pt.plot_kldiv(Ms, kl_arrs_llh[np.newaxis, :], kl_arrs_2s[np.newaxis,:],
                         tex_names, 'M^n')
    ax = fig.axes[0]
    ax.set_ylabel("$D_{{\\mathrm{{KL}}}}" +
                  "(\\mathrm{{LogN}}("
                  "\\hat{{\\boldsymbol{{\\theta}}}}"
                  "_{{\\boldsymbol{{\\eta}}}})|"
                  "\\mathrm{{LogN}}(\\hat{{\\boldsymbol{{\\theta}}}}))"
                  "$")
    ax.legend()
    fig.set_figwidth(2.7)

    pt.save_fig(fig, resultsdir, base, args_dict)

    plt.show()

def plot_dt_dependence():
    args = parse_args_dt_dep()
    args_dict = vars(args)
    # remove keys that are only relevant for EM_OUP_logn.py
    del args_dict['dt']
    del args_dict['nt']
    del args_dict['jitit']
    del args_dict['sm']
    del args_dict['target_dir']
    del args_dict['seed']
    dts = args.dts
    print(mt.pretty_dict(args_dict))

    script_name = 'EM_OUP_logn'
    # where to search for data
    targetdir = os.path.join('..', 'results', script_name,
                             str(args.type_llh))
    # where to save plots
    resultsdir = os.path.join('..', 'results',
                              'plot_EM_OUP_logn_cluster',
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
    kl_arrs_llh = np.zeros((len(args.dts), args.num_real))
    kl_arrs_2s = np.zeros((len(args.dts), args.num_real))

    # run through keys and extract values
    for i, dt in enumerate(args.dts):
        for k in range(args.num_real):
            theta_llh = results_dict["dt{}".format(dt)][k].theta_likelihood
            theta_2s = results_dict["dt{}".format(dt)][k].theta_twostep
            theta_bpg = results_dict["dt{}".format(dt)][k].theta_fromtrue
            # calculate D_KL(theta_bpg|theta_bay)
            kl_arrs_llh[i, k] = mt.kldiv_logn(2, theta_bpg, theta_llh)
            kl_arrs_2s[i, k] = mt.kldiv_logn(2, theta_bpg,theta_2s)


    # sweep over dts on x-axis
    tex_names = ['\\gamma \\text{ and } D']

    args_string = \
        ("dim{}dts{}N{}T{:.2f}eps{}ns{}" +
         "ma{:.2f}mD{:.2f}sgg{:.2f}sDD{:.2f}sgD{:.2f}ty{}").format(
            2, mt.convert(args.dts, '-'), args.N, args.T,
            args.epsilon, args.ns,
            args.mug_true, args.muD_true,
            args.Siggg_true, args.SigDD_true, args.SiggD_true,
            str(args.type_llh))
    base = 'dt_dep_' + args_string
    fig = pt.plot_kldiv(dts, kl_arrs_llh[np.newaxis, :], kl_arrs_2s[np.newaxis,:],
                         tex_names, '\\tau')
    fig.set_figwidth(2.7)

    pt.save_fig(fig, resultsdir, base, args_dict)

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
    #plot_dt_dependence()
