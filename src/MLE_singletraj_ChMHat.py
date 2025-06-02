"""Maximum likelihood estimates of the parameters from single trajectory
for Chiral Mexican Hat model.

dV = - gam V (|V|**2 - vr**2) dt + om ((0,-1), (1,0)) V dt
                                    + sqrt(2D) * dB(t)

Jan Albrecht
jan.albrecht@uni-potsdam.de
"""


import argparse
import pickle

import numpy as np
import matplotlib.pyplot as plt
import itertools
import os
import seaborn as sns

from deepdiff import DeepDiff
from scipy import optimize

import tools.create_data as cd
import tools.loglh_machinery as llm
import tools.model_handler as mh
import tools.misc_tools as mt


def local_parser():
    msg = """Parsing arguments from command line.
            """

    parser = argparse.ArgumentParser(msg)

    msg = ("Seed for seed sequence. Default: " +
           "199870257883725368881477209380744460042,")
    parser.add_argument("-s", "--seed", help=msg,
                        default=199870257883725368881477209380744460042,
                        type=int)

    msg = "Number of trajectories. Default: 10"
    parser.add_argument("-N", "--N", help=msg,
                        default=10, type=int)

    msg = "Trajectory durations. Default: [1, 3, 10, 30, 100]"
    parser.add_argument("-Ts", "--Ts", nargs='+', help=msg,
                        default=[1, 3, 10, 30, 100], type=int)

    msg = "Lengths of time steps. Default: [0.01, 0.05, 0.1, 0.5]"
    parser.add_argument("-dts", "--dts", nargs='+', help=msg,
                        default=[0.01, 0.05, 0.1, 0.5], type=float)

    msg = ("True gamma parameter of Chiral MHat. Default = 1.5")
    parser.add_argument("-gamt", "--gamma_true", help=msg,
                        default=1.5, type=float)

    msg = ("True omega parameter of Chiral MHat. Default = 0.8")
    parser.add_argument("-omt", "--omega_true", help=msg,
                        default=0.8, type=float)

    msg = ("True vr parameter of Chiral MHat. Default = 1.2")
    parser.add_argument("-vrt", "--vr_true", help=msg,
                        default=1.2, type=float)

    msg = ("True D parameter of Chiral MHat. Default = 2.0")
    parser.add_argument("-Dt", "--D_true", help=msg,
                        default=2.0, type=float)

    msg = ("Typ of likelihood calculation. Default: 'trGau'")
    parser.add_argument("-ty", "--type_llh", help=msg,
                        default='trGau', type=str)

    return parser


def parse_args():
    """
    Pass the command line arguments
    (use 'python3 MLE_singletraj_ChMHat.py --help' for a list of available
    arguments).
    """
    parser = local_parser()
    return parser.parse_args()


def create_data(dists, params, N, dt, nt, ss):
    """Create trajectories according to model.
    """
    #

    intm_steps = max([100, int(dt / 0.0001)])
    print("creating ChMHat dataset...")
    ds = cd.equitime_equilength_intChMHat_data(dists, params, N, nt, dt,
                                                ss=ss,
                                                intm_steps=intm_steps)

    return ds

def dtTstring(dt, T):
    return 'dt{:.4f}T{}'.format(dt, T)

def calc_MLEs(args):
    """Calculating maximum likelihood estimates according to input parameters.

    Arguments:
        args: argparse.Namespace. Input parameters

    Returns:
        MLEs: dict. Keys of form 'dt...T...'. Value for each key is
            N x 4 array of floats with estimates for all four parameters for
            each trajectory.
    """

    # Parse the input parameters
    seed = args.seed
    N = args.N
    Ts = np.array(args.Ts)
    dts = np.array(args.dts)
    gamt = args.gamma_true
    omt = args.omega_true
    vrt = args.vr_true
    Dt = args.D_true
    ty = args.type_llh

    # set uniform distributions for data generation
    dists = ['uniform', 'uniform', 'uniform', 'uniform']  # distribution used
    params = [
        {'high': gamt, 'low': gamt},  # gamma
        {'high': omt, 'low': omt},    # omega
        {'high': vrt, 'low': vrt},    # vr
        {'high': Dt, 'low': Dt}       # D
        ]
    paramt = np.array([gamt, omt, vrt, Dt])

    # set likelihood core function for motiliy model
    if ty=='trGau':
        mm = mh.MotilityModel(4, llm.llh_ChMHat_trGau_core,
                              'ChMHat_trGau')
    else:
        raise ValueError("Unknown ty and logp0 combination.")

    # setup results dict; keys are 'dt...T...'
    # every key contains array with hat(eta) for each trajectory
    dtsTs_list = list(itertools.product(dts, Ts))
    MLEs = {}
    for dt, T in dtsTs_list:
        MLEs[dtTstring(dt, T)] = np.zeros((N, 4))

    # iterate over measurement intervals
    for dt in dts:
        print('dt={}'.format(dt))

        # create data with dt; identical seed for all dt
        ss = np.random.SeedSequence(seed)
        nt_max = int(np.max(Ts) / dt) + 1
        ds = create_data(dists, params, N, dt, nt_max, ss)

        # iterate over trajectories
        print('Calculating MLE for ')
        for i, traj in enumerate(ds):
            print('\ttrajecotry # {}'.format(i+1), end='\r')

            # iterate over T and estimate parameters from shortened traj
            for T in Ts:
                # find nt for given T
                nt = int(T / dt) + 1
                # don't optimize if there are too few data points available
                if nt <= 2:
                    MLEs['dt{:.4f}T{}'.format(dt, T)][i] = None
                    print('skipped dt{:.4f}T{}'.format(dt, T))
                else:
                    # shorten trajectory and find MLE
                    straj = traj.get_shortened_traj(nt)
                    # Set bounds to ensure positivity for gam, vr, D
                    bnds = ((1e-4, None), (None, None),
                            (1e-4, None), (1e-4, None))
                    param_start = paramt + 0.1 * np.ones(len(paramt))
                    res = optimize.minimize(lambda x: - mm.llh(straj, x),
                                            param_start,
                                            bounds=bnds
                                            )
                    if np.any(res.x - param_start == 0):
                        raise RuntimeError('optimization '
                                           'failed for T={}'.format(T))
                    MLEs[dtTstring(dt, T)][i] = res.x
        print('')

    return MLEs


def get_filename_base(args):
    """Using the input parameters to create a base filename.

    """
    N = args.N
    Ts = np.array(args.Ts)
    dts = np.array(args.dts)
    gamt = args.gamma_true
    omt = args.omega_true
    vrt = args.vr_true
    Dt = args.D_true
    ty = args.type_llh

    filename_base = 'MLEs_Ts{}dts{}g{}o{}v{}D{}N{}_{}'.format(
        mt.convert(Ts, '-'), mt.convert(dts, '-'),
        gamt, omt, vrt, Dt, N, ty
    )

    return filename_base


def save_MLEs(rd, fnb, args, MLEs):
    """Save the MLEs dictionary with the results.

    Arguments:
         rd: str. Results directory
         fnb: str. Base of filename without extension.
         args: Namespace. Arguments. Input parameters
         MLEs: Results Instance. Results

    """

    # create filepaths
    filename_base = fnb
    filepath_argspkl = mt.secure_fp(os.path.join(rd, filename_base + '_args.pkl'))
    filepath_argstxt = os.path.splitext(filepath_argspkl)[0] + '.txt'
    filepath_MLEpkl = os.path.splitext(filepath_argspkl)[0][:-4] + 'MLE.pkl'

    # save args
    with open(filepath_argspkl, 'wb') as f:
        pickle.dump(vars(args), f)
    with open(filepath_argstxt, 'w') as f:
        f.write(mt.pretty_dict(vars(args)))
    # save MLEs dictionary
    with open(filepath_MLEpkl, 'wb') as f:
        pickle.dump(MLEs, f)


def save_figure(rd, fnb, args, fig):
    """Saving the figure as .png, .pdf and .pgf files.

    Arguments:
        rd: str. resultsdir
        args: Arguments.
        fig: Figure.
    """
    filename_base = fnb
    filepath_png = os.path.join(rd, filename_base + '.png')
    filepath_pdf = os.path.splitext(filepath_png)[0] + '.pdf'
    filepath_pgf = os.path.splitext(filepath_png)[0] + '.pgf'
    fig.savefig(filepath_png)
    fig.savefig(filepath_pdf)
    fig.savefig(filepath_pgf)
    print('saved to: {}.[ext]'.format(os.path.splitext(filepath_png)[0]))


def search_MLEs(rd, args):
    """Search saved results

    Arguments:
        rd: str. Results directory
        args: argparse.Namespace. Parameters to search for

    Returns:

    """
    # create list of pickled files in results dir
    pickle_files = [fn for fn in os.listdir(rd) if fn.endswith('_args.pkl')]

    # load pickled args_dicts and compare them to target args
    found_files = []
    for j in pickle_files:
        with open(os.path.join(rd, j), 'rb') as f:
            loaded_args = pickle.load(f)
        if len(DeepDiff(loaded_args, vars(args))) == 0:
            found_files.append(j)

    # check number of matching files
    lff = len(found_files)
    # return None if no matching files were found
    if lff == 0:
        return None
    # return path to MLEs results pkl if exactly one was found
    elif lff == 1:
        fn = os.path.splitext(found_files[0])[0][:-4] + 'MLE.pkl'
        return os.path.join(rd, fn)
    # return path to first matching MLEs results pkl if multiple were found
    else:
        print("found more than one matching file:\n" +
              '\n'.join(found_files) +
              '\nreturning only first result.')
        fn = os.path.splitext(found_files[0])[0][:-4] + 'MLE.pkl'
        return os.path.join(rd, fn)


def load_MLEs(filepath):
    """
    Loads the MLEs results dictionary from pkl filepath.
    """
    with open(filepath, 'rb') as f:
        MLEs = pickle.load(f)
    return MLEs


def plot_MLEs(args, MLEs):
    gamt = args.gamma_true
    omt = args.omega_true
    vrt = args.vr_true
    Dt = args.D_true
    paramt = np.array([gamt, omt, vrt, Dt])

    Ts = np.array(args.Ts)
    dts = np.array(args.dts)
    print(dts)

    # parse results from the MLEs dictionary
    res = {}
    for T in Ts:
        res['T{}'.format(T)] = {}
        res['T{}'.format(T)]['mean'] = np.zeros((len(dts), 4))
        res['T{}'.format(T)]['std'] = np.zeros((len(dts), 4))
        for i, dt in enumerate(dts):
            try:
                res['T{}'.format(T)]['mean'][i] = (
                    np.mean(MLEs['dt{:.4f}T{}'.format(dt, T)], axis=0))
                res['T{}'.format(T)]['std'][i] = (
                    np.std(MLEs['dt{:.4f}T{}'.format(dt, T)], axis=0))
            except KeyError:
                pass

        nonsense = (3 * dts >= T)
        print(nonsense)
        res['T{}'.format(T)]['mean'][nonsense] = None
        res['T{}'.format(T)]['std'][nonsense] = None


    # plot results in a 2 x 2 grid of subplots
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(3.9, 3.9),
                             tight_layout=True)
    axes = axes.flatten()
    pal = sns.color_palette('gist_earth')
    colors = pal.as_hex()
    for i, tex in enumerate(['$\\hat{{\\gamma\\,}}$',
                             '$\\hat{{\\omega}}$',
                             '$\\hat{{v}}_r$',
                             '$\\hat{{D}}$']):
        for j, T in enumerate(Ts):
            axes[i].errorbar(np.log10(dts), res['T{}'.format(T)]['mean'][:, i],
                             yerr=res['T{}'.format(T)]['std'][:, i],
                             capsize=3, color=colors[j],
                             elinewidth=3 - (j*0.5),
                             label='$T={:.0f}$'.format(T))
        axes[i].set_ylabel(tex)
        axes[i].set_ylim([0, 5.5])
        axes[i].axhline(paramt[i], linestyle='--', color='grey', zorder=100)
        if i == 1:
            axes[i].legend(ncol=2,
                           handlelength=1.0, handleheight=0.5,
                           handletextpad=0.4, columnspacing=0.5
                           )
        if i >= 2:
            axes[i].set_xlabel('$\log_{{10}}\\tau$')

    plt.show()
    return fig

if __name__ == '__main__':
    # parse and print command line arguments
    args = parse_args()
    print("Running with:")
    print(mt.pretty_dict(vars(args), leading_ind=2))

    # create file paths
    resultsdir = os.path.join('..', 'results', 'MLE_singletraj_ChMHat')
    os.makedirs(resultsdir, exist_ok=True)

    # search for already calculated results
    path = search_MLEs(resultsdir, args)
    # if found load results
    if path is not None:
        MLEs = load_MLEs(path)
    # if not found, calculate results and save them
    else:
        MLEs = calc_MLEs(args)
        fnb = get_filename_base(args)
        save_MLEs(resultsdir, fnb, args, MLEs)

    # set plot parameters
    SMALL_SIZE = 9
    MEDIUM_SIZE = 11
    plt.rc('axes', titlesize=MEDIUM_SIZE)  # fontsize of the axes title
    plt.rc('axes', labelsize=MEDIUM_SIZE)  # fontsize of the x and y labels
    plt.rc('xtick', labelsize=SMALL_SIZE)  # fontsize of the tick labels
    plt.rc('ytick', labelsize=SMALL_SIZE)  # fontsize of the tick labels
    plt.rc('legend', fontsize=8)  # legend fontsize
    plt.rc('figure', titlesize=MEDIUM_SIZE)  # fontsize of the figure title
    plt.rc('text', usetex=True)
    plt.rc('text.latex', preamble=r'\usepackage{amsmath}')
    # plot results
    fig = plot_MLEs(args, MLEs)

    # save plots
    fnb = get_filename_base(args)
    save_figure(resultsdir, fnb, args, fig)
