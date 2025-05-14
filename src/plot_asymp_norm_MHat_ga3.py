"""Compare distribution of heterogeneity guesses with estimated Fisher
information.

March 2024
Jan Albrecht
jan.albrecht@uni-potsdam.de
"""

import os.path
import pickle
import sys
import numpy as np
import matplotlib.pyplot as plt
import tempfile

from deepdiff import DeepDiff
from sympy.physics.quantum.density import entropy

import tools.EM_algo as EM
import tools.model_handler as mh
import tools.misc_tools as mt
import tools.loglh_machinery as llm
import tools.plot_tools as pt

from EM_MHat_ga3 import my_parser



def load_samples(input_samples_dir, metadata):
    """
    Load samples from files
    """
    filename_base = EM.search_samples(input_samples_dir, metadata, True)
    flag, samples = EM.load_samples(input_samples_dir, filename_base,
                                     metadata)

    return flag, samples

def mdsampling_from_args(args):
    alg_t = args['alg_true']
    betg_t = args['betg_true']
    alvr_t = args['alvr_true']
    betvr_t = args['betvr_true']
    alD_t = args['alD_true']
    betD_t = args['betD_true']

    reg_exp = np.ones(3) * args['reg_exp']
    reg_shift = np.ones(3) * args['reg_shift']
    reg_fac = np.ones(3) * args['reg_fac']

    n_therm = args['nth']
    nsub_therm = args['nsth']
    n_samples = args['ns']
    nsub_samples = args['nss']

    ds_mdd = {'data_type': 'synthetic',
              'created_by': 'equitime_equilength_intChMHat_data',
              'SeedSequence': {
                  'entropy': args['seed'],
                  'spawn_key': (0,),
                  'pool_size':4,
                  'n_children_spawned': 2,
              },
              'P_dis_names': ['gamma', 'uniform', 'gamma', 'gamma'],
              'P_dis_params':  [
                  {'shape': alg_t, 'scale': 1 / betg_t},      # gamma
                  {'high': 0.0, 'low': 0.0},                  # omega=0 for non-chiral
                  {'shape': alvr_t, 'scale': 1 / betvr_t},    # vr
                  {'shape': alD_t, 'scale': 1 / betD_t}       # D
              ],
              'dim': 2,
              'ntraj': args['N'],
              'ts' : np.arange(args['nt']) * args['dt'],
              'intm_steps': max([100, int(args['dt'] / 0.0001)]),
              'ds_name': 'eeChMHatNt{}dt{}'.format(args['nt'], args['dt'])
    }
    ntraj = args['N']
    met_params = {'n_therm': n_therm,
                  'nsub_therm': nsub_therm,
                  'n_samples': n_samples,
                  'nsub_samples': nsub_samples}
    met_ss_state = {
        'entropy': args['seed'],
        'spawn_key': (1,),
        'pool_size': 4,
        'n_children_spawned': 0,
    }
    mm_name = 'intMHat_trGau'
    reg_func_params = {'reg_exp': reg_exp,
                       'reg_shift': reg_shift,
                       'reg_fac': reg_fac}

    metadata = EM.MetadataSampling(
        ds_mdd=ds_mdd,
        ntraj=ntraj,
        met_params=met_params,
        met_ss_state=met_ss_state,
        reg_func_params=reg_func_params,
        mm_name=mm_name
    )

    return metadata


def parse_args():
    """
    Pass the command line arguments
    (use 'python3 EM_MHat_ga3.py --help' for a list of available
    arguments).
    """

    parser = my_parser()

    msg = "Number of realizations to compute. Default: 20."
    parser.add_argument("-nr", "--num_real", help=msg, default=20,
                        type=int)

    return parser.parse_args()


def plot_me(thetas_dict, theta_mean, theta_true, v_mean, std_mean, tex_names):
    """
    Create scatter plot including Fisher Info and sample mean.
    """
    fig, axs = plt.subplots(ncols=3, figsize=(10, 2.8), tight_layout=True)
    thetas = np.array([theta for theta in thetas_dict.values()])

    # individual results
    for i in range(3):
        j = 2 * i

        # individual estimates
        axs[i].scatter(thetas[:, j], thetas[:, j+1], marker='o',
                       color='xkcd:light blue',
                       s=10, label='$\\hat{{\\bm{{\\theta}}}}$')

        # mean value theta
        axs[i].scatter(theta_mean[j], theta_mean[j + 1], color='xkcd:green',
                       marker='o', label='$\\hat{{\\bm{{\\theta}}}}_R$')

        # true value
        axs[i].scatter(theta_true[j], theta_true[j + 1], color='xkcd:red',
                       marker='x', label='$\\bm{{\\theta}}^*$', zorder=10)

        # covariance of individual estimates
        cov = np.cov((thetas - theta_mean).T)
        w, v = np.linalg.eigh(cov[j:j + 2, j:j + 2])
        cov_ellipse = mt.ellipse(np.sqrt(w), v, theta_mean[j:j + 2], 50)
        axs[i].plot(*cov_ellipse, color='xkcd:blue', marker='',
                    label=('$1\\sigma$ from $\\mathrm{{cov}}' +
                           '\\,\\hat{{\\bm{{\\theta}}}}$'))

        # Hessian from likelihood
        para_columns = ~np.all(v_mean[j:j+2] == 0, axis=0)
        R = v_mean[j:j+2, para_columns]
        w = std_mean[para_columns]
        ellipse = mt.ellipse(w, R, theta_mean[j:j+2], 50)

        axs[i].plot(*ellipse, color='xkcd:green', marker='',
                    label='$1\\sigma$ from '
                          '$\\bar{{\\mathbf{{H}}}}(\\hat{{\\bm{{\\theta}}}}_R)$')

        axs[i].set_xlabel(r"$\alpha$")

        if i==0:
            axs[i].set_ylabel(r"$\beta$")
            axs[i].legend(ncol=2, loc=2)

        axs[i].set_title("${}$-heterogeneity".format(tex_names[i]))

    return fig


def main():
    args = parse_args()
    args_dict = vars(args)
    print(mt.pretty_dict(vars(args)))

    target_dir_res = os.path.join('..', 'results', 'EM_MHat_ga3',
                                  str(args.type_llh))
    target_dir_samples = os.path.join('..', 'data', 'EM_MHat_ga3',
                                      str(args.type_llh), 'samples')
    resultsdir = os.path.join('..', 'results',
                              'plot_asymp_norm', 'MHat_ga3',
                              str(args.type_llh))
    os.makedirs(resultsdir, exist_ok=True)

    # load seeds
    nr = args.num_real
    with open('entropies.dat', 'r') as f:
        seeds_str = f.readlines()
    seeds = [int(i) for i in seeds_str[:nr]]

    # combine true values
    theta_true = [args_dict['alg_true'], args_dict['betg_true'],
                  args_dict['alvr_true'], args_dict['betvr_true'],
                  args_dict['alD_true'], args_dict['betD_true']]

    # setup model
    model = mh.Model()
    if args.type_llh == 'trGau':
        model.set_mot_model(3, llm.llh_MHat_trGau_core, 'intMHat_trGau')
    else:
        raise ValueError("Unknown type_llh")

    model.set_heterogeneity_by_name('ga3')
    model.Estep_IS = EM.Estep_IS_gamma3
    model.hm.Mstep = EM.Mstep_gamma3

    # load results
    check_dict = args_dict.copy()
    del check_dict['num_real']
    thetas_dict = {}
    collected_seeds = []
    pickle_files = [fn for fn in os.listdir(target_dir_res) if fn.endswith('.pkl')]
    for pf in pickle_files:
        with open(os.path.join(target_dir_res, pf), 'rb') as f:
            loaded_results = pickle.load(f)
            diff_dict = DeepDiff(loaded_results.args_dict, check_dict,
                                 exclude_paths=["root['jitit']",
                                                "root['sm']",
                                                "root['seed']",
                                                "root['target_dir']"])
            loaded_seed = loaded_results.args_dict['seed']
            if (len(diff_dict) == 0 and
                    loaded_seed in seeds and
                    loaded_seed not in collected_seeds):
                thetas_dict[loaded_seed] = loaded_results.theta_likelihood
                collected_seeds.append(loaded_seed)

    assert set(seeds) == set(collected_seeds)
    print('loaded results from \n\t{}'.format(target_dir_res))

    # load samples
    samples_combined = np.zeros((args.N * args.num_real, args.ns, model.nparam))
    print('loading samples from:\n\t{}'.format(target_dir_samples))
    check_dict = args_dict.copy()
    for i, seed in enumerate(seeds):
        print('searching samples for {} of {} seeds'.format(i + 1, len(seeds)))
        check_dict['seed'] = seed
        metadata = mdsampling_from_args(check_dict)
        print('\tloading...')
        flag, samples = load_samples(target_dir_samples, metadata)
        if flag == 1:
            print('samples not found for seed {}.'.format(seed))
            sys.exit()
        theta_ini = np.ones(6, dtype=float)
        samples_combined[i * args.N: (i + 1) * args.N] = samples


    # calculate theta using all samples
    reg_exp = np.ones(model.nparam) * args_dict['reg_exp']
    reg_shift = np.ones(model.nparam) * args_dict['reg_shift']
    reg_fac = np.ones(model.nparam) * args_dict['reg_fac']
    reg_func_params = {'reg_exp': reg_exp,
                       'reg_shift': reg_shift,
                       'reg_fac': reg_fac}
    print('calculating theta estimate using all data')
    theta_ini = np.ones(6)
    thetas_n = EM.EM_IS_core(theta_ini,
                              samples_combined,
                              model, reg_func_params, args.epsilon)[0]
    theta_n = thetas_n[-1]
    print(type(theta_n), theta_n.shape)
    # calculate Hessian matrix at theta_n
    print('Calculating Hessians')
    hessians = []
    for i in range(0, len(samples_combined), args.N):
        print('{} of {}'.format(int((i+1) / args.N), args.num_real))
        weights = EM.get_weights(samples_combined[i:i + args.N],
                                 reg_func_params, model, theta_n)
        hessians.append(EM.Hessian_IS_log_gamma3(args_dict['N'],
                                                 samples_combined[i: i+args.N],
                                                 weights, model.hm, theta_n))
    hessian_mean = np.mean(np.array(hessians), axis=0)
    w_mean, v_mean = np.linalg.eigh(hessian_mean)
    std_mean = 1 / np.sqrt(-w_mean)

    # plotting and saving
    tex_names = ['\\gamma', 'v_r', 'D']
    fig = plot_me(thetas_dict, theta_n, theta_true, v_mean, std_mean, tex_names)

    args_string = \
        ("dim{}nt{}Ns{}dt{:.3f}nr{}" +
         "ag{:.2f}bg{:.2f}avr{:.2f}bvr{:.2f}aD{:.2f}bD{:.2f}ns{}").format(
            2, args.nt, args.N, args.dt, args.num_real,
            args.alg_true, args.betg_true,
            args.alvr_true, args.betvr_true,
            args.alD_true, args.betD_true, args.ns)

    filename_base = 'asymp_norm_pop_{}'.format(args_string)
    pt.save_fig(fig, resultsdir, filename_base, args_dict)
    plt.show()


if __name__ == '__main__':
    SMALL_SIZE = 9
    MEDIUM_SIZE = 11
    plt.rc('axes', titlesize=MEDIUM_SIZE)  # fontsize of the axes title
    plt.rc('axes', labelsize=MEDIUM_SIZE)  # fontsize of the x and y labels
    plt.rc('xtick', labelsize=SMALL_SIZE)  # fontsize of the tick labels
    plt.rc('ytick', labelsize=SMALL_SIZE)  # fontsize of the tick labels
    plt.rc('legend', fontsize=SMALL_SIZE)  # legend fontsize
    plt.rc('figure', titlesize=MEDIUM_SIZE)  # fontsize of the figure title
    plt.rc('text', usetex=True)
    plt.rc('text.latex', preamble=r'\usepackage{bm}')
    main()
