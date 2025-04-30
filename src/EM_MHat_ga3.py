"""Using Mexican hat non-linearity.

 dv = - gam v (v**2 - v_r^2) + \\sqrt(2 D) xi

February 2024
Jan Albrecht
jan.albrecht@uni-potsdam.de
"""

import sys
import argparse
import pickle
import os.path
import numpy as np

from scipy import optimize
from deepdiff import DeepDiff

import tools.EM_algo as EM
import tools.misc_tools as mt
import tools.create_data as cd
import tools.model_handler as mh
import tools.loglh_machinery as llm
from tools.misc_tools import Results


def get_x0_dxini(traj):
    """
    """
    return np.ones(3) * 2.0, np.ones(3) * 0.5


def my_parser():
    msg = """
            """

    parser = argparse.ArgumentParser(msg)

    msg = ("Seed for seed sequence. Default: " +
           "199870257883725368881477209380744460042,")
    parser.add_argument("-s", "--seed", help=msg,
                        default=199870257883725368881477209380744460042,
                        type=int)

    msg = "Number of trajectories. Default: 100"
    parser.add_argument("-N", "--N", help=msg, default=100, type=int)

    msg = "Number of points in time per trajectory. Default: 51"
    parser.add_argument("-nt", "--nt", help=msg, default=51, type=int)

    msg = "Length of time steps. Default: 0.1"
    parser.add_argument("-dt", "--dt", help=msg, default=0.1, type=float)

    msg = ("True alpha parameter of Gamma distribution for inverse persistence"
           + "time of OUP. Default = 5.5")
    parser.add_argument("-alg_true", "--alg_true", help=msg,
                        default=5.5, type=float)

    msg = ("True beta parameter of Gamma distribution for inverse persistence"
           + "time of OUP. Default: 1.5")
    parser.add_argument("-betg_true", "--betg_true", help=msg,
                        default=1.5, type=float)

    msg = ("True alpha parameter of Gamma distribution for inverse persistence"
           + "time of OUP. Default = 5.5")
    parser.add_argument("-alvr_true", "--alvr_true", help=msg,
                        default=5.5, type=float)

    msg = ("True beta parameter of Gamma distribution for inverse persistence"
           + "time of OUP. Default: 1.5")
    parser.add_argument("-betvr_true", "--betvr_true", help=msg,
                        default=1.5, type=float)

    msg = ("True alpha parameter of Gamma distribution for diffusion" +
           "coefficient of OUP. Default = 5.5")
    parser.add_argument("-alD_true", "--alD_true", help=msg,
                        default=5.5, type=float)

    msg = ("True beta parameter of Gamma distribution diffusion" +
           "coefficient of OUP. Default: 0.5")
    parser.add_argument("-betD_true", "--betD_true", help=msg,
                        default=0.5, type=float)

    msg = ("Exponent of regularization function. Default: 1.5")
    parser.add_argument("-reg_exp", "--reg_exp", help=msg,
                        default=1.5, type=float)

    msg = ("Shift of regularization function. Default: 1.0")
    parser.add_argument("-reg_shift", "--reg_shift", help=msg,
                        default=1.0, type=float)

    msg = ("Factor of regularization function. Default: 1.0")
    parser.add_argument("-reg_fac", "--reg_fac", help=msg,
                        default=1.0, type=float)

    msg = "Threshold for stopping EM. Default: 0.01"
    parser.add_argument("-eps", "--epsilon", help=msg,
                        default=0.01, type=float)

    msg = "Number of thermalization steps. Default: 1000"
    parser.add_argument("-nth", "--nth", help=msg,
                        default=1000, type=int)

    msg = "Number of thermalization sub steps. Default: 2"
    parser.add_argument("-nsth", "--nsth", help=msg,
                        default=2, type=int)

    msg = "Number of samples. Default: 10000"
    parser.add_argument("-ns", "--ns", help=msg,
                        default=10000, type=int)

    msg = "Number of sample sub steps. Default: 10"
    parser.add_argument("-nss", "--nss", help=msg,
                        default=10, type=int)

    msg = "Flag for jitting. Default: False."
    parser.add_argument("-ji", "--jitit", help=msg,
                        default=1, type=int)

    msg = "If true samples are saved. Default: False."
    parser.add_argument("-sm", "--sm", help=msg,
                        default=1, type=int)

    msg = "Target dir where data is stored. Default: '..'."
    parser.add_argument("-td", "--target_dir", help=msg,
                        default="..", type=str)

    msg = "Typ of likelihood calculation. Default: 'trGau'"
    parser.add_argument("-ty", "--type_llh", help=msg,
                        default='trGau', type=str)

    return parser


def parse_args():
    """
    Pass the command line arguments
    (use 'python3 EM_diff_gamma_test.py --help' for a list of available
    arguments).
    """

    parser = my_parser()

    return parser.parse_args()


def main(args):
    seed = args.seed
    N = args.N
    nt = args.nt
    dt = args.dt
    alg_t = args.alg_true
    betg_t = args.betg_true
    alvr_t = args.alvr_true
    betvr_t = args.betvr_true
    alD_t = args.alD_true
    betD_t = args.betD_true
    epsilon = args.epsilon
    save_me = bool(args.sm)
    jitit = bool(args.jitit)
    td = args.target_dir
    reg_exp = np.ones(3) * args.reg_exp
    reg_shift = np.ones(3) * args.reg_shift
    reg_fac = np.ones(3) * args.reg_fac
    reg_func_params = {'reg_exp': reg_exp,
                       'reg_shift': reg_shift,
                       'reg_fac': reg_fac}


    n_therm = args.nth
    nsub_therm = args.nsth
    n_samples = args.ns
    nsub_samples = args.nss

    print(mt.pretty_dict(vars(args)))

    # create required objects from input parameters
    met_params = {'n_therm': n_therm,
                  'nsub_therm': nsub_therm,
                  'n_samples': n_samples,
                  'nsub_samples': nsub_samples}

    dists = ['gamma', 'uniform', 'gamma', 'gamma']  # distribution used
    params = [
        {'shape': alg_t, 'scale': 1 / betg_t},      # gamma
        {'high': 0.0, 'low': 0.0},                  # omega=0 for non-chiral
        {'shape': alvr_t, 'scale': 1 / betvr_t},    # vr
        {'shape': alD_t, 'scale': 1 / betD_t}       # D
        ]

    ss = np.random.SeedSequence(seed)
    ss_children = ss.spawn(2)
    ss_data = ss_children[0]
    ss_EM = ss_children[1]

    # set up file paths
    script_name = 'EM_MHatF_ga3'
    datadir = os.path.join(td, 'data', script_name, str(args.type_llh))
    resultsdir = os.path.join(td, 'results', script_name, str(args.type_llh))
    sampledir = os.path.join(datadir, 'samples')

    args_string = \
        ("seed{!s:_>5.5}dim{}ntj{}nt{}dt{:.3f}" +
         "alg{:.2f}betg{:.2f}alvr{:.2f}betvr{:.2f}alD{:.2f}betD{:.2f}").format(
         seed, 2, N, nt, dt,
         alg_t, betg_t, alvr_t, betvr_t, alD_t, betD_t)

    filename_base = "synthMHatFdata_ga3_{}".format(args_string)
    os.makedirs(datadir, exist_ok=True)
    os.makedirs(resultsdir, exist_ok=True)
    os.makedirs(sampledir, exist_ok=True)

    # check if data has already been calculated
    pickle_files = [fn for fn in os.listdir(resultsdir) if fn.endswith('.pkl')]
    for j in pickle_files:
        with open(os.path.join(resultsdir, j), 'rb') as f:
            loaded_results = pickle.load(f)
            if len(DeepDiff(loaded_results.args_dict, vars(args),
                            exclude_paths=["root['jitit]"])
                   ) == 0:
                print("Results have already been calculated.")
                sys.exit()

    # create data
    # stepsize at least 0.0001 or 100 times smaller than dt.
    intm_steps = max([100, int(dt / 0.0001)])

    print("creating MHatF dataset...")
    ds = cd.equitime_equilength_intChMHatF_data(dists, params, N, nt, dt,
                                                ss=ss_data,
                                                intm_steps=intm_steps)
    print("done")

    # setup model
    model = mh.Model()
    if args.type_llh == 'trGau':
        model.set_mot_model(3, llm.llh_MHat_trGau_core, 'intMHatF_trGau')
    else:
        raise ValueError("Unknown type_llh")

    model.set_heterogeneity_by_name('ga3')
    model.Estep_IS = EM.Estep_IS_gamma3
    model.hm.Mstep = EM.Mstep_gamma3

    # run EM
    theta_ini = np.array(np.ones(model.nhparam, dtype=float))  # hard coded
    outcode, theta, w, v = EM.EM_IS(ss_EM, ds, model, sampledir, get_x0_dxini,
                                    theta_ini, epsilon, met_params, reg_func_params,
                                    jitit,
                                    EM.Hessian_IS_log_gamma3,
                                    save_samples_flag=save_me)

    # print results
    theta_final = theta[-1]
    print("final estimates: {}".format(theta_final))
    print("sigmas Gauss:    {}".format(w))
    print("directions Gauss: \n   {}".format(v))
    print("mean gamma:      {}".format(theta_final[0] / theta_final[1]))
    print("mean vr:         {}".format(theta_final[2] / theta_final[3]))
    print("mean D:          {}".format(theta_final[4] / theta_final[5]))

    # calculate MLE fore each trajectory individually
    print("Calculate MLE for each trajectory individually:")
    individual_estimates = np.zeros((N, 3))
    for i, traj in enumerate(ds):
        print("\tCalculating single point estimate "
              "for trajectory {} of {}".format(i + 1, N),
              end='\r')
        # Likelihood maximization
        bnds = tuple([(1e-4, None)]) * 3
        llh_traj = model.mm.get_curried_llh(traj)
        res = optimize.minimize(lambda x:
                                - llh_traj(x), np.array([alg_t / betg_t,
                                                         alvr_t / betvr_t,
                                                         alD_t / betD_t]),
                                bounds=bnds, options={'disp': False})
        individual_estimates[i] = res.x
    gams_est = individual_estimates[:, 0]
    vrs_est = individual_estimates[:, 1]
    Ds_est = individual_estimates[:, 2]

    # calculate best  guess from est parameter values per traj
    print('')
    print("Calculate hyper parameter estimate from individual MLEs.")
    bgMLE_gams = EM.max_gamma(N, gams_est, np.log(gams_est))
    bgMLE_vrs = EM.max_gamma(N, vrs_est, np.log(vrs_est))
    bgMLE_Ds = EM.max_gamma(N, Ds_est, np.log(Ds_est))
    print("\tgam_al, gam_bet: {}".format(bgMLE_gams))
    print("\tvr_al, vr_bet: {}".format(bgMLE_vrs))
    print("\tD_al, D_bet: {}".format(bgMLE_Ds))

    # calculate the best possible guess from true parameter values
    print("Use latent information to calculate best possible guess.")
    mdds = ds.get_traj_mdds()
    Ds = np.zeros(N)
    vrs = np.zeros(N)
    gams = np.zeros(N)
    for i, mdd in enumerate(mdds):
        gams[i] = mdd['gam']
        vrs[i] = mdd['vr']
        Ds[i] = mdd['D']
    bpg_gams = EM.max_gamma(N, gams, np.log(gams))
    bpg_vrs = EM.max_gamma(N, vrs, np.log(vrs))
    bpg_Ds = EM.max_gamma(N, Ds, np.log(Ds))
    print("\tgam_al, gam_bet: {}".format(bpg_gams))
    print("\tvr_al, vr_bet: {}".format(bpg_vrs))
    print("\tD_al, D_bet: {}".format(bpg_Ds))

    # saving
    pathbase = os.path.join(resultsdir, filename_base)

    results = Results(
        args_dict=vars(args),
        para_names=['gam', 'vr', 'D'],
        thetas_likelihood_EM=theta,
        theta_likelihood=theta[-1],
        v_likelihood=v,
        w_likelihood=w,
        singletrajMLE=np.array([gams_est, vrs_est, Ds_est]).T,
        theta_twostep=np.array([*bgMLE_gams, *bgMLE_vrs, *bgMLE_Ds]),
        para_true=np.array([gams, vrs, Ds]).T,
        theta_fromtrue=np.array([*bpg_gams, *bpg_vrs, *bpg_Ds])
    )

    filepath_pkl = mt.secure_fp(pathbase + 'ns{}.pkl'.format(n_samples))
    filepath_txt = os.path.splitext(filepath_pkl)[0] + '.txt'
    filepath_fig = os.path.splitext(filepath_pkl)[0]

    with open(filepath_pkl, 'wb') as f:
        pickle.dump(results, f)
    with open(filepath_txt, 'w') as f:
        f.write(str(results))

if __name__ == '__main__':
    # obtain program parameters
    args = parse_args()
    main(args)
