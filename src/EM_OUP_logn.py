"""Using linear drift, i.e. the OU model:

 dv = - gam v (v**2 - v_r^2) + \\sqrt(2 D) xi

 with lognormal heterogeneity distribution.

May 2025
Jan Albrecht
jan.albrecht@uni-potsdam.de
"""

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
    return np.ones(2) * 2.0, np.ones(2) * 0.5


def my_parser():
    msg = """Parsing arguments from command line.
            """

    parser = argparse.ArgumentParser(msg)

    msg = ("Seed for seed sequence. Default: " +
           "248767013210479189305031509310535398421,")
    parser.add_argument("-s", "--seed", help=msg,
                        default=248767013210479189305031509310535398421,
                        type=int)

    msg = "Number of trajectories. Default: 100"
    parser.add_argument("-N", "--N", help=msg, default=100, type=int)

    msg = "Number of points in time per trajectory. Default: 101"
    parser.add_argument("-nt", "--nt", help=msg, default=101, type=int)

    msg = "Length of time steps. Default: 0.01"
    parser.add_argument("-dt", "--dt", help=msg, default=0.01, type=float)

    msg = ("True mean of gamma parameter. Default: 2.4")
    parser.add_argument("-mug_true", "--mug_true", help=msg,
                        default=2.4, type=float)

    msg = ("True mean of diffusion coefficient. Default: 3.2")
    parser.add_argument("-muD_true", "--muD_true", help=msg,
                        default=3.2, type=float)

    msg = ("True variance of diffusion coefficient. Default: 2.7")
    parser.add_argument("-SigDD_true", "--SigDD_true", help=msg,
                        default=2.7, type=float)

    msg = ("True variance of gamma parameter. Default: 1.9")
    parser.add_argument("-Siggg_true", "--Siggg_true", help=msg,
                        default=1.9, type=float)

    msg = ("True covariance of gamma parameter and diffusion coefficent. "
           + "Default: 1.2")
    parser.add_argument("-SiggD_true", "--SiggD_true", help=msg,
                        default=1.2, type=float)

    msg = ("Exponent of regularization function. Default: 1.5")
    parser.add_argument("-reg_exp", "--reg_exp", help=msg,
                        default=1.5, type=float)

    msg = ("Shift of regularization function. Default: 5.0")
    parser.add_argument("-reg_shift", "--reg_shift", help=msg,
                        default=5.0, type=float)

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

    msg = "Number of samples. Default: 1000"
    parser.add_argument("-ns", "--ns", help=msg,
                        default=1000, type=int)

    msg = "Number of sample sub steps. Default: 10"
    parser.add_argument("-nss", "--nss", help=msg,
                        default=10, type=int)

    msg = "Flag for jitting. Default: True."
    parser.add_argument("-ji", "--jitit", help=msg,
                        default=1, type=int)

    msg = "If True, samples are saved. Default: True."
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
    (use 'python3 EM_OUP_logn.py --help' for a list of available
    arguments).
    """

    parser = my_parser()

    return parser.parse_args()


def main(args):
    # extract and print command line arguments
    seed = args.seed
    N = args.N
    nt = args.nt
    dt = args.dt
    mug_t = args.mug_true
    muD_t = args.muD_true
    Siggg_t = args.Siggg_true
    SigDD_t = args.SigDD_true
    SiggD_t = args.SiggD_true
    epsilon = args.epsilon
    save_me = bool(args.sm)
    jitit = bool(args.jitit)
    td = args.target_dir
    reg_exp = np.ones(2) * args.reg_exp
    reg_shift = np.ones(2) * args.reg_shift
    reg_fac = np.ones(2) * args.reg_fac
    reg_func_params = {'reg_exp': reg_exp,
                       'reg_shift': reg_shift,
                       'reg_fac': reg_fac}

    # hard coding 2 spatial dimensions
    dim = 2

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

    dists = ['multi_lognormal']  # distribution used
    mu_t = np.array([mug_t, muD_t])
    Sig_t = np.array([[Siggg_t, SiggD_t],
                   [SiggD_t, SigDD_t]])
    # ensure positive semidefiniteness
    w = np.linalg.eigvals(Sig_t)
    if not (np.all(np.isreal(w)) and np.all(w >= 0)):
        raise ValueError('Sig is not positive semidefinite')

    params = [
        {'mean': mu_t, 'cov': Sig_t}      # gamma, D
        ]

    ss = np.random.SeedSequence(seed)
    ss_children = ss.spawn(2)
    ss_data = ss_children[0]
    ss_EM = ss_children[1]

    # set up file paths
    script_name = 'EM_OUP_logn'
    datadir = os.path.join(td, 'data', script_name, str(args.type_llh))
    resultsdir = os.path.join(td, 'results', script_name, str(args.type_llh))
    sampledir = os.path.join(datadir, 'samples')

    args_string = \
        ("seed{!s:_>5.5}dim{}ntj{}nt{}dt{:.3f}" +
         "mug{:.2f}muD{:.2f}Siggg{:.2f}SigDD{:.2f}SiggD{:.2f}").format(
         seed, dim, N, nt, dt,
         mug_t, muD_t, Siggg_t, SigDD_t, SiggD_t)

    filename_base = "synthOUPdata_logn_{}".format(args_string)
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
                return 0

    # create data
    # stepsize at least 0.0001 or 100 times smaller than dt.
    intm_steps = max([100, int(dt / 0.0001)])

    print("creating OUP dataset...")
    ds = cd.equitime_equilength_intOUP_data(dists, params, N, nt, dt,
                                            dim=dim,
                                            ss=ss_data,
                                            intm_steps=intm_steps)
    print("done")

    # setup model
    nparam = 2
    model = mh.Model()
    if args.type_llh == 'trGau':
        model.set_mot_model(nparam, llm.llh_OUP_trGau_core, 'intOUP_trGau')
    else:
        raise ValueError("Unknown type_llh")

    model.set_heterogeneity_by_name('m2logn')
    model.Estep_IS = EM.Estep_IS_m2logn
    model.hm.Mstep = EM.Mstep_m2logn

    # run EM
    theta_ini = np.array(np.ones(model.nhparam, dtype=float))  # hard coded
    theta_ini[-1] = 0  # ensure that initial matrix is semi positive definite
    outcode, theta = EM.EM_IS(ss_EM, ds, model, sampledir, get_x0_dxini,
                                    theta_ini, epsilon, met_params, reg_func_params,
                                    jitit,
                                    None, # don't calculate Hessian
                                    save_samples_flag=save_me)

    # print results
    theta_final = theta[-1]
    print("final estimates: {}".format(theta_final))
    print("mean [gamma, D]: \n{}".format(theta_final[0:2]))
    print("Sig:             \n{}".format(np.array([[theta_final[2], theta_final[4]],
                                                   [theta_final[4], theta_final[3]]])))

    # calculate MLE fore each trajectory individually
    print("Calculate MLE for each trajectory individually:")
    individual_estimates = np.zeros((N, model.mm.nparam))
    for i, traj in enumerate(ds):
        print("\tCalculating single point estimate "
              "for trajectory {} of {}".format(i + 1, N),
              end='\r')
        # Likelihood maximization
        bnds = tuple([(1e-4, None)]) * model.mm.nparam
        llh_traj = model.mm.get_curried_llh(traj)
        res = optimize.minimize(lambda x:
                                - llh_traj(x),
                                np.array([np.exp(mug_t + 0.5 * Siggg_t),
                                          np.exp(muD_t + 0.5 * SigDD_t)]),
                                bounds=bnds, options={'disp': False})
        individual_estimates[i] = res.x
    gams_est = individual_estimates[:, 0]
    Ds_est = individual_estimates[:, 1]

    # calculate best  guess from est parameter values per traj
    print('')
    print("Calculate hyper parameter estimate from individual MLEs.")
    log_gamD_est = np.array([np.log(gams_est), np.log(Ds_est)])
    log_gamD2_est = np.array([[np.log(gams_est) * np.log(gams_est),
                               np.log(Ds_est) * np.log(gams_est)],
                              [np.log(Ds_est) * np.log(gams_est),
                               np.log(Ds_est) * np.log(Ds_est)]])
    print(np.shape(log_gamD_est))
    print(np.shape(log_gamD2_est))
    bgMLE_gamsDs = EM.Mstep_m2logn(log_gamD_est, log_gamD2_est)
    print(bgMLE_gamsDs)

    # calculate the best possible guess from true parameter values
    print("Use latent information to calculate best possible guess.")
    mdds = ds.get_traj_mdds()
    Ds = np.zeros(N)
    gams = np.zeros(N)
    for i, mdd in enumerate(mdds):
        gams[i] = mdd['gam']
        Ds[i] = mdd['D']
    log_gamD = np.array([np.log(gams), np.log(Ds)])
    log_gamD2 = np.array([[np.log(gams) * np.log(gams),
                           np.log(Ds) * np.log(gams)],
                          [np.log(Ds) * np.log(gams),
                           np.log(Ds) * np.log(Ds)]])
    bpg_gamsDs = EM.Mstep_m2logn(log_gamD, log_gamD2)
    print(bpg_gamsDs)
    #print("\tgam_al, gam_bet: {}".format(bpg_gams))
    #print("\tD_al, D_bet: {}".format(bpg_Ds))

    # saving
    pathbase = os.path.join(resultsdir, filename_base)

    results = Results(
        args_dict=vars(args),
        para_names=['gam', 'D'],
        thetas_likelihood_EM=theta,
        theta_likelihood=theta[-1],
        v_likelihood=np.zeros((5,5)),
        w_likelihood=np.zeros(5),
        singletrajMLE=np.array([gams_est, Ds_est]).T,
        theta_twostep=np.array([*bgMLE_gamsDs]),
        para_true=np.array([gams, Ds]).T,
        theta_fromtrue=np.array([*bpg_gamsDs])
    )

    filepath_pkl = mt.secure_fp(pathbase + 'ns{}.pkl'.format(n_samples))
    filepath_txt = os.path.splitext(filepath_pkl)[0] + '.txt'

    with open(filepath_pkl, 'wb') as f:
        pickle.dump(results, f)
    with open(filepath_txt, 'w') as f:
        f.write(str(results))

if __name__ == '__main__':
    # obtain program parameters
    args = parse_args()
    main(args)
