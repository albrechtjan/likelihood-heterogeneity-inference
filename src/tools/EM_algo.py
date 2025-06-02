"""Implements the EM algorithm.

April 2022
Jan Albrecht
jan.albrecht@uni-potsdam.de
"""

import os
import numpy as np
import time
import pickle

from scipy import optimize, special

from dataclasses import dataclass
from numba import njit
from deepdiff import DeepDiff
import tools.misc_tools as mt
import tools.met_sampling_fixedinput as ms
import tools.met_sampling_fixedinput_jit as msj


@dataclass(frozen=True)
class MetadataSampling:
    # data
    ds_mdd: dict
    ntraj: int
    # sampling
    met_params: dict
    met_ss_state: dict
    mm_name: str
    reg_func_params: dict

    def __eq__(self, other):
        return self.equal(other)

    def __repr__(self):
        return mt.pretty_dict(
            {
                "ds_mdd": self.ds_mdd,
                "ntraj": self.ntraj,
                "met_params": self.met_params,
                "met_ss_state": self.met_ss_state,
                "mm_name": self.mm_name,
                "reg_func_params": self.reg_func_params,
            }
        )
    def equal_data(self, other, exclude_ntraj=False):
        if exclude_ntraj is True:
            ex_paths = "root['ntraj']"
            check_ntraj = True
        else:
            ex_paths = ""
            check_ntraj = self.ntraj == other.ntraj
        check_ds = (
                    len(DeepDiff(self.ds_mdd, other.ds_mdd,
                                 exclude_paths=ex_paths)) == 0)
        return (check_ds and
                check_ntraj)

    def equal_sampling_settings(self, other, exclude_n_samples=False):
        if exclude_n_samples is True:
            ex_paths = "root['n_samples']"
        else:
            ex_paths = ""
        check_met_params = (
                len(DeepDiff(self.met_params, other.met_params,
                             exclude_paths=ex_paths)) == 0)
        check_met_ss_state = (
                len(DeepDiff(self.met_ss_state, other.met_ss_state)) == 0)
        check_mm_name = self.mm_name == other.mm_name
        check_reg_func_params = (
                len(DeepDiff(self.reg_func_params,
                             other.reg_func_params)) == 0)
        # print(check_met_params, check_met_ss_state, check_mm_name, check_reg_func_params)
        return (check_met_params and
                check_met_ss_state and
                check_mm_name and
                check_reg_func_params)

    def equal(self, other):
        if type(other) is not MetadataSampling:
            return NotImplemented
        check_data = self.equal_data(other)
        check_sampling_settings = self.equal_sampling_settings(other)

        return (check_data and
                check_sampling_settings)

    def is_subset_of(self, other):
        """
        Checks if the corresponding samples is a subset of the 'other'
        dataset. This means that ntraj as well as ns are smaller than of the
        other dataset.
        """
        if type(other) is not MetadataSampling:
            return NotImplemented
        check_data = self.equal_data(other, exclude_ntraj=True)
        check_sampling_settings = (
            self.equal_sampling_settings(other, exclude_n_samples=True))

        check_ntraj = self.ntraj <= other.ntraj
        check_n_samples = (
                self.met_params['n_samples'] <= other.met_params['n_samples'])
        #print(check_data, check_sampling_settings, check_ntraj, check_n_samples)
        return (check_data and
                check_sampling_settings and
                check_ntraj and
                check_n_samples)

@njit
def reg_func_old(x, reg_exp, reg_shift, reg_fac):
    """Assumes that x is either 1d or 2d"""
    if x.ndim == 1:
        return np.prod(reg_fac / (np.abs(x) ** reg_exp + reg_shift))
    else:
        n, d = x.shape
        res = np.zeros(n, dtype=x.dtype)
        for i in range(n):
            res[i] = np.prod(reg_fac / (np.abs(x[i]) ** reg_exp + reg_shift))
        return res

@njit
def reg_func_1d(x, reg_exp, reg_shift, reg_fac):
    """Regularization function. For each component, the function has a plateau
    of width reg_shift and decays polynomially with x^-reg_exp after that.
    The results for the components are multiplied, reg_fac is an additional
    factor for each component with which they can be weighted with respect
    to each other.

    :param x:
    :param reg_exp:
    :param reg_shift:
    :param reg_fac:
    :return:
    """
    xabs_shift = np.abs(x) - reg_shift
    return np.prod(reg_fac * (
            1 - (
            xabs_shift / (1 + np.abs(xabs_shift)**reg_exp)**(1 / reg_exp)
    )
    )
                   )

@njit
def reg_func(x, reg_exp, reg_shift, reg_fac):
    """Assumes that x is either 1d or 2d"""
    if x.ndim == 1:
        return reg_func_1d(x, reg_exp, reg_shift, reg_fac)
    else:
        n, d = x.shape
        res = np.zeros(n, dtype=x.dtype)
        for i in range(n):
            res[i] = reg_func_1d(x[i], reg_exp, reg_shift, reg_fac)
        return res

@njit
def inv_reg_func(x, reg_exp, reg_shift, reg_fac):
    return 1 / reg_func(x, reg_exp, reg_shift, reg_fac)


###############################################################################
# E and M steps for various distibutions ######################################
def Estep_IS_gamma_n(n, N, samples, weights, hm):
    """E step with importance sampling for the product of n gamma
    distributions.
    ns is the number of samples.

    Arguments:
        n:          int. Number of parameters
        N:          int. Number of trajectories
        samples:    N x ns x n array of float. Parameter samples
        weights:    N x ns array of float. Weights for samples.
        hm:         HeterogeneityModel instance. heterogeneity model

    Returns:
        ExpVals:    n x N array of float. Weighted expectation of x.
        ExpValsLog: n x N array of float. Weighted expectation of log x.
    """
    # setup arrays
    ExpVals = np.zeros((n, N))
    ExpValsLog = np.zeros((n, N))

    if not hm.name == 'ga{}'.format(n):
        raise ValueError(
            "Trying to run a Estep function built for 'ga{}' on " +
            "distribution {}".format(n, hm.name))

    # iterate over trajectories
    for i in range(N):
        traj_samples = samples[i]
        traj_weights = weights[i]
        # calculate approximate expectation values for each para using samples.
        for j in range(n):
            ExpVals[j, i] = (
                ms.EV_samples(traj_samples[:, j],
                                lambda x: x, traj_weights))
            ExpValsLog[j, i] = (
                ms.EV_samples(traj_samples[:, j],
                                lambda x: np.log(x), traj_weights))

    return ExpVals, ExpValsLog

def Estep_IS_gamma2(N, samples, weights, hm):
    return Estep_IS_gamma_n(2, N, samples, weights, hm)

def Estep_IS_gamma3(N, samples, weights, hm):
    return Estep_IS_gamma_n(3, N, samples, weights, hm)

def Estep_IS_gamma4(N, samples, weights, hm):
    return Estep_IS_gamma_n(4, N, samples, weights, hm)

def Estep_IS_mnlogn(n, N, samples, weights, hm):
    """E step with importance sampling for multivariate lognormal distribution
    of n parameters.
    ns is the number of samples.

    Arguments:
        n:          int. Number of parameters
        N:          int. Number of trajectories
        samples:    N x ns x n array of float. Parameter samples
        weights:    N x ns array of float. Weights for samples.
        hm:         HeterogeneityModel instance. heterogeneity model
    Returns:
        ExpValsLog:    n x N array of float. Weighted expectation of Log x.
        ExpValsLog2:   n x n x N array of float. Weighted expectation of
            (log x) (log x)^T.
        """
    ExpValsLog = np.zeros((n, N))
    ExpValsLog2 = np.zeros((n, n, N))
    if not hm.name == 'm{}logn'.format(n):
        raise ValueError(
            "Trying to run a Estep function built for 'm{}logn' on " +
            "distribution {}".format(n, hm.name))

    # iterate over trajectories
    for i in range(N):
        traj_samples = samples[i]
        traj_weights = weights[i]
        # calculate approximate expectation values using samples.
        for j in range(n):
            ExpValsLog[j, i] = (
                ms.EV_samples(traj_samples[:, j],
                              lambda x: np.log(x), traj_weights))
            for k in range(n):
                ExpValsLog2[j, k, i] = (
                    ms.EV_samples(np.log(traj_samples[:, j]) *
                                  np.log(traj_samples[:, k]),
                                  lambda x: x, traj_weights))
    return ExpValsLog, ExpValsLog2

def Estep_IS_m2logn(N, samples, weights, hm):
    return Estep_IS_mnlogn(2, N, samples, weights, hm)

def max_gamma(N, ExpVals, ExpValsLog):
    """MLE of Gamma distribution. This needs the empirical expectations of
    the random variable itself and of its log.

    Arguments:
        N: int. length of arrays.
        ExpVals: N array of floats.
        ExpValsLog: N array of floats.
    Returns:
        theta_new: 2 array of float. MLE for Gamma distribution.
    """
    al_offset = (np.sum(ExpValsLog) / N) - np.log(np.sum(ExpVals) / N)
    if not al_offset < 0:
        RuntimeError("integration inaccuary lead to positive" +
                     " al_offset: {}".format(al_offset))

    al = optimize.bisect(lambda a: special.digamma(a) - np.log(a)
                         - al_offset,
                         a=-1 / (2 * al_offset), b=-1 / al_offset,
                         full_output=False, disp=True)
    bet = al / (np.sum(ExpVals) / N)
    theta_new = np.array([al, bet])
    return theta_new


def Mstep_gamma_n(n, ExpVals, ExpValsLog):
    """M step for n gamma heterogeneity model.

    Arguments:
        n:          int. Number of parameters.
        ExpVals:    n x N array of floats. Expectation values of x
        ExpValsLog: n x N array of flaots. Expectation values of log(x)

    Return:
        theta_new: 6 array of float. The new heterogeneity parameter estimates.
    """
    theta_new = np.zeros(2 * n)
    for j in range(n):
        ind = np.logical_not(np.isnan(ExpValsLog[j]))
        N = np.sum(ind)
        theta_new[2 * j: (2 * j) + 2] = max_gamma(N, ExpVals[j, ind],
                                                  ExpValsLog[j, ind])
    return theta_new

def Mstep_gamma2(ExpVals, ExpValsLog):
    return Mstep_gamma_n(2, ExpVals, ExpValsLog)

def Mstep_gamma3(ExpVals, ExpValsLog):
    return Mstep_gamma_n(3, ExpVals, ExpValsLog)

def Mstep_gamma4(ExpVals, ExpValsLog):
    return Mstep_gamma_n(4, ExpVals, ExpValsLog)

def Mstep_mnlogn(n, ExpValsLog, ExpValsLog2):
    """M step for n gamma heterogeneity model.

    Arguments:
        n:          int. Number of parameters.
        ExpValsLog: n x N array of flaots. Expectation values of log(x)
        ExpValsLog2: n x n x N array of floats. Expectation values of
            (log(x)) (log(x))^T

    Return:
        theta_new: (n + n * (n + 1)/2) array of float. The new heterogeneity parameter estimates.
    """
    ind = np.logical_not(np.any(np.isnan(ExpValsLog2), axis=(0, 1)))
    Neff = np.sum(ind)
    mu = np.sum(ExpValsLog[:, ind], axis = -1) / Neff
    Sig = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            Sig[i,j] = np.sum(ExpValsLog2[i,j, ind]
                              - ExpValsLog[i,ind] * mu[j]
                              - mu[i] * ExpValsLog[j, ind]
                              + mu[i] * mu[j], axis = -1) / Neff
    theta_new = [*mu]
    for i in range(n):
        theta_new.extend(np.diag(Sig, k=i))
    return np.array(theta_new)

def Mstep_m2logn(ExpValsLog, ExpValsLog2):
    return Mstep_mnlogn(2, ExpValsLog, ExpValsLog2)

###############################################################################
# Hessians for various distributions ##########################################
def Hessian_IS_log_gamma_n(n, N, samples, weights, hm, theta):
    """
    """
    H = np.zeros((2 * n, 2 * n))
    if not hm.name == 'ga{}'.format(n):
        raise ValueError("Trying to run a Estep function for 'triple Gamma3'" +
                   " for '{}'".format(hm.name))
    for i in range(N):
        traj_samples = samples[i]
        traj_weights = weights[i]

        for k in range(n):
            j = 2 * k
            H[j:j+2, j:j+2] += Hessian_traj_IS_log_gamma(traj_samples[:, k],
                                                         traj_weights, theta[j:j+2])
    return H

def Hessian_IS_log_gamma2(N, samples, weights, hm, theta):
    return Hessian_IS_log_gamma_n(2, N, samples, weights, hm, theta)

def Hessian_IS_log_gamma3(N, samples, weights, hm, theta):
    return Hessian_IS_log_gamma_n(3, N, samples, weights, hm, theta)

def Hessian_IS_log_gamma4(N, samples, weights, hm, theta):
    return Hessian_IS_log_gamma_n(4, N, samples, weights, hm, theta)


def Hessian_traj_IS_log_gamma(traj_samples, weights, theta):
    """The Hessian matrix of the logarithm of the likelihood function for a
    single trajectory.

    Args:
        traj_samples:   array of floats. Samples drawn ~ p(D | traj_i, theta)
        weights:
        theta:

    Returns:
        H:     2 x 2 array of floats. The Hessian matrix is evaluated at the
               given point and for the given parameters.
    """
    al = theta[0]
    bet = theta[1]

    ExpValX = ms.EV_samples(traj_samples, lambda x: x, weights)
    ExpValLogX = ms.EV_samples(traj_samples, lambda x: np.log(x), weights)
    ExpValXLogX = ms.EV_samples(traj_samples, lambda x: np.log(x)*x, weights)
    ExpValX2 = ms.EV_samples(traj_samples, lambda x: x**2, weights)
    ExpValLogX2 = ms.EV_samples(traj_samples, lambda x: np.log(x)**2, weights)

    c = np.log(bet) - special.digamma(al)
    # a
    Eda = c + ExpValLogX
    # b
    Edb = (al / bet) - ExpValX

    # aa
    Edada = c**2 + (2 * c * ExpValLogX) \
        + ExpValLogX2 - special.polygamma(1, al)
    # ab
    Edadb = (c * (al / bet)) + (ExpValLogX * al / bet)\
        - (c * ExpValX) - ExpValXLogX \
        + (1 / bet)
    # bb
    Edbdb = (al**2 - (2 * al * bet * ExpValX)
             + (bet**2 * ExpValX2) - al) / (bet**2)

    Haa = Edada - (Eda * Eda)
    Hab = Edadb - (Eda * Edb)
    Hbb = Edbdb - (Edb * Edb)

    H = np.array([[Haa, Hab],
                  [Hab, Hbb]])

    return H


###############################################################################
# handling of samples #########################################################
def search_samples(sampledir, metadata, verb=False):
    """Searches for sample files in sampledir that match the info in metadata.
    Also files that have the requested samples as a subset are found.
    If several files with matching args_dict are found, the first result is
    returned and a warning printed.
    If nothing is found, None is returned.

    Arguments:
        sampledir: str. Path to directory.
        metadata:   MetadataEM instance. All metadata
        verb:      Bool. When True, additional info is printed.

    Returns:
        filename_base: str. Root of filename without extension.
    """
    pickle_files = [fn for fn in os.listdir(sampledir) if fn.endswith('.pkl')]
    found_files = []
    for j in pickle_files:
        with open(os.path.join(sampledir, j), 'rb') as f:
            loaded_metadata = pickle.load(f)
        if metadata.is_subset_of(loaded_metadata):
            found_files = [os.path.splitext(j)[0]]
    lff = len(found_files)
    if lff == 0:
        if verb:
            print('found no results for the following metadata:')
            print(metadata)
        return None
    elif lff == 1:
        return found_files[0]
    else:
        print("found more than one matching file:\n" +
              '\n'.join(found_files) +
              '\nreturning only first result.')
        return found_files[0]


def create_samples(ss, ds, model, get_x0_dxini, metadata, jitit=False):
    """Creates samples of parameters following the likelihood of the model
    with trajectory data inserted.
    Arguments:
        ss:     SeedSequence. Seed for randomness.
        ds:     DataSet. Trajectory data.
        model:  Model.
        get_x0_dxini:  func traj -> x0, dx. Initial position and step width
                for MCMC alogrithm.
        metadata: MetadataSampling. Data class containing al metadata.
        jitit: Bool. When True, numba jited version is used.

    Returns:
        samples: ntraj x ns x n array of float. Samples drawn ~ regularized
                    likelihood.

    """
    print(" > Creating samples from parameter space according to likelihood.")
    ntraj = ds.ntraj
    samples = np.zeros((ntraj, metadata.met_params['n_samples'],
                        model.nparam))

    # create target function for sampling
    core_func = model.mm.llh_core
    reg_exp = metadata.reg_func_params['reg_exp']
    reg_shift = metadata.reg_func_params['reg_shift']
    reg_fac = metadata.reg_func_params['reg_fac']
    def mcmc_logp(x, fixed_param):
        dr = fixed_param[:, 1:]
        dt = fixed_param[:, 0]
        # regularization function to make sure sampled function is integrable
        reg = reg_func(x, reg_exp, reg_shift, reg_fac)
        return core_func(dr, dt, x) + np.log(reg)

    # choose jitted or non-jitted sampling functions
    if jitit:
        print("\tRunning jitted MCMC")
        sam = msj
        mcmc_logp = njit(mcmc_logp)
    else:
        print("\tRunning unjitted MCMC")
        sam = ms

    # create samples
    ss_trajs = ss.spawn(ds.ntraj)  # each trajectory receives own SeedSequence
    # iterate over trajectories
    for i, traj in enumerate(ds):
        t0 = time.time()
        print("Sampling from trajectory {} of {}".format(i+1, ntraj))
        print("\t{} data points in trajectory.".format(traj.nt))
        x0, dx_ini = get_x0_dxini(traj)
        # trajectory enters as fixed parameter for target function.
        y = np.concatenate([np.array([traj.dt]).T, traj.dr], axis=1)
        if model.nparam == 1:
            xlow = model.hm.domain_limits[0]
            xhigh = model.hm.domain_limits[1]
            samples[i] = sam.samples_1D_met(mcmc_logp, y, xlow, xhigh, x0,
                                            dx_ini,
                                            metadata.met_params, ss_trajs[i])
        elif model.nparam > 1:
            xlow = model.hm.domain_limits[:, 0]
            xhigh = model.hm.domain_limits[:, 1]
            samples[i] = sam.samples_ND_met(model.nparam, mcmc_logp, y, xlow,
                                            xhigh,
                                            x0, dx_ini,
                                            metadata.met_params, ss_trajs[i])
        else:
            raise ValueError("sampling dimension must be positive integer" +
                             " but is {}".format(model.nparam))
        print("Time needed for sampling: {:.3f}s".format(time.time() - t0))

    return samples


def save_samples(sampledir, filename_base, samples, metadata):
    """Saves samples to file.

    Arguments:
        sampledir:      str. Path to directory where samples are to be stored.
        filename_base:  str. The root of the filename without extension.
        samples:        array of floats. The drawn samples.
        metadata:       MetadataSampling. Data class containing al metadata.

    """
    filepath_pkl = mt.secure_fp(os.path.join(sampledir,
                                             filename_base + '.pkl'))
    filepath_txt = os.path.splitext(filepath_pkl)[0] + '.txt'
    filepath_samples = os.path.splitext(filepath_pkl)[0] + '.npy'
    with open(filepath_pkl, 'wb') as f:
        pickle.dump(metadata, f)
    with open(filepath_txt, 'w') as f:
        f.write(str(metadata))
    np.save(filepath_samples, samples)
    print("Saved samples to {}".format(filepath_pkl))


def load_samples(sampledir, filename_base, metadata):
    """Load samples from file.

    Arguments:
        sampledir:      str. Path to directory where samples are stored.
        filename_base:  str. The root of the filename without extension.
        metadata:       MetadataSampling. Data class containing al metadata.
    """
    filepath_pkl = os.path.join(sampledir, filename_base + '.pkl')
    filepath_samples = os.path.join(sampledir, filename_base + '.npy')

    ns = metadata.met_params["n_samples"]
    ntraj = metadata.ntraj
    with open(filepath_pkl, 'rb') as f:
        l_metadata = pickle.load(f)
    flag = metadata.is_subset_of(l_metadata)
    if flag:
        print(" > loading samples from {}".format(filepath_samples))
        samples = np.load(filepath_samples)
        samples_trunc = samples[:ntraj, :ns]
        return 0, samples_trunc
    else:
        return 1, None


###############################################################################
# expectation-Maximization algorithm
def get_weights(samples, reg_func_params, model, theta):
    """Calculate weights of samples for given theta.
    """
    ntraj, ns, nparam = np.shape(samples)
    assert nparam == model.nparam
    reg_exp = reg_func_params['reg_exp']
    reg_shift = reg_func_params['reg_shift']
    reg_fac = reg_func_params['reg_fac']
    weights = np.zeros((ntraj, ns))
    for i in range(ntraj):
        traj_samples = samples[i]
        # reweighing with test theta pdf and inverse sampling prior
        inv_reg = inv_reg_func(traj_samples, reg_exp, reg_shift, reg_fac)
        trajweights_nonnormalized = (inv_reg *
                                     model.hm.f(*traj_samples.T, theta))
        # weights need to be normalized
        trajweights = (trajweights_nonnormalized /
                       np.sum(trajweights_nonnormalized))
        weights[i] = trajweights

    return weights

def EM_IS_core(theta_ini, samples, model, reg_func_params, epsilon):
    """Core loop of EM algorithm with importance sampling."""
    improvement = float('inf')
    improvements = []
    thetas = [theta_ini]
    theta_old = theta_ini
    ntraj, ns, nparam = np.shape(samples)
    assert nparam == model.nparam
    j = 1
    print("Start EM iterations...")
    while improvement > epsilon:
        # E step
        weights = get_weights(samples, reg_func_params, model, theta_old)
        Exps = model.Estep_IS(ntraj, samples, weights, model.hm)
        # Mstep
        theta_new = model.hm.Mstep(*Exps)
        print("At iteration {}:\n{}".format(j, theta_new))
        # check improvement
        improvement = np.max(np.abs(theta_new - theta_old))
        improvements.append(improvement)
        thetas.append(theta_new)
        theta_old = theta_new
        j += 1
    print("EM algorithm finished.")
    return thetas, weights


def EM_IS(ss, ds, model, sampledir, get_x0_dxini, theta_ini, epsilon,
          alg_params, reg_func_params, jitit=False, Hessian=None, save_samples_flag=True):
    """Implementation of the expectation maximization algorithm with reusing
    samples by reweighing (so-called importance sampling).

    Arguments:
        ss:         SeedSequence.
        ds:         instance of DataSet class.
        model:      instance of Model class.
        sampledir:  str. Path to directory where samples are stored.
        get_x0_dxini: function: trajectory instance -> float, float or
                    array of float, array of float. Choosing initial values
                    for sampling.
        theta_ini:  array of float. List of initial hyperparameters.
        epsilon:    float. Algorithm will stop when improvement falls under
                    this threshold.
        alg_params: dict. Parameters for metropolis algorithm.
        reg_func_params: dict.
        jitit: bool. Whether to use jitted functions for MCMC.
        Hessian:    function. Calculation of Hessian from samples.
        save_samples_flag: bool. If True, samples are saved to sampledir.

    Returns:
        outcode:    int - return code of metropolis
        thetas:     array. Evolution of hyperparameters estimates.

        only when Hessian is not None:
        stds:       nhparam array bof float. Standard deviations of
                    approximated Gauss.
        v:          nhparam x nhparam array of float. Columns are Eigenvectors
                    of approximated Hessian corresponding to stds.
    """
    # create metadata opbject for sampling
    if type(ss) is int:
        ss = np.random.SeedSequence(ss)
    metadata = MetadataSampling(
        ds_mdd=ds.mdd,
        ntraj=ds.ntraj,
        met_params=alg_params,
        met_ss_state=ss.state,
        reg_func_params=reg_func_params,
        mm_name=model.mm.name
        )
    # load or generate samples
    filename_base = search_samples(sampledir, metadata)
    if filename_base is not None:
        flag, samples = load_samples(sampledir, filename_base, metadata)
    else:
        samples = create_samples(ss, ds, model, get_x0_dxini, metadata, jitit)
        filename_base = metadata.mm_name + '_dataname-' + \
            metadata.ds_mdd['ds_name'] + \
            '_ntraj{}'.format(ds.ntraj)
        if save_samples_flag is True:
            save_samples(sampledir, filename_base, samples, metadata)
    nansum = np.sum(np.isnan(samples))
    if nansum > 0:
        print('Warning: There are {} NaN values in samples.'.format(nansum))

    # run EM algorithm
    thetas, weights = EM_IS_core(theta_ini, samples, model, reg_func_params, epsilon)

    # calculate Hessian if requested
    if Hessian is None:
        return 0, np.array(thetas)
    else:
        H = Hessian(ds.ntraj, samples, weights, model.hm, thetas[-1])
        print(H)
        w, v = np.linalg.eigh(H)
        stds = 1 / np.sqrt(-w)
        return 0, thetas, stds, v
