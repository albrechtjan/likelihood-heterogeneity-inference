"""Creating samples from a log pdf using a Metropolis Monte Carlo algorithm.
Besides its main argument x, the log pdf additionally accepts a fixed input y.
A thermalization period is implemented.
For higher dimensional distributions Gibbs sampling is used.

January 2022
Jan Albrecht
jan.albrecht@uni-potsdam.de
"""

import numpy as np
import sys


def MonteCarloStep_ND_normal(logp, x, y, dx, xlow, xhigh, rn1s, rn2s):
    """Performs a single Monte Carlo step in N dimensions using a normal
    distribution for proposing a new step.

    Doing Gibbs sampling for the different directions.

    If the proposed step is outside the allowed interval it is folded back
    into the interval.

    Args:
        logp:   function (N array of float) -> float. log of function
                proportional to prob distr.
        x:      N array of float. Current position
        y:      array. Additional fixed input.
        dx:     N array of float. Step sizes, i.e., standard deviation of Gauss
        xlow:   N array of float. Lower end of intervals.
        xhigh:  N array of float. Upper end of intervals.
        rn1s:   N array of float. Random numbers from normal distribution.
        rn2s:   N array of float. Random number from uniform interval [0,1].

    Returns:
        acc:    N array of bool. True if step has been accepted.
        nextx:  N array of float. Next position.
    """
    acc = np.zeros(len(x))
    cur_x = x
    # Gibbs sampling (see Bishop 11.3)
    for i in range(len(x)):
        prop_dx = np.zeros(len(x))
        prop_dx[i] = rn1s[i] * dx[i]
        prop_x = cur_x + prop_dx

        # fold back into interval
        folding_low = 2 * (xlow - prop_x)
        prop_x = prop_x + np.where(prop_x <= xlow, folding_low, 0)
        folding_high = 2 * (xhigh - prop_x)
        prop_x = prop_x + np.where(prop_x >= xhigh, folding_high, 0)
        # excape the unlikely case that we hid the interval bounds
        prop_x = np.where(np.logical_or(folding_low == 0, folding_high == 0),
                          x, prop_x)

        # calculate probability for current and prop position
        if np.any(prop_x == xlow) or np.any(prop_x == xhigh):
            print(prop_x)
            print(x)
            print(prop_dx)
        cur_logp = logp(x, y)
        prop_logp = logp(prop_x, y)
        dp = prop_logp - cur_logp

        # accept or reject step
        if dp >= 0:
            cur_x = prop_x
            acc[i] = 1
        else:
            if dp >= np.log(rn2s[i]):
                cur_x = prop_x
                acc[i] = 1
    return acc, cur_x


def samples_ND_met_therm(MCstep, logp, xlow, xhigh, x, y, dx, n_therm,
                         nsub_therm, rn1s, rn2s):
    """Performs thermalization steps to find good displacement and starting
    point. This version uses a modified cooling version from Arethas jupyter
    notebook from the spring school 2022.

    Args:
        MCstep: function that implements the MC step.
        logp:   function float -> float. log of function
                proportional to prob distr.
        xlow:   N array of float. Lower end of interval.
        xhigh:  N array of float. Upper end of interval.
        x:      N array of float. Initial position
        y:      array. Additional fixed input.
        dx:     N array of float. initial tep size, i.e., width of box
                distribution.
        n_therm:    int. Number of thermalization steps.
        nsub_therm: int. Number of MC substeps in each thermalization step.
        rn1s:       n_therm*nsub_therm x (N + 1) array of float. Random numbers
                    for step.
        rn2s:       n_therm*nsub_therm x (N + 1) array of float. Random numbers
                    for acceptance.

    Returns:
        x:      N array of float. Final position.
        dx:     N array of float. Step size after thermalization.
        hits_tot:   int. Number of accepted displacements during
                    thermalization.
    """
    print("\tusing met_therm")
    r_acc_target = 0.234  # optimal for Gauss proposal
    hits_tot = np.zeros(len(x))
    for i in range(n_therm):
        for j in range(nsub_therm):
            rn1s_ij = rn1s[(i * nsub_therm) + j]
            rn2s_ij = rn2s[(i * nsub_therm) + j]
            acc, x = MCstep(
                logp, x, y, dx, xlow, xhigh, rn1s_ij, rn2s_ij)
            hits_tot += acc

        # step length adjustment
        r_acc_tot = hits_tot / ((i+1) * nsub_therm)
        dx = dx + (dx * (r_acc_tot - r_acc_target) / (i+1))
        # be notified when step size becomes unreasonably large.
        if np.any(dx > 50):
            print("dx>50")
            print(dx, x)
    print("\tdx, x, r_acc_tot")
    print(dx, x, r_acc_tot)
    return x, dx, hits_tot


def samples_ND_met_core(MCstep, logp, xlow, xhigh, x, y, dx, n_samples,
                        nsub_samples, rn1s, rn2s):
    """Core function for MC sampling. Works with N dimensional spaces with N>1.

    Args:
        MCstep: function that implements the MC step.
        logp:   function (N array of float) -> float. log of function
                proportional to prob distr.
        xlow:   N array of float. Lower ends of interval.
        xhigh:  N array of float. Upper ends of interval.
        x:      N array of float. Initial position
        y:      array. Additional fixed input.
        dx:     N array of float. Step sizes, i.e., width of box distribution.
        n_samples:      int. Number of samples.
        nsub_samples:   int. Number of MC substeps in each step.
        rn1s:           n_samples*nsub_samples x (N + 1) array of float.
                        Random numbers from uniform interval [0,1]
        rn2s
    Returns:
        samples: n_samples array of float. Samples drawn ~p
    """
    # initialize array
    samples = np.zeros((n_samples, len(x)))

    for i in range(n_samples):
        # if not ((i+1) % 10):
        #    print(i+1)
        for j in range(nsub_samples):
            rn1s_ij = rn1s[(i * nsub_samples) + j]
            rn2s_ij = rn2s[(i * nsub_samples) + j]
            acc, x = MCstep(
                logp, x, y, dx, xlow, xhigh, rn1s_ij, rn2s_ij)
        samples[i] = x
    return samples


def samples_met_full(MCstepf, thermf, samplef, dim, logp, y, xlow, xhigh, x0,
                     dx_ini, met_param, seed=None):
    """Draws samples from a probability distribution proportional to p
    using a metropolis algorithm. This version works for arbitrary dimensional
    functions, if the appropriate thermf and samplef are inserted.

    The MCstep function receives standard Gaussian random numbers for the step
    and standard uniform random numbers for the acceptance.

    Args:
        MCstepf:function that implements the MC step.
        thermf:   function that implements the thermalization.
        samplef:   function that implements the sampling.
        dim:    dimension of input for logp.
        logp:   function dim array of float -> float. log of function
                proportional to prob distr.
        y:      array. Additional fixed input.
        xlow:  float. Lower boundary of integration interval.
        xhigh: float. Upper boundary of integration interval.
        x0:     float. Starting position.
        dx_ini: float. First guess for step size.
        met_param: dict. Paramters for metropolis algorithm.
        seed: int or SeedSequence. Seed for random number generator.

    Returns:
        samples: met_param['n_samples'] array of floats. Samples drawn from p.
    """
    # create random number generator
    stream = np.random.default_rng(seed)

    # extract paramters for metropolis algorithm
    n_therm = met_param['n_therm']                   # thermalization steps
    nsub_therm = met_param['nsub_therm']            # thermalization substeps
    n_samples = met_param['n_samples']               # samples to draw
    nsub_samples = met_param['nsub_samples']     # substeps between samples

    # thermalization stage
    x = x0.copy()
    dx = dx_ini.copy()
    hits_tot = np.zeros(dim)
    while np.any(hits_tot == 0):
        rn1s = stream.normal(size=(n_therm * nsub_therm, dim))
        rn2s = stream.random(size=(n_therm * nsub_therm, dim))
        x, dx, hits_tot = thermf(
            MCstepf, logp, xlow, xhigh, x, y, dx, n_therm, nsub_therm, rn1s, rn2s)
        if np.any(hits_tot == 0):
            print("rerunning thermalization because no hits were scored. ")
            print(x, dx)
    # assure that thermalization actually did something
    # and that stepsize is reasonable
    assert np.all(x != x0)
    assert np.all(dx != dx_ini)
    if dx[0] > 300.:
        print("step size after thermalization >300, exiting")
        sys.exit()

    # record samples
    rn1s = stream.normal(size=(n_samples * nsub_samples, dim))
    rn2s = stream.random(size=(n_samples * nsub_samples, dim))
    samples = samplef(
        MCstepf, logp, xlow, xhigh, x, y, dx, n_samples, nsub_samples, rn1s, rn2s)

    return samples


def samples_ND_met(N, logp, y, xlow, xhigh, x0, dx_ini, met_param, seed=None):
    """Draws samples from a  higher dimensional probability distribution
    proportional to p using a metropolis algorithm.

    Step size is adjusted during thermalization phase using continuous
    therm2 method.

    Args:
        N:      int. Dimension of the sample space.
        logp:   function (N array of float) -> float. log of function
                proportional to prob distr.
        y:      array. Additional fixed input.
        xlow:  N array of float. Lower bounderies of integration interval.
        xhigh: N array of float. Upper boundaries of integration interval.
        x0:     N array of float. Starting position.
        dx_ini: N array of float. First guess for step size.
        met_param:  dict. Paramters for metropolis algorithm.
        seed: int or SeedSequence. Seed for random number generator.

    Returns:
        samples:    met_param['n_samples'] x N  array of floats.
                    Samples drawn from p.
    """
    return samples_met_full(MonteCarloStep_ND_normal, samples_ND_met_therm,
                            samples_ND_met_core, N,
                            logp, y, xlow, xhigh, x0, dx_ini, met_param,
                            seed)


def EV_samples(samples, f, weights=None):
    """Calculate the expectation value of some function f using samples
    drawn from the corresponding probability distribution.
    f must be vectorizable.

    Args:
        samples: n_samples (x d) array of floats. Samples.
        f:       function d array of floats -> float. Function to be
                 integrated.
        weights: n_samples array of floats. Additional weights.

    Returns:
        ExpVal:  float. The expectation value of f given the samples.
    """
    if samples.ndim == 1:
        samples = np.atleast_2d(samples).T
    n_samples, d = np.shape(samples)
    if weights is None:
        weights = np.ones(n_samples) / n_samples
    f_samples = np.zeros(n_samples)
    f_samples[:] = f(samples.T)
    return np.sum(f_samples * weights)

