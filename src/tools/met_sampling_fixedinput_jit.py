"""Calculation of expectation values using metropolis sampling.
Uses numba for acceleration. Can only take jitted functions as input.
Wraps and jits functions from met_sampling_fixedinput.
Fixed input allows that a single precompilation can be used for different
fixed inputs.

March 2022
Jan Albrecht
jan.albrecht@uni-potsdam.de
"""

from numba import njit

from . import met_sampling_fixedinput as ms

MonteCarloStep_ND_normal = njit(ms.MonteCarloStep_ND_normal)
samples_ND_met_therm = njit(ms.samples_ND_met_therm)
samples_ND_met_core = njit(ms.samples_ND_met_core)

def samples_ND_met(N, logp, y, x_low, x_high, x0, dx_ini, met_param, seed=None):
    """Draws samples from a  higher dimensional probability distribution
    proportional to p using a metropolis algorithm.

    Step size is adjusted during thermalization phase.

    Args:
        N:      int. Dimension of sample space
        logp:   function (N array of float) -> float. log of function
                proportional to prob distr.
        y:      any. Fixed input for logp.
        x_low:  N array of float. Lower bounderies of the integration interval.
        x_high: N array of float. Upper boundaries of the integration interval.
        x0:     N array of float. Starting position.
        dx_ini: N array of float. First guess for step size.
        met_param:  dict. Paramters for metropolis algorithm.
        seed:   int or SeedSequence. Seed for random number generator.

    Returns:
        samples:    met_param['n_samples'] x N  array of floats.
                    Samples drawn from p.
    """
    return ms.samples_met_full(MonteCarloStep_ND_normal, samples_ND_met_therm,
                               samples_ND_met_core, N,
                               logp, y, x_low, x_high, x0, dx_ini, met_param,
                               seed)
