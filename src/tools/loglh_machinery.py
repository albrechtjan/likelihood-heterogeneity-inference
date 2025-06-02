"""Machinery for likelihood calculation using the transformed Gauss
approximation.

Jan Albrecht
jan.albrecht@uni-potsdam.de
January 2023
"""

import numpy as np
from numba import njit
from . import misc_tools as mt
from . import pdf_jit as pdf
from functools import lru_cache
from math import erf, lgamma


###############################################################################
# transformed Gaussian method #################################################
@njit
def get_Q(dr, dt, f_func, param):
    Vs = (dr.T / dt).T
    tau = dt[0]
    DVs = Vs[1:] - Vs[:-1]
    f_func_all = f_func(Vs, param)
    vecs = DVs - 0.5 * (f_func_all[1:] + f_func_all[:-1]) * tau
    return vecs


# Toeplitz inversion
@njit
def inv_Toep_core(N, a, b):
    """This is faster.
    """
    discrete_cos_sums = (
        np.sum(
            np.cos(
                np.outer(
                    np.arange(2 * (N+1)),
                    np.arange(1, N+1)
                ) * np.pi / (N+1)
            ) /
            (a + 2 * b * np.cos(
                np.outer(
                    np.ones(2 * (N+1)),
                    np.arange(1, N+1)
                ) * np.pi / (N+1)
            )
            ),
            axis=1))
    Hinv = np.zeros((N, N))
    for n in np.arange(1, N+1):
        for m in np.arange(1, N+1):
            d = np.abs(n-m)
            s = n+m
            Hinv[n-1, m-1] = (1 / (N+1)) * (discrete_cos_sums[d] -
                                            discrete_cos_sums[s])
    return Hinv


@lru_cache
def inv_Toep(N, a, b):
    """Inverse of a tridiagonal symmetric Toeplitz matrix.
    The matrix entries are a on the diagonal, b on the first off-diagonal and
    0 everywhere else.
    This result is exact up to numerical errors.
    The cache is needed because this function will be called many times
    when calculating the likelihood for many parameter combinations.
    """
    #print('calc Toeplitz')
    if N > 30000:
        raise ValueError("Hinv shoudn't exceed single digit GB in size.")
    Hinv = inv_Toep_core(N, a, b)
    return Hinv


def logdet_Toep(N, a, b):
    """The logarithm of the determinant of a tridiagonal symmetric NxN Toeplitz
    matrix.
    The matrix entries are
        * a on the diagonal
        * b on the first off-diagonal and
        * 0 everywhere else.
    This result is exact up to numerical errors.
    See http://dx.doi.org/10.1016/j.camwa.2012.11.001 .
    """
    i = np.arange(1, N + 1)
    lambda_i = a + 2 * b * np.cos(i * np.pi / (N + 1))
    res = np.sum(np.log(lambda_i))
    return res


def log_pQ_invToep(Q, var):
    n, dim = np.shape(Q)
    exp_term = 0
    Hinv = inv_Toep(n, 4 / 6, 1 / 6)
    for d in range(dim):
        exp_term += mt.get_me_numba(Q[:, d], Hinv, Q[:, d]) / (2 * var)

    log_norm = (0.5 * dim * n * np.log(2 * np.pi * var)
                + 0.5 * dim * logdet_Toep(n, 4 / 6, 1 / 6))

    res = -exp_term - log_norm
    return res


# sequential
@njit
def log_pQ_seq_1d(Q, var):
    beta = -2 + np.sqrt(3)
    log_p1 = pdf.normal_log(Q[0], [0, np.sqrt(var * 4 / 6)])
    n = len(Q)

    log_ps = np.zeros(n)
    mus = np.zeros(n)
    sig2s = np.zeros(n)
    log_ps[0] = log_p1

    for i in range(1, n):
        mus[i] = beta * ((1 - beta**(2 * i)) /
                         (1 - beta**(2 * (i + 1)))) * (mus[i-1] - Q[i-1])
        sig2s[i] = var * (-1 / beta) * ((1 - beta**(2 * (i + 2))) /
                             (1 - beta**(2 * (i + 1)))) / 6
        log_ps[i] = pdf.normal_log(Q[i], [mus[i], np.sqrt(sig2s[i])])

    return np.sum(log_ps)

@njit
def log_pQ_seq(Q, var):
    n, dim = np.shape(Q)
    res = 0
    for d in range(dim):
        res += log_pQ_seq_1d(Q[:, d], var)
    return res


###############################################################################
# llh core functions

## Chiral Mexican Hat #########################################################
@njit
def f_func_ChMHat(Vs, param):
    """
    V needs to be 2D array with first index time and second index components.
    """
    isz = np.array([[0, -1],
                    [1, 0]])
    gam, om, vr, D = param
    Ndiff, dim = np.shape(Vs)
    Vabs = np.reshape(mt.abs_v(Vs), (Ndiff, 1))
    return - gam * Vs * (Vabs**2 - vr**2) + np.dot(om * isz, Vs.T).T


@njit
def log0_ChMHat(Vabs0, param):
    gam, om, vr, D = param
    a = gam / (4 * 2 * D)
    b = vr ** 2 * gam / (2 * 2 * D)
    logp0 = (- a * Vabs0 ** 4 + b * Vabs0 ** 2  # exponential
             - ((b ** 2 / (4 * a))  # normalization
                + np.log(1 + erf(b / (2 * np.sqrt(a))))
                - 0.5 * np.log(a)
                )
             )
    return logp0


@njit
def logjacdet_ChMHat(Vabs, tau, param):
    """This function is valid for 2 spatioal dimensions."""
    gam, om, vr, D = param
    logjacdet = np.sum(np.log(np.abs(
        1 + gam * tau * (2 * Vabs[1:] ** 2 - vr ** 2)
        + 0.25 * gam ** 2 * tau ** 2 * (3 * Vabs[1:] ** 2 - vr ** 2) *
        (Vabs[1:] ** 2 - vr ** 2)
        + 0.25 * (om * tau) ** 2)))
    return logjacdet

@njit
def llh_ChMHat_trGau_core(dr, dt, param):
    """Log-likelihood calculation with transformed Gaussian method for
    Chiral Mexican hat model.
    The pdf for the first dV is approximated by the pdf for the first dv.
    This function works for 2 spatial dimensions.
    """
    gam, om, vr, D = param
    Vs = (dr.T / dt).T
    Vabs = mt.abs_v(Vs)
    tau = dt[0]

    # stationary distribution
    logp0 = log0_ChMHat(Vabs[0], param)

    Q = get_Q(dr, dt, f_func_ChMHat, param)

    gauss_term = log_pQ_seq(Q, 2 * D * tau)

    logjacdet = logjacdet_ChMHat(Vabs, tau, param)

    res = (logp0                                # stationary distribution
           + gauss_term                         # gauss term
           + logjacdet                          # jacobi determinant
           )
    return res


## Mexican Hat ################################################################
@njit
def llh_MHat_trGau_core(dr, dt, param):
    """"Log-likelihood calculation with transformed Gaussian method for
    Mexican hat model.
    The pdf for the first dV is approximated by the pdf for the first dv.
    This function works for 2 spatial dimensions."""
    # model is equivalent to ChMHat with om set to 0
    gam, vr, D = param
    om = 0
    param_ChMhat = [gam, om, vr, D]
    res = llh_ChMHat_trGau_core(dr, dt, param_ChMhat)
    return res



## OUP ########################################################################
@njit
def f_func_OUP(Vs, param):
    """
    V needs to be 2D array with first index time and second index components.
    """
    gam, D = param
    return - gam * Vs

@njit
def log0_OUP(Vs0, param):
    gam, D = param
    log0 = np.sum(- Vs0 ** 2 / (2 * D / gam)
           - 0.5 * np.log(2 * np.pi * D / gam))
    return log0

@njit
def logjacdet_OUP(Vs, tau, param):
    gam, D = param
    Ndiff, dim = np.shape(Vs)
    N2diff = Ndiff - 1
    logjacdet = dim * N2diff * np.log(1 + 0.5 * gam * tau)
    return logjacdet

@njit
def llh_OUP_trGau_core(dr, dt, param):
    """Log-likelihood calculation with transformed Gaussian method for
    OUP model.
    The pdf for the first dV is approximated by the pdf for the first dv.
    This function works for 1D and 2D.
    """
    gam, D = param
    Vs = (dr.T / dt).T
    tau = dt[0]

    # stationary distribution
    logp0 = log0_OUP(Vs[0], param)

    Q = get_Q(dr, dt, f_func_OUP, param)
    gauss_term = log_pQ_seq(Q, 2 * D * tau)

    logjacdet = logjacdet_OUP(Vs, tau, param)

    res = (logp0                                # stationary distribution
           + gauss_term                         # gauss term
           + logjacdet                             # jacobi determinant
           )
    return res


## frac poly ##################################################################
@njit
def f_func_FrPoly(Vs, param):
    """
    V needs to be 2D array with first index time and second index components.
    """
    Ndiff, dim = np.shape(Vs)
    Vabs = np.reshape(mt.abs_v(Vs), (Ndiff, 1))
    gam, kap, D = param

    return - gam * Vs * Vabs**(kap -1)

@njit
def log0_FrPoly(Vabs0, param):
    """stationary distribution in two spatial dimensions."""
    gam, kap, D = param
    a = gam / ((kap + 1) * D)
    exponent = - a * Vabs0**(kap + 1)
    logN = (- (2 / (kap + 1)) * np.log(a) + lgamma(2 / (kap + 1))
         - np.log(kap + 1) + np.log(2 * np.pi))
    return exponent - logN


@njit
def logjacdet_FrPoly(Vabs, tau, param):
    gam, kap, D = param
    gt = gam * tau
    res = np.sum(
        np.log(1
               + (1 + 0.5 * (kap - 1)) * gt * Vabs[1:]**(kap -1)
               + 0.25 * kap * gt**2 * Vabs[1:]**(2 * (kap - 1)))
    )
    return res

@njit
def llh_FrPoly_trGau_core(dr, dt, param):
    """Log-likelihood calculation with transformed Gaussian method for
    fractional polynomial model.
    The pdf for the first dV is approximated by the pdf for the first dv.
    This function works for 2D.
    """
    gam, kap, D = param
    Vs = (dr.T / dt).T
    Vabs = mt.abs_v(Vs)

    tau = dt[0]

    # stationary distribution
    logp0 = log0_FrPoly(Vabs[0], param)

    Q = get_Q(dr, dt, f_func_FrPoly, param)

    gauss_term = log_pQ_seq(Q, 2 * D * tau)

    logjacdet = logjacdet_FrPoly(Vabs, tau, param)

    res = (logp0  # stationary distribution
           + gauss_term  # gauss term
           + logjacdet  # jacobi determinant
           )

    return res