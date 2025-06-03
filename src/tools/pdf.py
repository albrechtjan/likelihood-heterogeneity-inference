"""A collection of probability density functions and the Logarithms of them.
All functions take nparam+1 inputs. The first inputs are the input variables of
the PDF. The last input is a list containing the hyperparameters.


December 2021
Jan Albrecht
jan.albrecht@uni-potsdam.de
"""
import numpy as np
from scipy import special


def normal(x, param):
    """Normal prob density func.
    param:
        [0]: mu: the mean.
        [1]: sigma: the standard deviation.
    """
    mu = param[0]
    sigma = param[1]
    prefactor = 1 / np.sqrt(2 * np.pi * sigma**2)
    exponent = -(x - mu)**2 / (2 * sigma**2)
    return prefactor * np.exp(exponent)


def normal_log(x, param):
    """Logarithm of the normal prob density func without constant terms.
    param:
        [0]: mu: the mean.
        [1]: sigma: the standard deviation.
    """
    mu = param[0]
    sigma = param[1]
    num = (x - mu)**2
    den = 2 * sigma**2
    pref = 0.5 * np.log(2 * np.pi * sigma**2)
    return -pref - num / den

def gamma(x, param):
    """
    param:
        [0]: alpha: alpha parameter.
        [1]: beta: beta parameter.
    """
    return np.exp(gamma_log(x, param))


def gamma_cdf(x, param):
    """
        param:
            [0]: alpha: alpha parameter.
            [1]: beta: beta parameter.
    """
    alpha = param[0]
    beta = param[1]
    return special.gammainc(alpha, beta * x)


def gamma_log(x, param):
    """Logarithm of gamma prob density function with constant terms.
    """
    alpha = param[0]
    beta = param[1]
    sum1 = (alpha - 1) * np.log(x)
    sum2 = - beta * x
    sum3 = alpha * np.log(beta) - special.gammaln(alpha)
    res = sum1 + sum2 + sum3
    return res


def exponential(x, param):
    """
    param:
        [0]: x0: scale factor.
    """
    x0 = param[0]
    return (1 / x0) * np.exp(-(1 / x0) * x)


def exponential_log(x, param):
    """Logarithm of exponential prob density function without constant terms.
    """
    x0 = param[0]
    return -(1 / x0) * x


def exponentialgamma(x, y, param):
    """
    param:
        [0]: D0: scale factor of exponential function.
        [1]: alpha: alpha parameter of Gamma distribution.
        [2]: beta: beta parameter of Gamma distribution.
    """
    return exponential(x, param[0:1]) * gamma(y, param[1:])


def exponentialgamma_log(x, y, param):
    return exponential_log(x, param[0:1]) + gamma_log(y, param[1:])


def gammagamma(x, y, param):
    """
    param:
        [0]: alpha: alpha parameter of first Gamma function.
        [1]: beta: beta parameter of second Gamma function.
        [2]: alpha: alpha parameter of second Gamma function.
        [3]: beta: beta parameter of second Gamma function.
    """
    return gamma(x, param[0:2]) * gamma(y, param[2:])


def gammagamma_log(x, y, param):
    return gamma_log(x, param[0:2]) + gamma_log(y, param[2:])

def gamma3(x, y, z, param):
    """
    param:
        [0]: alpha: alpha parameter of first Gamma function.
        [1]: beta: beta parameter of second Gamma function.
        [2]: alpha: alpha parameter of second Gamma function.
        [3]: beta: beta parameter of second Gamma function.
        [4]: alpha: alpha parameter of second Gamma function.
        [5]: beta: beta parameter of second Gamma function.
    """
    return gamma(x, param[0:2]) * gamma(y, param[2:4]) * gamma(z, param[4:])

def gamma3_log(x, y, z, param):
    return (gamma_log(x, param[0:2]) + gamma_log(y, param[2:4])
            + gamma_log(z, param[4:]))


def gamma4(x, y, z, a, param):
    """
    param:
        [0]: alpha: alpha parameter of first Gamma function.
        [1]: beta: beta parameter of second Gamma function.
        [2]: alpha: alpha parameter of second Gamma function.
        [3]: beta: beta parameter of second Gamma function.
        [4]: alpha: alpha parameter of second Gamma function.
        [5]: beta: beta parameter of second Gamma function.
    """
    return (gamma(x, param[0:2]) * gamma(y, param[2:4]) *
            gamma(z, param[4:6]) * gamma(a, param[6:8]))

def gamma4_log(x, y, z, a, param):
    return (gamma_log(x, param[0:2]) + gamma_log(y, param[2:4])
            + gamma_log(z, param[4:6]) + gamma_log(a, param[6:8]))

def m2logn_log(x, y, param):
    xy = np.array([x, y])
    mu = param[0:2]
    Sig = np.array([[param[2], param[4]],
                    [param[4], param[3]]])
    # exponential
    Sig_inv = np.linalg.inv(Sig)
    vec = (np.log(xy).T - mu).T
    exp = -0.5 * np.sum(vec * np.dot(Sig_inv, vec), axis = 0)
    # factor
    sign, logdet = np.linalg.slogdet(Sig)
    fac = - np.log(2 * np.pi) - 0.5 * logdet - np.sum(np.log(xy), axis=0)
    return fac + exp

def m2logn(x, y, param):
    return np.exp(m2logn_log(x, y, param))
