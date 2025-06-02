"""Miscellaneous tools that might come in handy.

February 2022
Jan Albrecht
jan.albrecht@uni-potsdam.de
"""

import os
import numpy as np
from numba import njit
from scipy import special
from dataclasses import dataclass
import argparse

###############################################################################
# KL divergence ###############################################################
def kldiv_gamma(albet1, albet2):
    """KL divergence of two Gamma distributions with parameters albet1 and
    albet2 respectively. KL( Gamma(albet1), Gamma(albet2) ).
    (see https://en.wikipedia.org/wiki/Gamma_distribution#Kullback%E2%80%93Leibler_divergence)

    """
    a1, b1 = albet1
    a2, b2 = albet2
    res = (- special.gammaln(a1) + special.gammaln(a2)
           + a2 * np.log(b1 / b2)
           + (a1 - a2) * special.digamma(a1)
           - (a1 / b1) * (b1 - b2))
    return res

def kldiv_logn(n, theta1, theta2):
    """KL divergence of two multivariate lognormal distributions.
    KL(logn(theta1), logn(theta2))
    theta has the form :
    [*mu, *first diagonal, *second diagonal, ...]
    Arguments:
        n:      int. dimension of argument of lognormal distribution.
        theta1:
        theta2:
    Returns:
        res:  float. KL Divergence
    """
    assert len(theta1) == len(theta2)
    assert len(theta1) == n * (n + 3) // 2
    # reconstruct mu and Sig from theta
    mu1 = theta1[:n]
    mu2 = theta2[:n]
    Sig1 = np.zeros((n,n))
    Sig2 = np.zeros((n,n))
    i = n
    for k in range(n):
        j = i + n-k
        Sig1 += np.diag(theta1[i:j], k = k)
        Sig2 += np.diag(theta2[i:j], k = k)
        if k != 0:
            Sig1 += np.diag(theta1[i:j], k = -k)
            Sig2 += np.diag(theta2[i:j], k = -k)

    # det term
    logdet1 = np.linalg.slogdet(Sig1)[1]
    logdet2 = np.linalg.slogdet(Sig2)[1]
    detterm = - 0.5 * (logdet1 - logdet2)

    # n term
    nterm = - 0.5 * n

    # matrix term
    Sig2inv = np.linalg.inv(Sig2)
    matrixterm = 0.5 * (np.sum(np.diag(np.dot(Sig2inv, Sig1))) +
                        get_me(mu1 - mu2, Sig2inv, mu1 - mu2))

    res = detterm + nterm + matrixterm
    return res

###############################################################################
# data handling ###############################################################
def secure_fp(filepath):
    """Given a filepath, it creates all directories in the path if necessary
    and adds a number such that the given path doesn't exist yet.
    """

    (dirname, filename) = os.path.split(filepath)
    (root, ext) = os.path.splitext(filename)
    os.makedirs(dirname, exist_ok=True)

    ind = 1
    while os.path.exists(filepath):
        newroot = root + '_{}'.format(ind)
        filepath = os.path.join(dirname, newroot + ext)
        ind += 1
    return filepath

@dataclass(frozen=True)
class Results:
    """An improved results class that allows general models.
    """
    args_dict: dict
    para_names: list
    thetas_likelihood_EM: list
    theta_likelihood: np.ndarray
    v_likelihood: np.ndarray
    w_likelihood: np.ndarray
    singletrajMLE: np.ndarray
    theta_twostep: np.ndarray
    para_true: np.ndarray
    theta_fromtrue: np.ndarray

    def __repr__(self):
        return pretty_dict(
            {
                "args_dict": self.args_dict,
                "para_names": self.para_names,
                "para_true": self.para_true,
                "theta_likelihood": self.theta_likelihood,
                "theta_twostep": self.theta_twostep,
                "theta_fromtrue": self.theta_fromtrue,
                "v_likelihood": self.v_likelihood,
                "w_likelihood": self.w_likelihood,
                "thetas_likelihood_EM": self.thetas_likelihood_EM,
                "singletrajMLE": self.singletrajMLE,
            }
        )

def convert(lst, connector):
    """Takes a list of objects and converts them into a string in which the
    objects are conntected by connector.
    """
    strlst = [str(i) for i in lst]
    return connector.join(strlst)

###############################################################################
# Matrix and Vector operations ################################################

def get_me(v1, M, v2):
    """get matrix element <v1|M|v2>.
    The first vector must be given as a ket. Complex conjugation is done in
    this function.
    This function works for sparse matrices as well.

    Arguments:
        v1: N array of complex or float. The first vector as a |ket>|!
        M:  NxN array of complex or float. The matrix.
        v2: N array of complex or float. The second vector as a |ket>!

    Returns:
        me: complex or float. The matrix element.
    """
    assert v1.ndim == 1
    assert v2.ndim == 1
    assert M.ndim == 2

    return np.dot(np.conj(v1), M.dot(v2))

@njit
def get_me_numba(v1, M, v2):
    """get matrix element <v1|M|v2>.
    The first vector must be given as a ket. Complex conjugation is done in
    this function.
    This function works for sparse matrices as well.

    Arguments:
        v1: N array of complex or float. The first vector as a |ket>|!
        M:  NxN array of complex or float. The matrix.
        v2: N array of complex or float. The second vector as a |ket>!

    Returns:
        me: complex or float. The matrix element.
    """
    return np.dot(np.conj(v1), M.dot(v2))


@njit
def abs_v(v, axis=1):
    """Calculates the absolute value of an array of vectors.
    The individual vectors are specified along axis.
    """
    return np.sqrt(np.sum(v**2, axis=axis))


###############################################################################
# misc misc ###################################################################

def chunks(lst, n):
    """Yield successive n-sized chunks from lst. Taken from:
    https://stackoverflow.com/questions/312443/how-do-i-split-a-list-into
    -equally-sized-chunks"""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def strictly_increasing(seq):
    """Checks whether input list is strictly increasing.
    Taken from:
        https://stackoverflow.com/questions/4983258/python-how-to-check-list-monotonicity
    """
    return all(x < y for x, y in zip(seq, seq[1:]))

def pretty_dict(mydict, indent=4, leading_ind = 0):
    """
    Pretty print dictionaries recursively.
    Float values are cut to 4 digits after dot.

    Arguments:
        mydict: dict. A dictionary.
        indent: int. Number of spaces for indent.
        leading_ind: int. Number of extra spaces to include in every line.
    """
    s = ""
    for key, value in mydict.items():
        if type(value) is dict:
            s += " "*(indent + leading_ind) + "{}\n".format(key)
            s += pretty_dict(value, indent, leading_ind + indent)
            s += "\n"
        elif type(value) is float:
            s += " "*(indent + leading_ind) + "{}: {:.4f}\n".format(key, value)
        elif type(value) is np.ndarray:
            s += " "*(indent + leading_ind) + "{}: [\n".format(key, value)
            for i in value:
                s += " " * (indent * 2 + leading_ind) + "{},\n".format(i)
            s += " " * (indent + leading_ind) + "]\n"
        else:
            s += " "*(indent + leading_ind) + "{}: {}\n".format(key, value)
    return s[:-1]


def ellipse(ab, R, c, N=200):
    """Points of an ellipsis with half axes a, b, rotation R and center c.
    If w and v are the eigenvalues and eigenvectors of a covariance matrix of
    a 2D normal distribution and mu the mean, then using ab = sqrt(w), R = v,
    and c = mu will return the one sigma ellipse of the Gaussian.
    Arguments:
        ab: 2 array of floats. Lenghts of half axes of ellipse.
        R:  2 x 2 array of floats. Rotation matrix. det = 1 is not checked.
        c:  2 array of floats.
        N:  int. Number of points to calculate.
    Returns:
        xy: 2 x N array of floats. xy coordinates of ellipse.
    """
    a = ab[0]
    b = ab[1]
    # angle discretization # TODO: adapt to be finer at sharp turns.
    phi = np.linspace(0, 2 * np.pi, N, endpoint=True)
    # get cartesian coordinates
    x = a * np.cos(phi)
    y = b * np.sin(phi)
    xy = np.array([x, y])
    # rotate ellipse
    xy = np.dot(R, xy)
    # shift ellipse
    xy = np.add(c, xy.T).T
    return xy