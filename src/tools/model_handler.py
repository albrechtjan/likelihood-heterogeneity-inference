"""Manages the model.

April 2022
Jan Albrecht
jan.albrecht@uni-potsdam.de
"""
import numpy as np
from numba import njit

from . import pdf as pdf


class Model:
    """Class holding the model
        holds an instance of  MotilityModel and an instance of
        HeterogeneityModel.
    Attributes:

    """
    def __init__(self):
        self.mm = None          # motility model
        self.hm = None          # heterogeneity model
        self._nparam = 0        # number of parameters of motility model
        self._nhparam = 0       # number of hyper parameters
        self.Estep = None       #
        self.Estep_IS = None

    def nparam():
        doc = "The number of parameters in the model."
        def fget(self):
            return self._nparam
        def fset(self, value):
            if self.nparam == 0:
                self._nparam = value
            else:
                if not self.nparam == value:
                    raise ValueError(
                        "Trying to set nparam to " +
                        "{} but number of parameters is already set to {}".format(
                        value, self.nparam
                                    ))
        return locals()
    nparam = property(**nparam())

    def nhparam():
        doc = "The number of hyper parameters in the model."
        def fget(self):
            return self._nhparam
        def fset(self, value):
            if self.nhparam == 0:
                self._nhparam = value
            else:
                if not self.nhparam == value:
                    raise ValueError(
                        "Trying to set nhparam to " +
                        "{} but number of hyperparameters is already set to {}".format(
                        value, self.nhparam
                    ))
        return locals()
    nhparam = property(**nhparam())

    # methods for setting motiliy models
    def set_mot_model(self, nparam, llh_core, name):
        """ Sets the motility model.

        Arguments:
            nparam: int.
            llh_core:
            name: string. name of the model.
        """
        if self.mm is not None:
            raise Exception("Motility model is being set to {} from {}.".format(
                    name, self.hm.f_name))
        self.mm = MotilityModel(nparam, llh_core, name)

    # methods for setting parameter distribution.
    def set_heterogeneity_by_name(self, name):
        """Set parameter distribution function choosing from a set of
        pre-defined names.
        """
        if self.hm is not None:
            raise Exception("Parameter distribution is being set to {} from {}.".format(
                    name, self.hm.f_name))

        if name == 'single Gauss':
            nparam = 1
            nhparam = 2
            self.hm = HeterogeneityModel(nparam, nhparam, pdf.normal, name)
            self.hm.logf = pdf.normal_log
            self.hm.domain_limits = np.array([0, np.inf])
            self.nparam = nparam
            self.nhparam = nhparam

        elif name == 'single Gamma':
            nparam = 1
            nhparam = 2
            self.hm = HeterogeneityModel(nparam, nhparam, pdf.gamma, name)
            self.hm.logf = pdf.gamma_log
            self.hm.domain_limits = np.array([0, np.inf])
            self.nparam = nparam
            self.nhparam = nhparam

        elif name == 'single Exponential':
            nparam = 1
            nhparam = 1
            self.hm = HeterogeneityModel(nparam, nhparam, pdf.exponential,
                                         name)
            self.hm.logf = pdf.exponential_log
            self.hm.domain_limits = np.array([0, np.inf])
            self.nparam = nparam
            self.nhparam = nhparam

        elif name == 'double Exponential Gamma':
            nparam = 2
            nhparam = 3
            self.hm = HeterogeneityModel(nparam, nhparam,
                                         pdf.exponentialgamma, name)
            self.hm.logf = pdf.exponentialgamma_log
            self.hm.domain_limits = np.array([[0, np.inf], [0, np.inf]])
            self.nparam = nparam
            self.nhparam = nhparam

        elif name == 'ga2':
            nparam = 2
            nhparam = 4
            self.hm = HeterogeneityModel(nparam, nhparam, pdf.gammagamma, name)
            self.hm.logf = pdf.gammagamma_log
            self.hm.domain_limits = np.array([[0, np.inf], [0, np.inf]])
            self.nparam = nparam
            self.nhparam = nhparam

        elif name == 'ga3':
            nparam = 3
            nhparam = 6
            self.hm = HeterogeneityModel(nparam, nhparam, pdf.gamma3, name)
            self.hm.logf = pdf.gamma3_log
            self.hm.domain_limits = np.array([[0, np.inf], [0, np.inf],
                                              [0, np.inf]])
            self.nparam = nparam
            self.nhparam = nhparam

        elif name == 'ga4':
            nparam = 4
            nhparam = 8
            self.hm = HeterogeneityModel(nparam, nhparam, pdf.gamma4, name)
            self.hm.logf = pdf.gamma4_log
            self.hm.domain_limits = np.array([[0, np.inf], [0, np.inf],
                                              [0, np.inf], [0, np.inf]])
            self.nparam = nparam
            self.nhparam = nhparam

        elif name == 'm2logn':
            nparam = 2
            nhparam = 5
            self.hm = HeterogeneityModel(nparam, nhparam, pdf.m2logn, name)
            self.hm.logf = pdf.m2logn_log
            self.hm.domain_limits = np.array([[0, np.inf], [0, np.inf]])
            self.nparam = nparam
            self.nhparam = nhparam


        else:
            print("Name '{}' not found. "
                  "Heterogeneity model not set.".format(name))

    def set_para_dist(self, nparam, nhparam, func, name):
        """Sets the parameter distribution
        """
        if self.hm is not None:
            raise Exception("Parameter distribution must not be changed".format(
                    name, self.hm.f_name))
        self.hm = HeterogeneityModel(nparam, nhparam, func, name)
        self.nparam = nparam
        self.nhparam = nhparam


class MotilityModel:
    """Class holding the log likelihood of the motility model
    log P(traj|params).
    The probability of a trajectory is defined as the probability of the
    sequence of data points {r_i, t_i}_{i in 1...N}.

    Attributes:
        nparam: int. Number of parameters of the model.
        llh_core: func: dr, dt , array of float -> float. The probability of
                a sequence of datapoints given parameters. This defines the
                model.
        name: str. The name of the model.
    """
    def __init__(self, nparam, llh_core, name='nn', rdep = False):
        if not (isinstance(nparam, int) and nparam >= 1):
            raise ValueError("nparam must be integer >=1 but is {}".format(nparam))
        self._nparam = nparam
        self._rdep = rdep
        self.llh_core = llh_core
        self._name = name

    def nparam():
        doc = "Number of arguments of llh."
        def fget(self):
            return self._nparam
        return locals()
    nparam = property(**nparam())

    def llh_core():
        doc = ("log-likelihood  as a function of (r), dr, dt, and params."
               "To be used in jitted algorithms."
               "Dependence on r only if self._rdep is True.")
        def fget(self):
            return self._llh

        def fset(self, func):
            if not hasattr(func, '__call__'):
                raise ValueError('func argument is not callable.')
            self._llh = func
        return locals()
    llh_core = property(**llh_core())

    def llh():
        doc = ("log-likelihood  as a function of traj and params.")
        def fget(self):
            if self._rdep:
                def llh_traj(traj, param):
                    r = traj.r
                    dr = traj.dr
                    dt = traj.dt
                    return self.llh_core(r, dr, dt, param)
            else:
                def llh_traj(traj, param):
                    dr = traj.dr
                    dt = traj.dt
                    return self.llh_core(dr, dt, param)

            return llh_traj
        return locals()
    llh = property(**llh())

    def get_curried_llh(self, traj, jitit=False):
        """Returns the likelihood function with the given trajectory plugged
        in such that the returned function only depends on param."""
        dr = traj.dr
        dt = traj.dt
        core_func = self.llh_core
        def llh_curried_traj(param):
            return core_func(dr, dt, param)
        if jitit:
            llh_curried_traj = njit(llh_curried_traj)
        return llh_curried_traj

    def name():
        doc = "The name of the g function."
        def fget(self):
            return self._name
        def fset(self, value):
            if not isinstance(value, str):
                ValueError("name must be string but is of type {}".format(type(value)))
            if ' ' in value:
                ValueError("name '{}' must not contain spaces.".format(value))
            self._name = value
        return locals()
    name = property(**name())


class HeterogeneityModel:
    """Class holding the parameter distribution.
    # TODO: detect mismatch of nparam, nhparam and number of arguments of
    functions.
    Arguments:
        nparam: int. The dimension of the

    Attributes:
        nparam:     int. Number of parameters.
        nhparam:    int. Number of hyper parameters.
        name:     str. Name of the function.
        f:          func float (, ...), array of float -> float. The pdf of the
                    parameters. The first inputs are the parameters while
                    the last input is an array of hyperparameters.
        domain_limits
        Mstep:
    """
    def __init__(self, nparam, nhparam, f, name='nn'):
        if not (isinstance(nparam, int) and nparam >= 1):
            raise ValueError("nparam must be integer >=1 but is {}".format(nparam))
        if not (isinstance(nhparam, int) and nparam >= 1):
            raise ValueError("nhparam must be integer >=1 but is {}".format(nparam))
        self._nparam = nparam        # number of parameters
        self._nhparam = nhparam      # number of hyper parameters
        self.f = f
        self.name = name
        self.domain_limits = None
        self.Mstep = None


    def nparam():
        doc = "Number of arguments of PDF."
        def fget(self):
            return self._nparam
        return locals()
    nparam = property(**nparam())

    def nhparam():
        doc = "Number of (hyper)parameters of the PDF."
        def fget(self):
            return self._nhparam
        return locals()
    nhparam = property(**nhparam())

    def name():
        doc = "The name of the parameter probability density function."
        def fget(self):
            return self._name

        def fset(self, value):
            if not isinstance(value, str):
                ValueError("name must be string but is of type {}".format(
                    type(value)))
            if ' ' in value:
                ValueError("name '{}' must not contain spaces.".format(value))
            self._name = value

        return locals()
    name = property(**name())

    def f():
        doc = "The probability density function."
        def fget(self):
            return self._f

        def fset(self, func):
            if not hasattr(func, '__call__'):
                raise ValueError('func argument is not callable.')
            self._f = func
        return locals()
    f = property(**f())
