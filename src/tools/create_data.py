"""Creates synthetic test data of diffusing particles with random diffusion
coefficient.

Processes always take a stream as input.

December 2021
Jan Albrecht
jan.albrecht@uni-potsdam.de
"""

import numpy as np
from . import data_handler as dh
from numba import njit

###############################################################################
# basic processes #############################################################


def BM(stream, ts, x0=0):
    """Simulates one dimensional discrete Brownian motion for times
    given in ts.
    The steps are drawn from a standard Gaussian distribution and scaled by
    sqrt(dt)
    Args:
        stream: random number generator.
        ts:     array of float. The times at which to return the position.
        x0:     float. Initial position.
    """
    xs = np.zeros(len(ts))
    xs[0] = x0
    dts = ts[1:] - ts[:-1]
    xs[1:] = np.cumsum(stream.normal(loc=0, scale=1, size=len(ts) - 1)) \
        * np.sqrt(dts)

    return xs


@njit
def OUP_core(xs, dts, rands, gamma, D):
    """Core loop of OUP simulation.
    """
    # iterate over time steps
    for i, dt in enumerate(dts):
        xs[i+1] = xs[i] * np.exp(-gamma * dt) + \
                 rands[i] * np.sqrt((D / gamma) *
                                    (1 - np.exp(-2 * gamma * dt)))
    return xs


def OUP(stream, gamma, D, ts, x0=0):
    """Simulates an Ornstein Uhlenbeck process which follows the SDE
    dX = -gamma X dt + sqrt(2D) dB(t)
    where B(t) is Brownian motion.
    Args:
        stream: random number generator.
        gamma:  float. The gamma parameter of the SDE.
        D:      float. Diffusion.
        ts:     array of float. The points in time at which to return process.
        x0:     float. Initial position.

    Returns:
        xs:     array of floats. The simulated realization of the OUP.
    """
    # setup arrays
    dts = ts[1:] - ts[:-1]
    xs = np.zeros_like(ts)
    xs[0] = x0
    # create randomness
    rands = stream.normal(size=np.shape(dts))
    # run loop over time steps.
    xs = OUP_core(xs, dts, rands, gamma, D)

    return xs


@njit
def FrPolyM_IT_core(xs, dts, rands, gam, D, kap):
    """Core loop of Fractional Polynomial model simulation
    """
    for i, dt in enumerate(dts):
        xmod = np.sqrt(np.sum(xs[i]**2))
        # prevent xmod=0 bug
        if xmod == 0:
            xmodkap = 0
        else:
            xmodkap = xmod**(kap-1)
        xs[i+1, :] = xs[i, :] * (1 - xmodkap * gam * dt) + \
            np.sqrt(2 * D * dt) * rands[i, :]
    return xs


def FrPolyM_IT(stream, gam, D, ts, dim=2, kap=1, x0=None):
    """Simulates a process according to the Squared model which has the SDE
    d vec(X) = -gam |vec(X)|**(kap - 1) vec(X) dt + sqrt{2D} *d vec(B(t)) .
    This method uses Ito Taylor expansion to first order to simulate the
    process.
    """
    # setup arrays
    dts = ts[1:] - ts[:-1]
    xs = np.zeros((len(ts), dim))
    if x0 is None:
        x0 = np.zeros(dim)
    xs[0] = x0
    # create randomness
    rands = stream.normal(size=np.shape(xs))
    xs = FrPolyM_IT_core(xs, dts, rands, gam, D, kap)
    return xs


@njit
def ChOUPM_IT_core(xs, dts, rands, gam, om, D):
    """
    """
    # create matrix
    Gam = np.array([[gam, om],
                    [-om, gam]])
    for i, dt in enumerate(dts):

        xs[i+1, :] = np.dot(np.identity(2) - Gam * dt, xs[i, :]) + \
                            np.sqrt(2 * D * dt) * rands[i, :]
    return xs


def ChOUPM_IT(stream, gam, om, D, ts, x0=None):
    """
    """
    # setup arrays
    dts = ts[1:] - ts[:-1]
    xs = np.zeros((len(ts), 2))
    if x0 is None:
        x0 = np.zeros(2)
    xs[0] = x0
    # create randomness
    rands = stream.normal(size=np.shape(xs))
    xs = ChOUPM_IT_core(xs, dts, rands, gam, om, D)
    return xs


@njit
def ChMHatM_IT_core(xs, dts, rands, gam, om, vr, D):
    """
    """
    # create matrix
    isz = np.array([[0, -1],
                    [1, 0]])
    for i, dt in enumerate(dts):
        xmod = np.sqrt(np.sum(xs[i]**2))
        xs[i+1, :] = (xs[i, :] * (1 - (xmod**2 - vr**2) * gam * dt)
                      + np.dot(om * dt * isz, xs[i, :])
                      + np.sqrt(2 * D * dt) * rands[i, :]
                      )
    return xs


def ChMHatM_IT(stream, gam, om, vr, D, ts, x0=None):
    """
    """
    # setup arrays
    dts = ts[1:] - ts[:-1]
    xs = np.zeros((len(ts), 2))
    if x0 is None:
        x0 = np.zeros(2)
    xs[0] = x0
    # create randomness
    rands = stream.normal(size=np.shape(xs))
    xs = ChMHatM_IT_core(xs, dts, rands, gam, om, vr, D)
    return xs


@njit
def MHatHO_IT_core(xs, vs, dts, rands, gam, vr, k, D):
    """
    """
    for i, dt in enumerate(dts):
        vmod = np.sqrt(np.sum(vs[i]**2))
        vs[i+1, :] = (vs[i, :] * (1 - (vmod**2 - vr**2) * gam * dt)
                      - k * xs[i, :] * dt
                      + np.sqrt(2 * D * dt) * rands[i, :]
                      )
        xs[i+1, :] = xs[i, :] + vs[i, :] * dt
    return xs, vs


def MHatHO_IT(stream, gam, vr, k, D, ts, v0=None, x0=None):
    """
    """
    # setup arrays
    dts = ts[1:] - ts[:-1]
    xs = np.zeros((len(ts), 2))
    vs = np.zeros((len(ts), 2))
    if x0 is None:
        x0 = np.zeros(2)
    if v0 is None:
        v0 = np.zeros(2)
    xs[0] = x0
    vs[0] = v0
    # create randomness
    rands = stream.normal(size=np.shape(vs))
    xs, vs = MHatHO_IT_core(xs, vs, dts, rands, gam, vr, k, D)
    return xs, vs

###############################################################################
# integrated processes ########################################################


@njit
def int_num_core1D(dts, xs, vs_intm, intm_steps):
    """Jitted core loop of int_num algorithms. Integrates all intermediate
    velocity steps to obtain corse grained sequence of positions.
    """
    for i, dt in enumerate(dts):
        vs_intm_i = vs_intm[i*intm_steps:(i+1)*intm_steps]
        dx = np.sum(vs_intm_i * (dt / intm_steps))
        xs[i+1] = xs[i] + dx
    return xs


@njit
def int_num_coreND(dts, xs, vs_intm, intm_steps):
    """Jitted core loop of int_num algorithms. Integrates all intermediate
    velocity steps to obtain coarse grained sequence of positions.
    Works for multidimensional arrays of the form Nt x sd.

    """
    for i, dt in enumerate(dts):
        vs_intm_i = vs_intm[i*intm_steps:(i+1)*intm_steps]
        dx = np.sum(vs_intm_i * (dt / intm_steps), axis=0)
        xs[i+1] = xs[i] + dx
    return xs


@njit
def OUP_int_core(xs, dts, rands, vs,  gamma, D):
    """Jitted core loop of integrated OUP simulation.
    """
    for i, dt in enumerate(dts):
        mu = (np.tanh(gamma * dt / 2) / gamma) * (vs[i] + vs[i+1])
        sig2 = (4 * D / gamma**3) * (((gamma * dt) / 2) -
                                     np.tanh(gamma * dt / 2))
        dx = np.sqrt(sig2) * rands[i] + mu
        xs[i+1] = xs[i] + dx
    return xs


def OUP_int(stream, gamma, D, ts, x0=0, v0=None):
    """Simulates an integrated Ornstein Uhlenbeck process. This corresponds to
    the position when the velocity is an OU process.
    If no initial velocity is given, it is drawn from the equilibrium
    distribution.
    Args:
        stream: random number generator.
        gamma:  float. The gamma parameter of the SDE.
        D:      float. Diffusion.
        ts:     array of float. The points in time at which to return process.
        x0:     float. Initial position.
        v0:     float. Initial velocity.

    Returns:
        xs:     array of floats. The simulated realization of the integrated
                OUP.
    """
    # setup arrays
    ts = ts.astype(float)
    xs = np.zeros_like(ts)
    xs[0] = x0
    dts = ts[1:] - ts[:-1]
    # create randomness
    rands = stream.normal(size=np.shape(dts))
    # draw initial velocity from equilibrium if it isn't given
    if v0 is None:
        v0 = stream.normal() * np.sqrt(D / gamma)
    # draw the velocities at the given points in time.
    vs = OUP(stream, gamma, D, ts, v0)
    # draw the displacements using the integrated OU bridge
    xs = OUP_int_core(xs, dts, rands, vs, gamma, D)
    return xs


def OUP_int_num(stream, gamma, D, ts, x0=0, v0=None, intm_steps=100):
    """Simulates an integrated Ornstein Uhlenbeck process numerically using
    a stepwise scheme. The integrated OU process corresponds to
    the position when the velocity is an OU process.
    If no initial velocity is given, it is drawn from the equilibrium
    distribution.
    Args:
        stream: random number generator.
        gamma:  float. The gamma parameter of the SDE.
        D:      float. Diffusion.
        ts:     array of float. The points in time at which to return process.
        x0:     float. Initial position.
        v0:     float. Initial velocity.
        intm_steps: int. Number of intermediate steps between the time steps.

    Return:
        xs:     array of floats. The simulated realization of the integrated
                OUP.
    """
    # setup arrays
    ts = ts.astype(float)
    xs = np.zeros_like(ts)
    xs[0] = x0
    dts = ts[1:] - ts[:-1]
    # setting up array of intm_steps equally spaced sub steps for each step
    ts_intm = np.insert(np.cumsum(np.repeat(dts / intm_steps, intm_steps)),
                        0, 0)
    # draw initial velocity from equilibrium if it isn't given
    if v0 is None:
        v0 = stream.normal() * np.sqrt(D / gamma)
    # draw velocities at the given intermediate points in time
    vs_intm = OUP(stream, gamma, D, ts_intm, v0)
    # calculate the positions by integrating the velocities
    xs = int_num_core1D(dts, xs, vs_intm, intm_steps)
    return xs


def OUPD_int_num(stream, gamma, D, ts, omega=0, x0=0, v0=None, intm_steps=100):
    """Simulates an integrated Ornstein Uhlenbeck process with drift
    numerically using a stepwise scheme. The integrated OU process
    corresponds to the position when the velocity is an OU process with drift.
    If no initial velocity is given, it is drawn from the equilibrium
    distribution.
    Args:
        stream: random number generator.
        gamma:  float. The gamma parameter of the SDE.
        D:      float. Diffusion.
        ts:     array of float. The points in time at which to return process.
        omega:  float.
        x0:     float. Initial position.
        v0:     float. Initial velocity.
        intm_steps: int. Number of intermediate steps between the time steps.

    Return:
        xs:     array of floats. The simulated realization of the integrated
                OUP.
    """
    # setup arrays
    ts = ts.astype(float)
    xs = np.zeros_like(ts)
    xs[0] = x0
    dts = ts[1:] - ts[:-1]
    # setting up array of intm_steps equally spaced sub steps for each step
    ts_intm = np.insert(np.cumsum(np.repeat(dts / intm_steps, intm_steps)),
                        0, 0)
    # draw initial velocity from equilibrium if it isn't given
    if v0 is None:
        v0 = stream.normal() * np.sqrt(D / gamma) + (omega / gamma)
    # draw velocities at the given intermediate points in time
    vs_intm = OUP(stream, gamma, D, ts_intm, v0) + (omega / gamma)
    # calculate the positions by integrating the velocities
    xs = int_num_core1D(dts, xs, vs_intm, intm_steps)
    return xs


def ChOUP_int_num(stream, gam, om, D, ts, x0=None,
                  v0=None, intm_steps=100):
    """Simulates the integrated process of the Chiral OUP model numerically
    using a stepwise scheme. This integrated process corresponds to the
    position when the velocity is modelled by the Chiral OUP model.
    If no initial velocity is given, it is drawn from the equilibrium
    distribution.
    Args:
        stream: random number generator.
        gam:    float. The friction parameter of the SDE.
        om:     float. The rotation speed in the SDE.
        D:      float. The diffusion parameter of the SDE.
        ts:     array of float. The points in time at which to return process.
        x0:     array of float. The initial position.
        v0:     array of float. The initial velocity.
        intm_steps: int. Number of intermediate steps between the time steps.

    Return:
        xs:     array of floats. The simulated realization of the integrated
                Squared process.
    """
    dim = 2
    ts = ts.astype(float)
    xs = np.zeros((len(ts), dim))
    if x0 is None:
        x0 = np.zeros(dim)
    xs[0] = x0
    dts = ts[1:] - ts[:-1]
    # setting up array of intm_steps equally spaced sub steps for each step
    ts_intm = np.insert(np.cumsum(np.repeat(dts / intm_steps, intm_steps)),
                        0, 0)
    # draw initial velocity from equilibrium if it isn't given
    if v0 is None:
        v0 = ChOUP_get_equi_v(stream, gam, om, D)
    # draw velocities at the given intermediate points in time
    vs_intm = ChOUPM_IT(stream, gam, om, D, ts_intm, v0)
    # calculate the positions by integrating the velocities
    xs = int_num_coreND(dts, xs, vs_intm, intm_steps)
    return xs


def ChOUP_get_equi_v(stream, gam, om, D, maxt=100, Nt=int(1e6)):
    """TODO: find out proper values for how long and with which step width this
    needs to run.
    """
    vs = ChOUP_get_equi_v_all(stream, gam, om, D, maxt, Nt)
    return vs[-1]


def ChOUP_get_equi_v_all(stream, gam, om, D, maxt=100, Nt=int(1e6)):
    """TODO: find out proper values for how long and with which step width this
    needs to run.
    """
    dim = 2
    v0 = np.zeros(dim)
    ts = np.linspace(0, maxt, Nt)
    vs = ChOUPM_IT(stream, gam, om, D, ts, x0=v0)
    return vs


def FrPoly_int_num(stream, gam, D, ts, dim=2, kap=1, x0=None,
                v0=None, intm_steps=100):
    """Simulates the integrated process of the Fractional Polynomial model
    numerically using a stepwise scheme. The integrated process corresponds to
    the position when the velocity is modeled by the Squared model.
    If no initial velocity is given, it is drawn from the equilibrium
    distribution.
    Args:
        stream: random number generator.
        gam:    float. The friction parameter of the SDE.
        D:      float. Diffusion parameter of SDE.
        ts:     array of float. The points in time at which to return process.
        dim:
        kap:
        x0:     float. Initial position.
        v0:     float. Initial velocity.
        intm_steps: int. Number of intermediate steps between the time steps.

    Return:
        xs:     array of floats. The simulated realization of the integrated
                Squared process.
    """
    if x0 is None:
        x0 = 0.0 * np.ones(dim)
    # setup arrays
    ts = ts.astype(float)
    xs = np.zeros((len(ts), dim))
    xs[0] = x0
    dts = ts[1:] - ts[:-1]
    # setting up array of intm_steps equally spaced sub steps for each step
    ts_intm = np.insert(np.cumsum(np.repeat(dts / intm_steps, intm_steps)),
                        0, 0)
    # draw initial velocity from equilibrium if it isn't given
    if v0 is None:
        v0 = FrPoly_get_equi_v(stream, gam, D, dim, kap)
    # draw velocities at the given intermediate points in time
    vs_intm = FrPolyM_IT(stream, gam, D, ts_intm, dim, kap, v0)
    # calculate the positions by integrating the velocities
    xs = int_num_coreND(dts, xs, vs_intm, intm_steps)
    return xs


def FrPoly_get_equi_v(stream, gam, D, dim, kap, maxt=100, Nt=int(1e6)):
    """TODO: find out proper values for how long and with which step width this
    needs to run.
    """
    maxt = 10 * 1 / gam
    Nt = int(maxt / 0.001)
    vs = FrPoly_get_equi_v_all(stream, gam, D, dim, kap, maxt, Nt)
    return vs[-1]


def FrPoly_get_equi_v_all(stream, gam, D, dim, kap, maxt=100, Nt=int(1e6)):
    """TODO: find out proper values for how long and with which step width this
    needs to run.
    """
    v0 = np.zeros(dim)
    ts = np.linspace(0, maxt, Nt)
    vs = FrPolyM_IT(stream, gam, D, ts, dim=dim, kap=kap, x0=v0)
    return vs


def ChMHat_int_num(stream, gam, om, vr, D, ts, x0=None,
                    v0=None, intm_steps=10):
    """Simulates the integrated process of the chiral Mexican hat model
    numerically using a stepwise scheme. This integrated process corresponds
    to the position when the velocity is modelled by the Mexican hat model.
    If no initial velocity is given, it is drawn from the equilibrium
    distribution.
    Args:
        stream: random number generator.
        gam:    float. The friction parameter of the SDE.
        om:     float.
        vr:     float.
        D:      float. The diffusion parameter of the SDE.
        ts:     array of float. The points in time at which to return process.
        x0:
        v0:
        intm_steps: int. Number of intermediate steps between the time steps.

    Return:
        xs:     array of floats. The simulated realization of the integrated
                Squared process.
    """
    dim = 2
    ts = ts.astype(float)
    xs = np.zeros((len(ts), dim))
    if x0 is None:
        x0 = np.zeros(dim)
    xs[0] = x0
    dts = ts[1:] - ts[:-1]

    # setting up array of intm_steps equally spaced sub steps for each step
    # this assumes that ts starts with 0.
    ts_intm = np.insert(np.cumsum(np.repeat(dts / intm_steps, intm_steps)),
                        0, 0)
    # draw initial velocity from equilibrium if it isn't given
    # equilibrium distribution is the same as for non-chiral model
    if v0 is None:
        v0 = ChMHat_get_equi_v(stream, gam, om, vr, D)
    # draw velocities at the given intermediate points in time
    vs_intm = ChMHatM_IT(stream, gam, om, vr, D, ts_intm, v0)
    # calculate the positions by integrating the velocities
    xs = int_num_coreND(dts, xs, vs_intm, intm_steps)
    return xs


def ChMHat_get_equi_v(stream, gam, om, vr, D, maxt=100, Nt=int(1e6)):
    """TODO: find out proper values for how long and with which step width this
    needs to run.
    """
    maxt = 20 * 1 / gam
    Nt = int(maxt / 0.0001)
    vs = ChMHat_get_equi_v_all(stream, gam, om, vr, D, maxt, Nt)
    return vs[-1]


def ChMHat_get_equi_v_all(stream, gam, om, vr, D, maxt=100, Nt=int(1e6)):
    """TODO: find out proper values for how long and with which step width this
    needs to run.
    """
    dim = 2
    v0 = np.zeros(dim)
    ts = np.linspace(0, maxt, Nt)
    vs = ChMHatM_IT(stream, gam, om, vr, D, ts, x0=v0)
    return vs


def MHatHO_int_num(stream, gam, vr, k,  D, ts, x0=None,
                    v0=None, intm_steps=10):
    """Simulates the integrated process of the Mexican hat model in a harmonic
    oscialltor numerically using a stepwise scheme. This integrated process
    corresponds to the position when the velocity is modelled by the
    Mexican hat model in a harmonic oscialltor.
    If no initial velocity is given, it is drawn from the equilibrium
    distribution.
    Args:
        stream: random number generator.
        gam:    float. The friction parameter of the SDE.
        vr:     float. Preferred speed.
        k:      float. HO strnegth
        D:      float. The diffusion parameter of the SDE.
        ts:     array of float. The points in time at which to return process.
        x0:
        v0:
        intm_steps: int. Number of intermediate steps between the time steps.

    Return:
        xs:     array of floats. The simulated realization of the integrated
                Squared process.
    """
    dim = 2
    ts = ts.astype(float)
    dts = ts[1:] - ts[:-1]

    # setting up array of intm_steps equally spaced sub steps for each step
    # this assumes that ts starts with 0.
    ts_intm = np.insert(np.cumsum(np.repeat(dts / intm_steps, intm_steps)),
                        0, 0)
    # draw initial velocity from equilibrium if it isn't given
    # equilibrium distribution is the same as for non-chiral model
    if v0 is None or x0 is None:
        x0, v0 = MHatHO_get_equi_xv(stream, gam, vr, k, D)
    # draw velocities at the given intermediate points in time
    xs_intm, vs_intm = MHatHO_IT(stream, gam, vr, k, D, ts_intm, v0)
    # calculate the positions by integrating the velocities
    xs = xs_intm[::intm_steps]
    assert(len(xs) == len(ts))
    return xs


def MHatHO_get_equi_xv(stream, gam, vr, k, D):
    """TODO: find out proper values for how long and with which step width this
    needs to run.
    """
    maxt = 20 * 1 / gam
    Nt = int(maxt / 0.0001)
    xs, vs = MHatHO_get_equi_v_all(stream, gam, vr, k, D, maxt, Nt)
    return xs[-1], vs[-1]


def MHatHO_get_equi_v_all(stream, gam, vr, k, D, maxt=100, Nt=int(1e6)):
    """TODO: find out proper values for how long and with which step width this
    needs to run.
    """
    dim = 2
    ts = np.linspace(0, maxt, Nt)
    xs, vs = MHatHO_IT(stream, gam, vr, k, D, ts)
    return xs, vs

###############################################################################
# core functions for highlevel functions ######################################


def equilength_intOUP_data_core(P_dis_names, P_dis_params, ntraj, ntimes,
                                ts, dim, ds_name, created_by, ss):
    """Simulates trajectories of an integrated OUP with gamma parameters and
    diffusion constants chosen randomly from a given distribution.
    The default random generator from the np.random API is used.
    The exact analytical solution for the integrate OUP is used.

    Args:
        P_dis_names:    list of str. Name of distributions from which gamma and
                        D parameter are drawn. For list see:
                        https://numpy.org/doc/stable/reference/random/
                            generator.html#distributions
        P_dis_params:    dict. Paramters for the above distributions.
        ntraj:          int. Number of trajectories to be simulated.
        ntimes:         .
        ts:             float. Time interval for recording of coordinates.
        dim:            int. Number of spatial dimensions.
        ds_name:        str. Name of dataset.
        created_by:     str. Name of the higher function that created the set.
        ss:             Seed Sequence for random number generator.
                        If None, new seed sequence is generated.

    Returns:
        ds:          dataset object from data_handler. The dataset containing
                         the trajectories.
    """
    # seeding
    if ss is None:
        ss = np.random.SeedSequence()
    seeds = ss.spawn(2)
    params_stream = np.random.default_rng(seeds[0])
    OUP_stream = np.random.default_rng(seeds[1])

    # random diffusion data
    if P_dis_names[0] == 'multi_lognormal':
        dist_name = 'multivariate_normal'
        loggamsDs = getattr(params_stream, dist_name)(**P_dis_params[0],
                                                           size=ntraj)
        gammas = np.exp(loggamsDs[:,0])
        Ds = np.exp(loggamsDs[:,1])
    else:
        gammas = np.abs(getattr(params_stream, P_dis_names[0])(**P_dis_params[0],
                                                           size=ntraj))
        Ds = np.abs(getattr(params_stream, P_dis_names[1])(**P_dis_params[1],
                                                       size=ntraj))

    # create trajectories
    traj_list = []
    for i in range(ntraj):
        xs = np.zeros((ntimes, dim))
        D = Ds[i]
        gamma = gammas[i]
        # create individual trajectories
        for d in range(dim):
            xs[:, d] = OUP_int(OUP_stream, gamma, D, ts)
        traj_list.append(dh.Trajectory(ts, xs, {'gam': gamma, 'D': D}))

    # include metadata
    metadata_dict = dict(
        data_type='synthetic',
        created_by=created_by,
        SeedSequence=ss.state,
        P_dis_names=P_dis_names,
        P_dis_params=P_dis_params,
        dim=dim,
        ntraj=ntraj,
        ts=ts,
        ds_name=ds_name)
    ds = dh.DataSet(traj_list, metadata_dict)

    return ds


def equilength_intChOUP_data_core(P_dis_names, P_dis_params, ntraj,
                                  ts, ds_name, created_by, ss, intm_steps):
    """Simulates trajectories of an integrated Chiral OUP model with
    parameters chosen randomly from a given distribution.
    The default random generator from the np.random API is used.

    Args:
        P_dis_names:    list of str. Name of distributions from which
                        parameters are drawn. For list see:
                        https://numpy.org/doc/stable/reference/random/
                            generator.html#distributions
        P_dis_params:   dict. Paramters for the above distributions.
        ntraj:          int. Number of trajectories to be simulated.
        ts:             float. Time interval for recording of coordinates.
        ds_name:        str. Name of dataset.
        created_by:     str. Name of the higher function that created the set.
        ss:             Seed Sequence for random number generator.
                        If None, new seed sequence is generated.
        intm_steps:     int. Number of intermediate steps for the numerical
                        integration.

    Returns:
        ds:          dataset object from data_handler. The dataset containing
                         the trajectories.
    """
    # seeding
    if ss is None:
        ss = np.random.SeedSequence()
    entropy = ss.entropy
    seeds = ss.spawn(2)
    params_stream = np.random.default_rng(seeds[0])
    ChOUP_stream = np.random.default_rng(seeds[1])

    # random parameters
    gams = np.abs(getattr(params_stream, P_dis_names[0])(**P_dis_params[0],
                                                         size=ntraj))
    oms = np.abs(getattr(params_stream, P_dis_names[1])(**P_dis_params[1],
                                                        size=ntraj))
    Ds = np.abs(getattr(params_stream, P_dis_names[2])(**P_dis_params[2],
                                                       size=ntraj))

    # create trajectories
    traj_list = []
    for i in range(ntraj):
        gam = gams[i]
        om = oms[i]
        D = Ds[i]
        # create individual trajectories
        xs = ChOUP_int_num(ChOUP_stream, gam, om, D, ts,
                           intm_steps=intm_steps)
        traj_list.append(dh.Trajectory(ts, xs, {'gam': gam, 'om': om, 'D': D}))

    # include metadata
    metadata_dict = dict(
        data_type='synthetic',
        created_by=created_by,
        SeedSequence=ss.state,
        P_dis_names=P_dis_names,
        P_dis_params=P_dis_params,
        dim=2,
        ntraj=ntraj,
        ts=ts,
        intm_steps=intm_steps,
        ds_name=ds_name)
    ds = dh.DataSet(traj_list, metadata_dict)
    return ds


def equilength_intFrPoly_data_core(P_dis_names, P_dis_params, ntraj, ts,
                                   ds_name, created_by, dim, ss, intm_steps):
    """Simulates trajectories of an integrated fractional Polynomial model
    with parameters chosen randomly from a given distribution.
    The default random generator from the np.random API is used.

    Args:
        P_dis_names:    list of str. Name of distributions from which
                        parameters are drawn. For list see:
                        https://numpy.org/doc/stable/reference/random/
                            generator.html#distributions
        P_dis_params:   dict. Paramters for the above distributions.
        ntraj:          int. Number of trajectories to be simulated.
        ts:             float. Time interval for recording of coordinates.
        ds_name:        str. Name of dataset.
        created_by:     str. Name of the higher function that created the set.
        dim:            int. Number of spatial dimensions.
        ss:             Seed Sequence for random number generator.
                        If None, new seed sequence is generated.
        intm_steps      int.

    Returns:
        ds:          dataset object from data_handler. The dataset containing
                         the trajectories.
    """

    # seeding
    if ss is None:
        ss = np.random.SeedSequence()
    seeds = ss.spawn(2)
    params_stream = np.random.default_rng(seeds[0])
    proc_stream = np.random.default_rng(seeds[1])

    # random parameters
    gams = np.abs(getattr(params_stream, P_dis_names[0])(**P_dis_params[0],
                                                         size=ntraj))
    kaps = getattr(params_stream, P_dis_names[1])(**P_dis_params[1],
                                                       size=ntraj)
    Ds = np.abs(getattr(params_stream, P_dis_names[2])(**P_dis_params[2],
                                                       size=ntraj))

    # create trajectories
    traj_list = []
    for i in range(ntraj):
        print("creating trajectory {} of {}".format(i+1, ntraj), end='\r')
        gam = gams[i]
        D = Ds[i]
        kap = kaps[i]
        # create individual trajectories
        xs = FrPoly_int_num(proc_stream, gam, D, ts, dim=dim, kap=kap,
                         intm_steps=intm_steps)
        traj_list.append(dh.Trajectory(ts, xs, {'D': D, 'gam': gam, 'kap': kap}))
    print('')
    # include metadata
    metadata_dict = dict(
        data_type='synthetic',
        created_by=created_by,
        SeedSequence=ss.state,
        P_dis_names=P_dis_names,
        P_dis_params=P_dis_params,
        dim=dim,
        ntraj=ntraj,
        ts=ts,
        intm_steps=intm_steps,
        ds_name=ds_name)
    ds = dh.DataSet(traj_list, metadata_dict)

    return ds


def equilength_intChMHat_data_core(P_dis_names, P_dis_params, ntraj,
                                    ts, ds_name, created_by, ss, intm_steps):
    """Simulates trajectories of an integrated chiral Mexican Hat model with
    parameters chosen randomly from a given distribution.
    The default random generator from the np.random API is used.

    Args:
        P_dis_names:    list of str. Name of distributions from which
                        parameters are drawn. For list see:
                        https://numpy.org/doc/stable/reference/random/
                            generator.html#distributions
        P_dis_params:   dict. Paramters for the above distributions.
        ntraj:          int. Number of trajectories to be simulated.
        ts:             float. Time interval for recording of coordinates.
        ds_name:        str. Name of dataset.
        created_by:     str. Name of the higher function that created the set.
        ss:             Seed Sequence for random number generator.
                        If None, new seed sequence is generated.
        intm_steps:     int. Number of intermediate steps for the numerical
                        integration.

    Returns:
        ds:          dataset object from data_handler. The dataset containing
                         the trajectories.
    """
    # seeding
    if ss is None:
        ss = np.random.SeedSequence()
    seeds = ss.spawn(2)
    params_stream = np.random.default_rng(seeds[0])
    MHat_stream = np.random.default_rng(seeds[1])

    # random parameters
    gams = np.abs(getattr(params_stream, P_dis_names[0])(**P_dis_params[0],
                                                         size=ntraj))
    oms = getattr(params_stream, P_dis_names[1])(**P_dis_params[1],
                                                 size=ntraj)
    vrs = np.abs(getattr(params_stream, P_dis_names[2])(**P_dis_params[2],
                                                        size=ntraj))
    Ds = np.abs(getattr(params_stream, P_dis_names[3])(**P_dis_params[3],
                                                       size=ntraj))

    # create trajectories
    traj_list = []
    for i in range(ntraj):
        print("creating trajectory {} of {}".format(i+1, ntraj), end='\r')
        gam = gams[i]
        om = oms[i]
        vr = vrs[i]
        D = Ds[i]
        # create individual trajectories
        xs = ChMHat_int_num(MHat_stream, gam, om, vr, D, ts,
                             intm_steps=intm_steps)
        traj_list.append(dh.Trajectory(ts, xs,
                                       {'gam': gam, 'om': om,
                                        'vr': vr, 'D': D}))
    print('')

    # include metadata
    metadata_dict = dict(
        data_type='synthetic',
        created_by=created_by,
        SeedSequence=ss.state,
        P_dis_names=P_dis_names,
        P_dis_params=P_dis_params,
        dim=2,
        ntraj=ntraj,
        ts=ts,
        intm_steps=intm_steps,
        ds_name=ds_name)
    ds = dh.DataSet(traj_list, metadata_dict)
    return ds


def equilength_intMHatHO_data_core(P_dis_names, P_dis_params, ntraj,
                                    ts, ds_name, created_by, ss, intm_steps):
    """Simulates trajectories of an integrated Mexican Hat model in a harmonic
    oscillator with parameters chosen randomly from a given distribution.
    The default random generator from the np.random API is used.

    Args:
        P_dis_names:    list of str. Name of distributions from which
                        parameters are drawn. For list see:
                        https://numpy.org/doc/stable/reference/random/
                            generator.html#distributions
        P_dis_params:   dict. Paramters for the above distributions.
        ntraj:          int. Number of trajectories to be simulated.
        ts:             float. Time interval for recording of coordinates.
        ds_name:        str. Name of dataset.
        created_by:     str. Name of the higher function that created the set.
        ss:             Seed Sequence for random number generator.
                        If None, new seed sequence is generated.
        intm_steps:     int. Number of intermediate steps for the numerical
                        integration.

    Returns:
        ds:          dataset object from data_handler. The dataset containing
                         the trajectories.
    """
    # seeding
    if ss is None:
        ss = np.random.SeedSequence()
    seeds = ss.spawn(2)
    params_stream = np.random.default_rng(seeds[0])
    MHat_stream = np.random.default_rng(seeds[1])

    # random parameters
    gams = np.abs(getattr(params_stream, P_dis_names[0])(**P_dis_params[0],
                                                         size=ntraj))
    vrs = np.abs(getattr(params_stream, P_dis_names[1])(**P_dis_params[1],
                                                        size=ntraj))
    ks = np.abs(getattr(params_stream, P_dis_names[2])(**P_dis_params[2],
                                                        size=ntraj))
    Ds = np.abs(getattr(params_stream, P_dis_names[3])(**P_dis_params[3],
                                                       size=ntraj))

    # create trajectories
    traj_list = []
    for i in range(ntraj):
        print("creating trajectory {} of {}".format(i+1, ntraj), end='\r')
        gam = gams[i]
        vr = vrs[i]
        k = ks[i]
        D = Ds[i]
        # create individual trajectories
        xs = MHatHO_int_num(MHat_stream, gam, vr, k, D, ts,
                             intm_steps=intm_steps)
        traj_list.append(dh.Trajectory(ts, xs,
                                       {'gam': gam, 'vr': vr,
                                        'k' : k, 'D': D}))
    print('')

    # include metadata
    metadata_dict = dict(
        data_type='synthetic',
        created_by=created_by,
        SeedSequence=ss.state,
        P_dis_names=P_dis_names,
        P_dis_params=P_dis_params,
        dim=2,
        ntraj=ntraj,
        ts=ts,
        intm_steps=intm_steps,
        ds_name=ds_name)
    ds = dh.DataSet(traj_list, metadata_dict)
    return ds



###############################################################################
# high level functions creating data sets #####################################
def equitime_equilength_intOUP_data(P_dis_names, P_dis_params, ntraj=10,
                                    ntimes=10, dt=1, dim=1, ss=None,
                                    intm_steps=0):
    """Simulates trajectories of an integrated OUP after equdistant time
    intervals with gamma parameters and diffusion constants chosen randomly
    from a given distribution. The simulation of the integrated OUP process
    ist exact.
    The default random generator from the np.random API is used.

    Args:
        P_dis_names:    list of str. Name of distributions from which gamma and
                        D parameter are drawn. For list see:
                        https://numpy.org/doc/stable/reference/random/
                            generator.html#distributions
        P_dis_params:    dict. Paramters for the above distributions.
        ntraj:          int. Number of trajectories to be simulated.
        ntimes:         int. Number of times for which to record coordinates.
        dt:             float. Time interval for recording of coordinates.
        dim:            int. Number of spatial dimensions.
        ss:             Seed Sequence for random number generator.
                        If None, new seed sequence is generated.
        intm_steps:     int. Only for compatibility. No effect because exact.

    Returns:
        ds:          dataset object from data_handler. The dataset containing
                         the trajectories.
    """
    # points in time
    ts = np.arange(ntimes) * dt
    ds_name = 'eeOUPdNt{}dt{}'.format(ntimes, dt)
    created_by = 'equitime_equilength_OUP_data'
    # seeding
    ds = equilength_intOUP_data_core(P_dis_names, P_dis_params, ntraj,
                                     ntimes, ts, dim, ds_name, created_by, ss)

    return ds


def equilength_intOUP_data(ts, P_dis_names, P_dis_params, ntraj=10,
                           ntimes=10, dim=1, ss=None):
    """Simulates trajectories of an integrated OUP at given points in time
    with gamma parameters and diffusion constants chosen randomly
    from a given distribution.
    The default random generator from the np.random API is used.

    Args:
        ts:             float. Points in time at which data is recorded.
        P_dis_names:    list of str. Name of distributions from which gamma and
                        D parameter are drawn. For list see:
                        https://numpy.org/doc/stable/reference/random/
                            generator.html#distributions
        P_dis_params:    dict. Paramters for the above distributions.
        ntraj:          int. Number of trajectories to be simulated.
        ntimes:         int. Number of times for which to record coordinates.
        dim:            int. Number of spatial dimensions.
        ss:             Seed Sequence for random number generator.
                        If None, new seed sequence is generated.

    Returns:
        ds:          dataset object from data_handler. The dataset containing
                         the trajectories.
    """
    # points in time
    ds_name = 'eOUPdNt{}T{}'.format(ntimes, ts[-1] - ts[0])
    created_by = 'equilength_intOUP_data'
    # seeding
    ds = equilength_intOUP_data_core(P_dis_names, P_dis_params, ntraj,
                                     ntimes, ts, dim, ds_name, created_by, ss)

    return ds


def equitime_equilength_intFrPoly_data(P_dis_names, P_dis_params, ntraj=10,
                                    ntimes=10, dt=1, dim=2,
                                    ss=None, intm_steps=10):
    """Simulates trajectories of an integrated Squared model after equdistant
    time intervals with gamma parameters and diffusion constants chosen
    randomly from a given distribution.
    Squared model:
    dot{vec{v}} = -gamma v \vec{v}**(kappa - 1) + sqrt{2D}vec{xi}
    The default random generator from the np.random API is used.
    The parameters are in this order:
        * gamma
        * kappa
        * D

    Args:
        P_dis_names:    list of str. Name of distributions from which gamma,
                        kappa and D parameter are drawn. For list see:
                        https://numpy.org/doc/stable/reference/random/
                            generator.html#distributions
        P_dis_params:    dict. Paramters for the above distributions.
        ntraj:          int. Number of trajectories to be simulated.
        ntimes:         int. Number of times for which to record coordinates.
        dt:             float. Time interval for recording of coordinates.
        dim:            int. Number of spatial dimensions.
        ss:             Seed Sequence for random number generator.
                        If None, new seed sequence is generated.
        intm_steps:     int. Number of intermediate steps for the numerical
                        integration.

    Returns:
        ds:          dataset object from data_handler. The dataset containing
                         the trajectories.
    """
    # points in time
    ts = np.arange(ntimes) * dt
    ds_name = 'eeFrPolydNt{}dt{}'.format(ntimes, dt)
    created_by = 'equitime_equilength_intFrPoly_data'
    # seeding
    ds = equilength_intFrPoly_data_core(P_dis_names, P_dis_params, ntraj, ts,
                                     ds_name, created_by, dim, ss,
                                     intm_steps)

    return ds


def equitime_equilength_intChOUP_data(P_dis_names, P_dis_params, ntraj=10,
                                      ntimes=10, dt=1, ss=None, intm_steps=10):
    """Simulates trajectories of an integrated chiral OUP model after
    equdistant time intervals with parameters chosen randomly from a
    given distribution.
    chiral OUP model:
        (d/dt) vec{v} = -[[gam, om], [-om, gam]] vec{v} + sqrt{2 D} vec{xi}

    This model is always two-dimensional
    The default random generator from the np.random API is used.

    Args:
        P_dis_names:    list of str. Name of distributions from which
                        parameters are drawn. For list see:
                        https://numpy.org/doc/stable/reference/random/
                            generator.html#distributions
        P_dis_params:    dict. Paramters for the above distributions.
        ntraj:          int. Number of trajectories to be simulated.
        ntimes:         int. Number of times for which to record coordinates.
        dt:             float. Time interval for recording of coordinates.
        ss:             Seed Sequence for random number generator.
                        If None, new seed sequegamnce is generated.
        intm_steps:     int. Number of intermediate steps for the numerical
                        integration.

    Returns:
        ds:          dataset object from data_handler. The dataset containing
                         the trajectories.
    """
    # points in time
    ts = np.arange(ntimes) * dt
    ds_name = 'eeChOUPNt{}dt{}'.format(ntimes, dt)
    created_by = 'equitime_equilength_intCHOUP_data'
    # seeding
    ds = equilength_intChOUP_data_core(P_dis_names, P_dis_params, ntraj,
                                       ts, ds_name, created_by, ss, intm_steps)

    return ds


def equitime_equilength_intChMHat_data(P_dis_names, P_dis_params, ntraj=10,
                                        ntimes=10, dt=1, ss=None,
                                        intm_steps=10):
    """Simulates trajectories of an integrated chiral mexican Hat model after
    equdistant time intervals with parameters chosen randomly from a
    given distribution.
    chiral Mexican hat model:
        (d/dt) vec{v} = - gam vec{v} (v**2 - v_r^2) -[[0, om], [-om, 0]] vec{v} + sqrt{2 D} vec{xi}
    This model is always two-dimensional.
    The default random generator from the np.random API is used.
    Parameter order for P_dis_names and P_dis_params is:
        [0] : gam
        [1] : om
        [2] : v_r
        [3] : D

    Args:
        P_dis_names:    list of str. Name of distributions from which
                        parameters are drawn. For list see:
                        https://numpy.org/doc/stable/reference/random/
                            generator.html#distributions
        P_dis_params:    dict. Paramters for the above distributions.
        ntraj:          int. Number of trajectories to be simulated.
        ntimes:         int. Number of times for which to record coordinates.
        dt:             float. Time interval for recording of coordinates.
        ss:             Seed Sequence for random number generator.
                        If None, new seed sequegamnce is generated.
        intm_steps:     int. Number of intermediate steps for the numerical
                        integration.

    Returns:
        ds:          dataset object from data_handler. The dataset containing
                         the trajectories.
    """
    # points in time
    ts = np.arange(ntimes) * dt
    ds_name = 'eeChMHatNt{}dt{}'.format(ntimes, dt)
    created_by = 'equitime_equilength_intChMHat_data'
    # seeding
    ds = equilength_intChMHat_data_core(P_dis_names, P_dis_params, ntraj,
                                         ts, ds_name, created_by, ss,
                                         intm_steps)

    return ds


def equitime_equilength_intMHatHO_data(P_dis_names, P_dis_params, ntraj=10,
                                        ntimes=10, dt=1, ss=None,
                                        intm_steps=10):
    """Simulates trajectories of an integrated chiral mexican Hat model after
    equdistant time intervals with parameters chosen randomly from a
    given distribution.
    chiral Mexican hat model:
        (d/dt) vec{v} = - gam vec{v} (v**2 - v_r^2) - k \vec{x} + sqrt{2 D} vec{xi}
    This model is always two-dimensional.
    The default random generator from the np.random API is used.
    Parameter order for P_dis_names and P_dis_params is:
        [0] : gam
        [1] : v_r
        [2] : k
        [3] : D
    Args:
        P_dis_names:    list of str. Name of distributions from which
                        parameters are drawn. For list see:
                        https://numpy.org/doc/stable/reference/random/
                            generator.html#distributions
        P_dis_params:    dict. Paramters for the above distributions.
        ntraj:          int. Number of trajectories to be simulated.
        ntimes:         int. Number of times for which to record coordinates.
        dt:             float. Time interval for recording of coordinates.
        ss:             Seed Sequence for random number generator.
                        If None, new seed sequegamnce is generated.
        intm_steps:     int. Number of intermediate steps for the numerical
                        integration.

    Returns:
        ds:          dataset object from data_handler. The dataset containing
                         the trajectories.
    """
    # points in time
    ts = np.arange(ntimes) * dt
    ds_name = 'eeChMHatNt{}dt{}'.format(ntimes, dt)
    created_by = 'equitime_equilength_intMHatHO_data'
    # seeding
    ds = equilength_intMHatHO_data_core(P_dis_names, P_dis_params, ntraj,
                                         ts, ds_name, created_by, ss,
                                         intm_steps)

    return ds
