"""Run from top folder using python -m scripts.generate_data"""

import numpy as np
import config as cfg
import os

def f(p, t):
    x = p[0]
    y = p[1]
    z = p[2]
    dx = cfg.sigma * (y - x)
    dy = x * (cfg.rho - z) - y
    dz = x * y - cfg.beta * z
    return np.array([dx, dy, dz])

# from by Numerical Methods for IVP lab (ACME Vol 4)
def rk4(f, p0, t):
    """Numerically approximates the solution to the IVP:
    
    x'(t) = f(x(t),t)
    x(t0) = x0
    
    using a fourth-order Runge-Kutta method.
    Parameters:
        f (function): The right-hand side of the ODE
        p0 ((m,) ndarray): The initial condition
        t ((n,) ndarray): The array of time values
    Returns:
        ((n,m) ndarray): The approximate solution, where x[i] ≈ x(t_i)
    """
    n = np.size(t)
    m = np.size(p0)
    sol = np.zeros((n, m))
    sol[0, :] = p0
    for i in range(1, n):
        h = t[i] - t[i - 1]
        K1 = f(sol[i - 1, :], t[i - 1])
        K2 = f(sol[i - 1, :] + (h/2)*K1, t[i - 1] + (h/2))
        K3 = f(sol[i - 1, :] + (h/2)*K2, t[i - 1] + (h/2))
        K4 = f(sol[i - 1, :] + h*K3, t[i - 1] + h)
        sol[i, :] = sol[i - 1, :] + (h/6)*(K1 + 2*K2 + 2*K3 + K4)
    return sol

os.makedirs("./data/", exist_ok=True)
t = np.arange(0, cfg.n, cfg.h)
data_raw = rk4(f, cfg.p0, t)
np.save("./data/data_raw.npy", data_raw)