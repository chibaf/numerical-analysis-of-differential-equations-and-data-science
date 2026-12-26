import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

def sim_decay(t_eval, k, y0):
    sol = solve_ivp(lambda t, y: -k * y, (t_eval[0], t_eval[-1]), [y0], t_eval=t_eval)
    return sol.y[0]

rng = np.random.default_rng(0)
t_obs = np.linspace(0, 5, 21)
y_obs = sim_decay(t_obs, k=0.7, y0=2.0) + rng.normal(0, 0.05, size=t_obs.size)

res = least_squares(lambda p: sim_decay(t_obs, p[0], p[1]) - y_obs, x0=[1.0, 1.0], bounds=(0, np.inf))
k_hat, y0_hat = res.x
print(f"k_hat={k_hat:.4f}, y0_hat={y0_hat:.4f}")
