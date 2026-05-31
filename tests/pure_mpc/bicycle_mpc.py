"""
Kinematic Bicycle MPC — minimal starter example.

State:  x = [px, py, psi, v]
Input:  u = [a, delta]
Dynamics (continuous):
    dpx/dt   = v * cos(psi)
    dpy/dt   = v * sin(psi)
    dpsi/dt  = v / L * tan(delta)
    dv/dt    = a

We track a reference path y = A * sin(k * x) traversed at constant speed.
"""

import casadi as ca
import numpy as np
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# 1) Vehicle & MPC parameters
# ------------------------------------------------------------
L      = 2.7      # wheelbase (m)
dt     = 0.05      # sampling time (s)
N      = 20       # prediction horizon
sim_T  = 15.0     # total simulation time (s)
v_ref  = 20.0      # target speed (m/s)

# Reference path: y = A * sin(k * x)
A_path = 3.0
k_path = 0.1


# ------------------------------------------------------------
# 2) Symbolic continuous-time dynamics + RK4 discretization
# ------------------------------------------------------------
nx, nu = 4, 2
x_sym = ca.SX.sym('x', nx)
u_sym = ca.SX.sym('u', nu)

px, py, psi, v = x_sym[0], x_sym[1], x_sym[2], x_sym[3]
a, delta       = u_sym[0], u_sym[1]

xdot = ca.vertcat(
    v * ca.cos(psi),
    v * ca.sin(psi),
    v / L * ca.tan(delta),
    a,
)
f_cont = ca.Function('f_cont', [x_sym, u_sym], [xdot])

# RK4 — more accurate than Euler, especially for psi at higher speeds
def rk4_step(x, u, dt):
    k1 = f_cont(x,            u)
    k2 = f_cont(x + dt/2 * k1, u)
    k3 = f_cont(x + dt/2 * k2, u)
    k4 = f_cont(x + dt   * k3, u)
    return x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)


# ------------------------------------------------------------
# 3) Build NLP using direct multiple shooting
# ------------------------------------------------------------
X = ca.SX.sym('X', nx, N + 1)   # state trajectory
U = ca.SX.sym('U', nu, N)       # control trajectory
P = ca.SX.sym('P', nx + nx * N) # parameters: x0 then N reference states

Q = np.diag([10.0, 10.0, 1.0, 1.0])   # state tracking weights
R = np.diag([0.01, 0.5])              # control effort weights

cost = 0
g    = [X[:, 0] - P[0:nx]]  # initial-state equality constraint

for k in range(N):
    x_ref_k = P[nx + k*nx : nx + (k+1)*nx]
    err     = X[:, k] - x_ref_k
    cost   += err.T @ Q @ err + U[:, k].T @ R @ U[:, k]
    # dynamics defect
    x_next = rk4_step(X[:, k], U[:, k], dt)
    g.append(X[:, k+1] - x_next)

# terminal cost
err_N = X[:, N] - P[nx + (N-1)*nx : nx + N*nx]
cost += err_N.T @ (5 * Q) @ err_N

opt_vars = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))
nlp = {'x': opt_vars, 'f': cost, 'g': ca.vertcat(*g), 'p': P}
solver = ca.nlpsol(
    'solver', 'ipopt', nlp,
    {'print_time': False, 'ipopt.print_level': 0, 'ipopt.sb': 'yes'},
)

# Bounds on variables (state unbounded, inputs limited)
lbx = -np.inf * np.ones(opt_vars.shape[0])
ubx =  np.inf * np.ones(opt_vars.shape[0])
nX  = nx * (N + 1)
# acceleration in [-3, 2] m/s^2, steering in [-0.4, 0.4] rad (~ ±23 deg)
for k in range(N):
    lbx[nX + k*nu + 0] = -3.0;  ubx[nX + k*nu + 0] = 2.0
    lbx[nX + k*nu + 1] = -0.4;  ubx[nX + k*nu + 1] = 0.4

# All constraint defects must equal zero
lbg = np.zeros(nx * (N + 1))
ubg = np.zeros(nx * (N + 1))


# ------------------------------------------------------------
# 4) Reference generator
# ------------------------------------------------------------
def make_reference(x_cur, N, dt, v_ref):
    """Build N reference states ahead of current vehicle x-position."""
    refs = []
    px_cur = float(x_cur[0])
    for k in range(N):
        # progress along path measured by global x
        px_r = px_cur + v_ref * dt * (k + 1)
        py_r = A_path * np.sin(k_path * px_r)
        # tangent angle of the path
        psi_r = np.arctan2(A_path * k_path * np.cos(k_path * px_r), 1.0)
        refs.append(np.array([px_r, py_r, psi_r, v_ref]))
    return np.concatenate(refs)


# ------------------------------------------------------------
# 5) Closed-loop simulation
# ------------------------------------------------------------
x_cur = np.array([0.0, 0.0, 0.0, 0.0])  # start at origin, at rest
history_x, history_u = [x_cur.copy()], []

# warm-start initial guess
x0_guess = np.tile(x_cur, N + 1)
u0_guess = np.zeros(nu * N)
init     = np.concatenate([x0_guess, u0_guess])

n_steps = int(sim_T / dt)
for step in range(n_steps):
    p_val = np.concatenate([x_cur, make_reference(x_cur, N, dt, v_ref)])
    sol   = solver(x0=init, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg, p=p_val)
    sol_x = sol['x'].full().flatten()

    # extract the first control move and apply it to the "real" plant
    u_apply = sol_x[nX : nX + nu]
    x_cur   = np.array(rk4_step(x_cur, u_apply, dt)).flatten()

    history_x.append(x_cur.copy())
    history_u.append(u_apply.copy())

    # shift the previous solution for warm-starting next step
    init = sol_x


# ------------------------------------------------------------
# 6) Plot
# ------------------------------------------------------------
hx = np.array(history_x)
hu = np.array(history_u)
t  = np.arange(hx.shape[0]) * dt

# reference for plotting
px_grid = np.linspace(0, hx[:, 0].max() + 2, 500)
py_grid = A_path * np.sin(k_path * px_grid)

fig, axs = plt.subplots(3, 1, figsize=(9, 9))

axs[0].plot(px_grid, py_grid, 'k--', label='reference')
axs[0].plot(hx[:, 0], hx[:, 1], 'b-', label='vehicle')
axs[0].set_xlabel('x (m)'); axs[0].set_ylabel('y (m)')
axs[0].set_title('Path following'); axs[0].axis('equal'); axs[0].legend()

axs[1].plot(t, hx[:, 3], label='v (m/s)')
axs[1].axhline(v_ref, color='k', ls='--', label='v_ref')
axs[1].set_xlabel('t (s)'); axs[1].set_ylabel('speed'); axs[1].legend()

axs[2].plot(t[:-1], hu[:, 0], label='a (m/s^2)')
axs[2].plot(t[:-1], np.degrees(hu[:, 1]), label='delta (deg)')
axs[2].set_xlabel('t (s)'); axs[2].set_ylabel('control'); axs[2].legend()

plt.tight_layout()
plt.savefig('bicycle_mpc_result.png', dpi=120)
plt.show()
print('Done. Plot saved as bicycle_mpc_result.png')