"""
Dynamic Bicycle MPC — double lane change (DLC), linear tyres.

Here we use the *dynamic* single-track (bicycle) model with a
**linear tyre** law, and steer the car through a double-lane-change path
using a plain (no-learning) MPC built with **direct multiple shooting**.

The vehicle parameters and the tyre law are taken from the group's MATLAB
framework so that this script stays consistent with the rest of the thesis:

    data_from_group/DefaultVehicle.m   -> mass, lf, lr, Izz, max steer angle
    data_from_group/tireForcesLinear.m -> linear tyre law  Fy = Cy * tan(alpha)

------------------------------------------------------------------
Model
------------------------------------------------------------------
State (6) — same ordering as DefaultVehicle.m x(1..6):
    x = [X, Y, vx, vy, psi, r]
        X, Y   : global (inertial) position of the CoG     [m]
        vx, vy : body-frame longitudinal / lateral velocity [m/s]
        psi    : yaw (heading) angle                        [rad]
        r      : yaw rate  (= d psi / dt)                   [rad/s]

Input (2):  u = [delta, a]
        delta : front steering angle                        [rad]
        a     : longitudinal acceleration command           [m/s^2]

    (The group model actually carries delta as a *state* x(7) and uses the
     steering *rate* as the input, limited by maxSteerRate.  We use delta
     directly as an input here to keep this learning example minimal.)

Linear tyre model (data_from_group/tireForcesLinear.m, lumped per axle):
    alpha_f = delta - atan((vy + lf*r)/vx)    front slip angle
    alpha_r =       - atan((vy - lr*r)/vx)    rear  slip angle
    Fyf = Cf * tan(alpha_f)
    Fyr = Cr * tan(alpha_r)
    The .m file gives the per-tyre stiffness Ca = [86845, 79003] N/rad and
    scales by 4/numWheels.  For a 2-wheel (bicycle) axle that is 2x per axle:
    Cf = 2 * 86845,  Cr = 2 * 79003.

Equations of motion (planar single-track, CoG frame):
    Xdot   = vx*cos(psi) - vy*sin(psi)
    Ydot   = vx*sin(psi) + vy*cos(psi)
    vxdot  = a + vy*r
    vydot  = (Fyf*cos(delta) + Fyr)/m - vx*r
    psidot = r
    rdot   = (lf*Fyf*cos(delta) - lr*Fyr)/Izz

Note vx appears in the slip-angle denominators, so the model is only valid
for vx > 0.  We start at the target speed and keep a lower bound vx >= vx_min.

------------------------------------------------------------------
Why "direct multiple shooting"?
------------------------------------------------------------------
Both the states X[:, 0..N] and the inputs U[:, 0..N-1] are optimisation
variables.  The dynamics are enforced as *equality constraints* between
consecutive nodes ("defects"):

        X[:, k+1] = F(X[:, k], U[:, k])          k = 0 .. N-1

This keeps the NLP well-conditioned (vs. single shooting, which substitutes
the whole trajectory into the cost and becomes very nonlinear for long N).
"""

import casadi as ca
import numpy as np
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# 1) Vehicle, tyre & MPC parameters   (from data_from_group/*)
# ------------------------------------------------------------
m   = 2287.2      # mass                          (kg)   DefaultVehicle.mass
Iz  = 3499.319    # yaw inertia                   (kg m^2) DefaultVehicle.Izz
lf  = 1.357       # CoG -> front axle             (m)    lenCoG2frontAxle
lr  = 1.380       # CoG -> rear  axle             (m)    lenCoG2rearAxle

# linear-tyre cornering stiffness, lumped per axle (= 2 x per-tyre value)
Cf  = 2 * 86845.0   # front axle cornering stiffness (N/rad)
Cr  = 2 * 79003.0   # rear  axle cornering stiffness (N/rad)

max_steer = 40 * np.pi / 180   # max steering angle (rad)   DefaultVehicle

dt     = 0.05     # sampling time                 (s)
N      = 30       # prediction horizon (steps)    -> 1.5 s look-ahead
sim_T  = 9.0      # total simulation time         (s)
vx_ref = 30.0     # target longitudinal speed     (m/s)
vx_min = 1.0      # lower bound to keep slip angles well-defined (m/s)

# Double-lane-change geometry (a smooth, symmetric "out-and-back" bump).
dlc_W  = 3.5      # lateral lane offset           (m)
dlc_X1 = 30.0     # centre of the 1st transition  (m)
dlc_X2 = 75.0     # centre of the 2nd transition  (m)
dlc_k  = 0.25     # transition sharpness          (1/m)

# state-vector indices (DefaultVehicle.m ordering)
iX, iY, iVX, iVY, iPSI, iR = range(6)


# ------------------------------------------------------------
# 2) Symbolic continuous-time dynamics + RK4 discretisation
# ------------------------------------------------------------
nx, nu = 6, 2
x_sym = ca.SX.sym('x', nx)
u_sym = ca.SX.sym('u', nu)

X_, Y_, vx, vy, psi, r = (x_sym[i] for i in range(nx))
delta, a               = u_sym[0], u_sym[1]

# linear tyre slip angles and lateral forces (Fy = C * tan(alpha))
alpha_f = delta - ca.atan((vy + lf * r) / vx)
alpha_r =       - ca.atan((vy - lr * r) / vx)
Fyf = Cf * ca.tan(alpha_f)
Fyr = Cr * ca.tan(alpha_r)

xdot = ca.vertcat(
    vx * ca.cos(psi) - vy * ca.sin(psi),                  # Xdot
    vx * ca.sin(psi) + vy * ca.cos(psi),                  # Ydot
    a + vy * r,                                           # vxdot
    (Fyf * ca.cos(delta) + Fyr) / m - vx * r,             # vydot
    r,                                                    # psidot
    (lf * Fyf * ca.cos(delta) - lr * Fyr) / Iz,           # rdot
)
f_cont = ca.Function('f_cont', [x_sym, u_sym], [xdot])


def rk4_step(x, u, h):
    """One explicit RK4 integration step of the continuous dynamics."""
    k1 = f_cont(x,            u)
    k2 = f_cont(x + h/2 * k1, u)
    k3 = f_cont(x + h/2 * k2, u)
    k4 = f_cont(x + h   * k3, u)
    return x + h/6 * (k1 + 2*k2 + 2*k3 + k4)


# ------------------------------------------------------------
# 3) Build the NLP using direct multiple shooting
# ------------------------------------------------------------
X = ca.SX.sym('X', nx, N + 1)    # state trajectory   (decision vars)
U = ca.SX.sym('U', nu, N)        # control trajectory (decision vars)
P = ca.SX.sym('P', nx + nx * N)  # params: x0, then N reference states

# tracking weights on [X, Y, vx, vy, psi, r] — track lateral / speed / heading
Q = np.diag([0.0, 200.0, 10.0, 0.0, 100.0, 0.0])
# effort weights on [delta, a]
R = np.diag([5.0, 1.0])

cost = 0
g    = [X[:, 0] - P[0:nx]]        # initial-state equality constraint

for k in range(N):
    x_ref_k = P[nx + k*nx : nx + (k+1)*nx]
    err     = X[:, k] - x_ref_k
    cost   += err.T @ Q @ err + U[:, k].T @ R @ U[:, k]
    # multiple-shooting dynamics defect: x_{k+1} must equal F(x_k, u_k)
    g.append(X[:, k+1] - rk4_step(X[:, k], U[:, k], dt))

# terminal cost (heavier, to anchor the end of the horizon)
err_N = X[:, N] - P[nx + (N-1)*nx : nx + N*nx]
cost += err_N.T @ (10 * Q) @ err_N

opt_vars = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))
nlp = {'x': opt_vars, 'f': cost, 'g': ca.vertcat(*g), 'p': P}
solver = ca.nlpsol(
    'solver', 'ipopt', nlp,
    {'print_time': False, 'ipopt.print_level': 0, 'ipopt.sb': 'yes'},
)

# ---- variable bounds -------------------------------------------------
lbx = -np.inf * np.ones(opt_vars.shape[0])
ubx =  np.inf * np.ones(opt_vars.shape[0])
nX  = nx * (N + 1)                       # offset where the U block starts

# keep vx >= vx_min on every state node (avoid slip-angle singularity)
for k in range(N + 1):
    lbx[k*nx + iVX] = vx_min

# input bounds: |delta| <= max_steer (group), accel in [-5, 3] m/s^2
for k in range(N):
    lbx[nX + k*nu + 0] = -max_steer;  ubx[nX + k*nu + 0] = max_steer
    lbx[nX + k*nu + 1] = -5.0;        ubx[nX + k*nu + 1] = 3.0

# all dynamics defects (and the x0 constraint) must equal zero
lbg = np.zeros(nx * (N + 1))
ubg = np.zeros(nx * (N + 1))


# ------------------------------------------------------------
# 4) Double-lane-change reference generator
# ------------------------------------------------------------
def dlc_lateral(Xpos):
    """Reference lateral position Y_ref(X) — a smooth out-and-back bump."""
    return 0.5 * dlc_W * (np.tanh(dlc_k * (Xpos - dlc_X1))
                          - np.tanh(dlc_k * (Xpos - dlc_X2)))


def dlc_heading(Xpos):
    """Reference heading psi_ref(X) = atan(dY/dX) from the path tangent."""
    sech2 = lambda z: 1.0 / np.cosh(z)**2
    dYdX = 0.5 * dlc_W * dlc_k * (sech2(dlc_k * (Xpos - dlc_X1))
                                  - sech2(dlc_k * (Xpos - dlc_X2)))
    return np.arctan(dYdX)


def make_reference(x_cur):
    """Build N reference states ahead of the current vehicle.

    The path is parameterised by global X.  We predict the X-position at
    each horizon node assuming the car holds vx_ref, then read Y_ref and
    psi_ref off the DLC profile.  vy_ref and r_ref are left at 0.
    Columns follow the state ordering [X, Y, vx, vy, psi, r].
    """
    refs = []
    X_cur = float(x_cur[iX])
    for k in range(N):
        X_r   = X_cur + vx_ref * dt * (k + 1)
        ref_k = np.array([X_r,
                          dlc_lateral(X_r),
                          vx_ref,
                          0.0,
                          dlc_heading(X_r),
                          0.0])
        refs.append(ref_k)
    return np.concatenate(refs)


# ------------------------------------------------------------
# 5) Closed-loop simulation (receding horizon)
# ------------------------------------------------------------
# start on the centreline, already at target speed: [X, Y, vx, vy, psi, r]
x_cur = np.array([0.0, 0.0, vx_ref, 0.0, 0.0, 0.0])
history_x, history_u = [x_cur.copy()], []

# warm-start initial guess
init = np.concatenate([np.tile(x_cur, N + 1), np.zeros(nu * N)])

n_steps = int(sim_T / dt)
for step in range(n_steps):
    p_val = np.concatenate([x_cur, make_reference(x_cur)])
    sol   = solver(x0=init, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg, p=p_val)
    sol_x = sol['x'].full().flatten()

    # apply only the first control move (receding-horizon principle)
    u_apply = sol_x[nX : nX + nu]
    x_cur   = np.array(rk4_step(x_cur, u_apply, dt)).flatten()

    history_x.append(x_cur.copy())
    history_u.append(u_apply.copy())

    # warm-start the next solve with this solution
    init = sol_x


# ------------------------------------------------------------
# 6) Plot
# ------------------------------------------------------------
hx = np.array(history_x)
hu = np.array(history_u)
t  = np.arange(hx.shape[0]) * dt

X_grid = np.linspace(0, hx[:, iX].max() + 5, 600)
Yref   = dlc_lateral(X_grid)

fig, axs = plt.subplots(4, 1, figsize=(9, 11))

axs[0].plot(X_grid, Yref, 'k--', label='DLC reference')
axs[0].plot(hx[:, iX], hx[:, iY], 'b-', label='vehicle')
axs[0].set_xlabel('X (m)'); axs[0].set_ylabel('Y (m)')
axs[0].set_title('Double lane change — path following')
axs[0].axis('equal'); axs[0].legend()

axs[1].plot(t, hx[:, iVX], label='vx (m/s)')
axs[1].axhline(vx_ref, color='k', ls='--', label='vx_ref')
axs[1].set_xlabel('t (s)'); axs[1].set_ylabel('speed'); axs[1].legend()

axs[2].plot(t, np.degrees(hx[:, iPSI]), label='psi (deg)')
axs[2].plot(t, np.degrees(hx[:, iR]),   label='yaw rate (deg/s)')
axs[2].set_xlabel('t (s)'); axs[2].set_ylabel('heading / yaw'); axs[2].legend()

axs[3].plot(t[:-1], np.degrees(hu[:, 0]), label='delta (deg)')
axs[3].plot(t[:-1], hu[:, 1],             label='a (m/s^2)')
axs[3].set_xlabel('t (s)'); axs[3].set_ylabel('control'); axs[3].legend()

plt.tight_layout()
plt.savefig('bicycle_mpc_dynamic_result.png', dpi=120)
print('Done. Plot saved as bicycle_mpc_dynamic_result.png')
