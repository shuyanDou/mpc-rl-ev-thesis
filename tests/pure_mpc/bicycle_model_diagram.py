"""
Teaching diagram for the dynamic single-track (bicycle) model used in
bicycle_mpc_dynamic.py.  Generates an annotated figure explaining every
variable and how the equations of motion are built up.

Run:  python tests/bicycle_model_diagram.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Arc

fig = plt.figure(figsize=(15, 10))
gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1], height_ratios=[1, 1])

# =====================================================================
# Panel A : the whole bicycle model in the global frame
# =====================================================================
axA = fig.add_subplot(gs[:, 0])
axA.set_title('Dynamic single-track (bicycle) model', fontsize=14, weight='bold')

# --- geometry (car heading psi tilted for clarity) -------------------
psi = np.deg2rad(25)          # yaw / heading angle for the picture
delta = np.deg2rad(22)        # front steering angle for the picture
lf, lr = 1.6, 1.7             # exaggerated for readability

# centre of gravity
cog = np.array([4.0, 3.0])
# unit vectors of the body frame
e_long = np.array([np.cos(psi),  np.sin(psi)])   # car forward (x_body)
e_lat  = np.array([-np.sin(psi), np.cos(psi)])   # car left    (y_body)

front = cog + lf * e_long
rear  = cog - lr * e_long

# chassis (the "single track")
axA.plot([rear[0], front[0]], [rear[1], front[1]], 'k-', lw=3, zorder=3)

# --- draw the two wheels as little rectangles ------------------------
def wheel(centre, ang, w=0.9, h=0.28, color='k'):
    c, s = np.cos(ang), np.sin(ang)
    corners = np.array([[-w/2,-h/2],[w/2,-h/2],[w/2,h/2],[-w/2,h/2],[-w/2,-h/2]])
    R = np.array([[c,-s],[s,c]])
    pts = (R @ corners.T).T + centre
    axA.fill(pts[:,0], pts[:,1], color=color, zorder=4)

wheel(rear,  psi)                 # rear wheel aligned with body
wheel(front, psi + delta)         # front wheel turned by delta

# --- global frame axes (bottom-left) ---------------------------------
o = np.array([0.3, 0.3])
axA.add_patch(FancyArrowPatch(o, o+[1.4,0], arrowstyle='-|>', mutation_scale=18, color='gray'))
axA.add_patch(FancyArrowPatch(o, o+[0,1.4], arrowstyle='-|>', mutation_scale=18, color='gray'))
axA.text(o[0]+1.5, o[1]-0.1, 'X (global)', color='gray', fontsize=11)
axA.text(o[0]-0.1, o[1]+1.55, 'Y (global)', color='gray', fontsize=11)

# --- CoG marker ------------------------------------------------------
axA.plot(*cog, 'o', color='crimson', ms=9, zorder=6)
axA.text(cog[0]+0.05, cog[1]-0.45, 'CoG\n(X, Y)', color='crimson', fontsize=11, weight='bold')

# --- lf / lr distance brackets ---------------------------------------
def dist_label(p0, p1, txt, off=0.35):
    mid = (p0+p1)/2
    n = np.array([-(p1-p0)[1], (p1-p0)[0]])
    n = n/np.linalg.norm(n)*off
    axA.annotate('', xy=p1+n, xytext=p0+n,
                 arrowprops=dict(arrowstyle='<->', color='teal'))
    axA.text(*(mid+n*2.0), txt, color='teal', fontsize=12, ha='center')
dist_label(cog, front, r'$l_f$')
dist_label(rear, cog,  r'$l_r$')

# --- body-frame velocities vx (forward) and vy (lateral) -------------
axA.add_patch(FancyArrowPatch(cog, cog+1.9*e_long, arrowstyle='-|>',
              mutation_scale=20, color='navy', lw=2.2, zorder=7))
axA.text(*(cog+2.0*e_long+[0.05,0.05]), r'$v_x$  (body fwd)', color='navy', fontsize=12, weight='bold')
axA.add_patch(FancyArrowPatch(cog, cog+1.1*e_lat, arrowstyle='-|>',
              mutation_scale=20, color='darkgreen', lw=2.2, zorder=7))
axA.text(*(cog+1.15*e_lat+[-0.3,0.1]), r'$v_y$', color='darkgreen', fontsize=12, weight='bold')

# --- heading angle psi (between global X and body-x) -----------------
axA.add_patch(Arc(cog, 2.0, 2.0, angle=0, theta1=0, theta2=np.rad2deg(psi), color='purple', lw=2))
axA.text(cog[0]+1.15, cog[1]+0.18, r'$\psi$', color='purple', fontsize=14, weight='bold')
axA.plot([cog[0], cog[0]+1.4],[cog[1],cog[1]],'--',color='purple',lw=1)

# --- yaw rate r : curved arrow about CoG -----------------------------
axA.add_patch(Arc(cog, 1.1, 1.1, angle=0, theta1=200, theta2=320, color='orange', lw=2.5))
axA.add_patch(FancyArrowPatch(cog+0.55*np.array([np.cos(np.deg2rad(320)),np.sin(np.deg2rad(320))]),
              cog+0.55*np.array([np.cos(np.deg2rad(335)),np.sin(np.deg2rad(335))]),
              arrowstyle='-|>', mutation_scale=16, color='orange'))
axA.text(cog[0]-0.1, cog[1]-1.15, r'$r=\dot\psi$ (yaw rate)', color='orange', fontsize=11, weight='bold')

# --- steering angle delta at front wheel -----------------------------
axA.add_patch(Arc(front, 1.6, 1.6, angle=0,
                  theta1=np.rad2deg(psi), theta2=np.rad2deg(psi+delta), color='red', lw=2))
axA.text(*(front+0.95*e_long+[0.05,0.2]), r'$\delta$', color='red', fontsize=14, weight='bold')
# wheel pointing direction (dashed) and body direction (dashed)
axA.plot([front[0], front[0]+1.3*np.cos(psi)],[front[1], front[1]+1.3*np.sin(psi)],
         '--', color='gray', lw=1)

# --- front lateral tyre force Fyf (perp to front wheel) --------------
e_lat_f = np.array([-np.sin(psi+delta), np.cos(psi+delta)])
axA.add_patch(FancyArrowPatch(front, front+1.3*e_lat_f, arrowstyle='-|>',
              mutation_scale=20, color='magenta', lw=2.2, zorder=7))
axA.text(*(front+1.35*e_lat_f+[0.05,0.05]), r'$F_{yf}$', color='magenta', fontsize=12, weight='bold')

# --- rear lateral tyre force Fyr (perp to body) ----------------------
axA.add_patch(FancyArrowPatch(rear, rear+1.1*e_lat, arrowstyle='-|>',
              mutation_scale=20, color='magenta', lw=2.2, zorder=7))
axA.text(*(rear+1.15*e_lat+[-0.55,0]), r'$F_{yr}$', color='magenta', fontsize=12, weight='bold')

axA.set_xlim(-0.5, 9); axA.set_ylim(-0.3, 8)
axA.set_aspect('equal'); axA.axis('off')

legendtxt = (r"$\bf{States}$ (6): X,Y global pos | $v_x,v_y$ body vel | "
             r"$\psi$ heading | $r$ yaw rate" "\n"
             r"$\bf{Inputs}$ (2): $\delta$ steer angle | $a$ long. accel")
axA.text(-0.3, -0.25, legendtxt, fontsize=10, va='top')

# =====================================================================
# Panel B : slip-angle close-up (front wheel)
# =====================================================================
axB = fig.add_subplot(gs[0, 1])
axB.set_title('Slip angle  $\\alpha_f$  (why the wheel makes a side force)',
              fontsize=12, weight='bold')

c = np.array([0.0, 0.0])
ang_wheel = np.deg2rad(35)     # where the wheel points (delta-ish)
ang_vel   = np.deg2rad(12)     # where the contact patch actually moves
L = 2.4
# wheel pointing direction
axB.add_patch(FancyArrowPatch(c, c+L*np.array([np.cos(ang_wheel),np.sin(ang_wheel)]),
              arrowstyle='-|>', mutation_scale=20, color='black', lw=2.5))
axB.text(L*np.cos(ang_wheel), L*np.sin(ang_wheel)+0.1, 'wheel points\n(rolling dir.)', fontsize=10)
# actual velocity direction of the tyre
axB.add_patch(FancyArrowPatch(c, c+L*np.array([np.cos(ang_vel),np.sin(ang_vel)]),
              arrowstyle='-|>', mutation_scale=20, color='navy', lw=2.5))
axB.text(L*np.cos(ang_vel)+0.05, L*np.sin(ang_vel)-0.25,
         r'velocity $(v_x, v_y{+}l_f r)$', color='navy', fontsize=10)
# the slip angle between them
axB.add_patch(Arc(c, 2.6, 2.6, angle=0, theta1=np.rad2deg(ang_vel),
                  theta2=np.rad2deg(ang_wheel), color='red', lw=2))
axB.text(1.45, 0.55, r'$\alpha_f$', color='red', fontsize=15, weight='bold')
# resulting lateral force
e_perp = np.array([-np.sin(ang_wheel), np.cos(ang_wheel)])
axB.add_patch(FancyArrowPatch(c+1.2*np.array([np.cos(ang_wheel),np.sin(ang_wheel)]),
              c+1.2*np.array([np.cos(ang_wheel),np.sin(ang_wheel)])+1.0*e_perp,
              arrowstyle='-|>', mutation_scale=18, color='magenta', lw=2))
axB.text(0.1, 1.7, r'$F_{yf}=C_f\,\tan\alpha_f$', color='magenta', fontsize=12, weight='bold')
axB.set_xlim(-0.6, 3.2); axB.set_ylim(-0.6, 2.6)
axB.set_aspect('equal'); axB.axis('off')

# =====================================================================
# Panel C : linear tyre law  Fy = C * tan(alpha)
# =====================================================================
axC = fig.add_subplot(gs[1, 1])
axC.set_title('Linear tyre law', fontsize=12, weight='bold')
alpha = np.linspace(-np.deg2rad(12), np.deg2rad(12), 200)
Cf = 2*86845.0
axC.plot(np.rad2deg(alpha), Cf*np.tan(alpha)/1000, 'm-', lw=2.5,
         label=r'$F_y = C\,\tan\alpha$')
axC.axhline(0, color='gray', lw=0.8); axC.axvline(0, color='gray', lw=0.8)
axC.set_xlabel(r'slip angle $\alpha$  (deg)')
axC.set_ylabel(r'lateral force $F_y$  (kN)')
axC.annotate('slope = C\n(cornering\n stiffness)', xy=(4, Cf*np.tan(np.deg2rad(4))/1000),
             xytext=(5.5, 2), fontsize=10,
             arrowprops=dict(arrowstyle='->', color='black'))
axC.legend(fontsize=11); axC.grid(alpha=0.3)

plt.tight_layout()
out = 'bicycle_model_diagram.png'
plt.savefig(out, dpi=130)
print(f'Saved {out}')
