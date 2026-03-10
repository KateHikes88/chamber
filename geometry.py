import numpy as np
import matplotlib.pyplot as plt
from rocketcea.cea_obj_w_units import CEA_Obj
from matplotlib.animation import FuncAnimation, PillowWriter # do animacji

# === ENGINE SPECS ===
OXIDIZER = '98_H2O2'
FUEL = 'Ethanol'
F_t = 500       # Thrust [N]
P_ch = 30e5         # Chamber pressure [Pa]
MR = 3.69
Pe = 101325
P3 = 101325   # Ambient pressure
eta_n = 0.98   # Nozzle efficiency [-]
eta_cs = 0.8   # C_star efficiency [-]

# === CONSTANTS ===
R = 8.31446261815324
g0 = 9.80665
sigma_sb = 5.670374419e-8  # Stefan–Boltzmann [W/m^2/K^4]

# === THRUST CHAMBER GEOM ===
L_ch = 0.08     # [m] cylindrical section length
L_th = 0.003      # [m] throat land length
#d_ch = 0.04105     # [m] chamber diameter
#d_th = 0.01368     # [m] throat diameter
#d_ex = 0.02884     # [m] exit diameter
beta = np.deg2rad(30.0)     # [rad] half angle of converging section
alpha = np.deg2rad(15.0)     # [rad] half angle of diverging section
t_wall = 0.004      # [m] Total chamber wall thickness
omega1 = 1.5    # [-] R_b1 = omega1 * (D_ch/2), typical range: 1.0 – 2.0
omega2 = 1.3    # [-] R_b2 = omega2 * (D_th/2), typical range: 1.0 – 2.0
omega_a = 0.8   # [-] R_a = omega_a * (D_th/2), typical range: 0.5 – 1.0

# === MESH SETTINGS ===
Nx = 200    # [-] Number of nodes along the chamber profile
Nr = 40     # [-] Number of nodes along the chamber thickness
dg = t_wall / (Nr-1)    # [m] Step in normal direction

# === Initialize CEA object ===
ispObj = CEA_Obj(oxName=OXIDIZER, fuelName=FUEL, isp_units='sec', cstar_units='m/s', pressure_units='Pa',
                         temperature_units='K', sonic_velocity_units='m/s', enthalpy_units='J/kg',
                         density_units='kg/m^3', specific_heat_units='J/kg-K', viscosity_units='millipoise',
                         thermal_cond_units='W/cm-degC')

eps = ispObj.get_eps_at_PcOvPe(Pc=P_ch, MR=MR, PcOvPe=P_ch / Pe, frozen=1, frozenAtThroat=1)      # Expansion ratio
c_star = ispObj.get_Cstar(Pc=P_ch, MR=MR)       # C Star
M_exit = ispObj.get_MachNumber(Pc=P_ch, MR=MR, eps=eps, frozen=1, frozenAtThroat=1)       # Exit Mach number
_, _, a_e = ispObj.get_SonicVelocities(Pc=P_ch, MR=MR, eps=eps, frozen=1, frozenAtThroat=1) # Exit sonic velocity
v_e = M_exit * a_e      # Exhaust velocity
Isp = ((eta_cs * eta_n * v_e / g0 + eta_cs * eps * c_star * (Pe - P3) / P_ch / g0) * g0)/g0
T_ch = ispObj.get_Tcomb(Pc=P_ch, MR=MR)

print(f'P_ch = {P_ch / 1e5:.2f} bar | MR = {MR:.2f} |  Tcomb = {T_ch:.2f} | Isp = {Isp:.2f} | eps = {eps:.2f}')

mdot = F_t/Isp/g0
mdot_ox = MR*mdot/(MR+1)
mdot_fu = mdot/(MR+1)
print(f"mdot = {mdot*1000:.2f} g/s | mdot_ox = {mdot_ox*1000:.2f} g/s | mdot_fu = {mdot_fu*1000:.2f} g/s")

mw, k = ispObj.get_Chamber_MolWt_gamma(Pc=P_ch, MR=MR, eps=eps)
A_th = mdot / P_ch * (R*T_ch/(mw/1e3) / (k*(2/(k+1))**((k+1)/(k-1))))**(0.5)
d_th = (4*A_th/np.pi)**(0.5)
A_ex = A_th * eps
d_ex = (4*A_ex/np.pi)**(0.5)
d_ch = 4 * d_th

print(f'd_th = {d_th*1000:.2f} [mm] | d_ex = {d_ex*1000:.2f} [mm] | d_ch = {d_ch*1000:.2f} [mm]')


# RADII BASED ON OMEGA COEFFICIENTS
r_b1 = omega1 * d_ch / 2.0
r_b2 = omega2 * d_th / 2.0
r_a = omega_a * d_th / 2.0

# NODES
x1 = L_ch
y1 = d_ch / 2.0
x2 = r_b1 * np.sin(beta)
y2 = d_ch / 2.0 - r_b1 * (1.0 - np.cos(beta))
y3 = (d_th /2.0) * (1.0 +omega2 * (1.0 - np.cos(beta)))
if y2 <= y3:
    raise ValueError("The condition y2 > y3 is not met: omega1 too large for given beta")
x3 = (y2 - y3) / np.tan(beta)
x4 = r_b2 * np.sin(beta)
y4 = d_th / 2.0
x5 = r_a * np.sin(alpha)
y5 = (d_th /2.0) * (1.0 + omega_a * (1.0 - np.cos(alpha)))
x6 = (d_ex /2.0 - y5) / np.tan(alpha)
y6 = d_ex / 2.0

L_tot = x1 + x2 + x3 + x4 + L_th + x5 + x6

# PROFILE FUNCTION
def chmb_curve(x):
    # Section limits
    s1_end = x1
    s2_end = x1 + x2
    s3_end = x1 + x2 + x3
    s4_end = x1 + x2 + x3 + x4
    s5_end = x1 + x2 + x3 + x4 + L_th
    s6_end = x1 + x2 + x3 + x4 + L_th + x5
    s7_end = L_tot

    # Section 1 - chamber cylinder
    if  0.0 <= x < s1_end:
        return d_ch/2.0
    # Section 2 - arc (chamber outlet)
    elif s1_end <= x < s2_end:
        beta_i = np.arcsin((x - x1) / r_b1)
        return y1 - r_b1 * (1.0 - np.cos(beta_i))
    # Section 3 - converging cone
    elif s2_end<= x < s3_end:
        return  y2 - (x - x1 - x2) * np.tan(beta)
    # Section 4 - arc (throat inlet)
    elif s3_end <= x < s4_end:
        beta_i = np.arcsin((x4 - (x - x1 - x2 - x3)) / r_b2)
        return y3 - r_b2 * (np.cos(beta_i)-np.cos(beta))
    # Section 5 - throat cylinder
    elif s4_end <= x < s5_end:
        return d_th/2.0
    # Section 6 - arc (throat outlet)
    elif s5_end <= x < s6_end:
        beta_i = np.arcsin((x - x1 - x2 - x3 - x4 - L_th) / r_a)
        return y4 + r_a * (1.0 - np.cos(beta_i))
    elif s6_end <= x <=s7_end:
        return y5 + (x - x1 - x2 - x3 - x4 - L_th - x5) * np.tan(alpha)
    else:
        return np.nan

# Find Lstar
x_throat =x1 + x2 + x3 + x4
# integration from injector plane up to throat plane
N_int_Lstar = 2000
xs = np.linspace(0, x_throat, N_int_Lstar)
rs = np.array([chmb_curve(x) for x in xs])
Vc = np.trapezoid(np.pi * rs**2, xs)
L_star = Vc / A_th
print(f"L_star = {L_star:.4f} m")

# PROFILE SAMPLING
#N = 800
#xs = np.linspace(0.0, L_tot, N)
#ys = np.array([chmb_curve(x) for x in xs])

#plt.plot(xs,ys)
#plt.xlabel("Chamber length [m]")
#plt.ylabel("Radius [m]")
#plt.grid(True)
#plt.ylim(bottom=0)
#plt.show()

x_wall = np.linspace(0.0, L_tot, Nx)
r_wall = np.array([chmb_curve(x) for x in x_wall])
# Data storage for physical coordinates of mesh nodes
X = np.zeros((Nx, Nr))
R = np.zeros((Nx, Nr))

# Mesh physical coordinates first layer overwrite
X[:,0] = x_wall
R[:,0] = r_wall

# Thickness loop
for j in range(1, Nr):

    # Axial loop
    for i in range(Nx):

        # Central derivative for internal points
        if 1 <= i <= Nx - 2:
            dr = R[i - 1, j - 1] - R[i + 1, j - 1]
            dx = X[i + 1, j - 1] - X[i - 1, j - 1]

        # One sided derivatives on the edges
        elif i == 0:
            dr = R[i, j - 1] - R[i + 1, j - 1]
            dx = X[i + 1, j - 1] - X[i, j - 1]
        else:  # i == Nx-1
            dr = R[i - 1, j - 1] - R[i, j - 1]
            dx = X[i, j - 1] - X[i - 1, j - 1]

        # Phi normal angle
        phi = np.arctan2(dr, dx)

        # New point in j layer
        X[i, j] = X[i, j - 1] + dg * np.sin(phi)
        R[i, j] = R[i, j - 1] + dg * np.cos(phi)

# Profile lines (constant j)
for j in range(Nr):
    plt.plot(X[:, j], R[:, j], linewidth=0.6, color="k")

# Radial lines (constant i)
for i in range(Nx):
    plt.plot(X[i, :], R[i, :], linewidth=0.6, color="k")

plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.grid(True)
plt.axis("equal")
plt.ylim(bottom=0)
plt.show()

# ============================================================
# Metrics + Jacobian
# ============================================================
def dd_xi(F):
    """dF/dxi with 2nd order central inside, 1st order one sided on edges"""
    d = np.zeros_like(F)
    d[1:-1, :] = 0.5 * (F[2:, :] - F[:-2, :])
    d[0, :] = (F[1, :] - F[0, :])
    d[-1, :] = (F[-1, :] - F[-2, :])
    return d

def dd_eta(F):
    """dF/deta with 2nd order central inside, 1st order one sided on edges"""
    d = np.zeros_like(F)
    d[:, 1:-1] = 0.5 * (F[:, 2:] - F[:, :-2])
    d[:, 0] = (F[:, 1] - F[:, 0])
    d[:, -1] = (F[:, -1] - F[:, -2])
    return d

def d_eta_from_ghost(T_ext):
    """dF/deta with 2nd order central inside using ghosts.
       T_ext: (Nx, Nr+2) -> result: (Nx, Nr)
    """
    return 0.5 * (T_ext[:, 2:] - T_ext[:, :-2])

# Derivatives of mapping
x_xi = dd_xi(X)
x_eta = dd_eta(X)
r_xi = dd_xi(R)
r_eta = dd_eta(R)

# Jacobian
J = x_xi * r_eta - x_eta * r_xi

# Sanity check
print ("J min/max = ", np.min(J), np.max(J))
if np.any(J <= 0):
    print(" Caution! Points with J<=0, inverted or self-intersected elements")

# ============================================================
# Laplacian in physical space using curvilinear domain
# ============================================================

# Metric coefficients
A = (x_eta**2 + r_eta**2) / J
B = -(x_xi * x_eta + r_xi * r_eta) / J
C = (x_xi**2 + r_xi**2) / J

def laplacian(T, A, B, C, J, R, T_ext):
    # derivatives of temperature
    T_xi = dd_xi(T)
    T_eta = d_eta_from_ghost(T_ext)

    # Fluxes in computational domain
    F_xi = R * (A * T_xi + B * T_eta)
    F_eta = R * (B * T_xi + C * T_eta)

    # Divergence in (xi, eta)
    div_xi = dd_xi(F_xi)
    div_eta = dd_eta(F_eta)
    divF = div_xi + div_eta
    return divF / (J * R)

# ============================================================
# Boundary Conditions
# ============================================================

# Physical normal spacing of hot and cold boundary conditions (ghost nodes)
dn_hot  = np.sqrt((X[:, 1] - X[:, 0])**2 + (R[:, 1] - R[:, 0])**2)        # between j=0 and j=1
dn_cold = np.sqrt((X[:, -1] - X[:, -2])**2 + (R[:, -1] - R[:, -2])**2)    # between j=Nr-2 and j=Nr-1

def apply_bc(T, k_wall, *,
             q_hot,
             T_air,
             htc_cold,
             emsv=0.0):
    """
    Returns T_ext with ghost layer in eta:
        T_ext shape: (Nx, Nr+2)
        q > 0 heat flows INTO wall
    """
    # Build extended array with two ghost layers in etha
    T_ext = np.empty((Nx,Nr + 2))
    T_ext[:, 1:-1] = T

    # Axial ends - zero heat flux
    T_ext[0, 1:-1] = T_ext[1, 1:-1]
    T_ext[-1, 1:-1] = T_ext[-2, 1:-1]

    # Hot wall ghost layer
    T_w_hot = T_ext[:,1]
    T_ext[:, 0] = T_w_hot + (dn_hot / k_wall) * q_hot

    # Cold wall ghost layer
    T_w_cold = T_ext[:,-2]

    q_conv_cold = htc_cold * (T_air - T_w_cold)
    q_rad_cold = emsv * sigma_sb * (T_air**4 - T_w_cold**4)
    q_cold = q_conv_cold + q_rad_cold
    T_ext[:, -1] = T_w_cold + (dn_cold / k_wall) * q_cold

    # Corners
    T_ext[0, 0] = T_ext[1, 0]
    T_ext[-1, 0] = T_ext[-2,0]
    T_ext[0, -1] = T_ext[1, -1]
    T_ext[-1, -1] = T_ext[-2, -1]

    return T_ext

# Funkcje pomocnicze do przebiegów w komorze
def area_mach_function(M, k):
    """Isentropic area ratio as a function of Mach"""
    expo = (k+1.0) / (2.0 * (k - 1.0))
    return (1.0 / M) * ((1 + ((k-1)/2 * M**2)) / ((k + 1) / 2))**expo

def mach_from_area_ratio(area_ratio, k, supersonic=False, tol=1e-8, max_iter=200):
    """
    Solve A/A* form Mach using bisection
    subsonic branch:  0 < M < 1
    supersonic branch: M > 1
    """
    if np.isclose(area_ratio, 1.0, atol=1e-8):
        return 1.0

    if supersonic:
        lo, hi = 1.000001, 20
    else:
        lo, hi = 1e-6, 0.999999

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_lo = area_mach_function(lo, k) - area_ratio
        f_mid = area_mach_function(mid, k) - area_ratio

        if abs(f_mid) < tol:
            return mid

        if f_lo * f_mid < 0:
            hi = mid
        else:
            lo = mid

    return 0.5 * (lo +hi)

def recovery_temperature(T_0, M, k, Pr):
    """
    Receovery temperature
    Taw = T_0 * [1 + r*(k-1)/2*M^2] / [1 + (k-1)/2*M^2]
    where r = Pr^(1/3)
    """
    r_rec = Pr ** (1.0 / 3.0)
    num = 1 + r_rec * 0.5 * (k-1) * M**2
    den = 1.0 + 0.5 * (k - 1.0) * M**2
    return T_0 * num / den

# =================================
# HOT GAS SIDE AXIAL DISTRIBUTIONS
# =================================

A_gas = np.pi * r_wall**2    # Local flow areal [m^2]
Arat = A_gas / A_th         # Local A/A*
#cp_gas, mu_gas, _, Pr_gas = ispObj.get_Chamber_Transport(Pc=P_ch, MR=MR, eps=eps, frozen=0)
Pr_gas = 0.74
cp_gas = 2361.5
# = mu_gas / 10000
mu_gas = 9.72e-5

# Mach distributions
M_gas = np.zeros_like(x_wall)

for i, x in enumerate(x_wall):
    if x < x_throat:
        M_gas[i] = mach_from_area_ratio(Arat[i], k, supersonic = False)
    elif x > x_throat:
        M_gas[i] = mach_from_area_ratio(Arat[i], k, supersonic = True)
    else:
        M_gas[i] = 1.0

# Recovery temperature distribution
T_aw = recovery_temperature(T_ch, M_gas, k, Pr_gas)

# =================================
# STATIC GAS PROPERTIES ALONG AXIS
# =================================

# Static temperature
T_static = T_ch / (1.0 + 0.5 * (k - 1.0) * M_gas**2)
# Static pressure
P_static = P_ch / (1.0 + 0.5 * (k - 1.0) * M_gas**2)**(k / (k - 1.0))

# =================================
# RADIATION FROM HOT GASES
# =================================

# Species mass fractions
molWtD, massFracD = ispObj.get_SpeciesMassFractions( Pc=P_ch, MR=MR, eps=eps,
                                            frozen=1, frozenAtThroat=1 )
MF_CO2 = massFracD['*CO2'][1]
MF_H2O = massFracD['H2O'][1]
mw_CO2 = molWtD['*CO2']
mw_H2O = molWtD['H2O']

# Convert mass fractions -> pseudo mole fractions for partial pressures
# For two-species approximation:
n_CO2 = MF_CO2 / mw_CO2
n_H2O = MF_H2O / mw_H2O
n_sum = n_CO2 + n_H2O

X_CO2 = n_CO2 / n_sum
X_H2O = n_H2O / n_sum

# Partial pressures [Pa]
P_CO2 = X_CO2 * P_static
P_H2O = X_H2O * P_static

# Local equivalent radiation length
D_local = 2.0 * r_wall
L_e = 0.6 * D_local

# For the empirical radiation formulas pressures in kg/cm^2 and q will come out in kcal/m^2/h
PA_TO_KGCM2 = 1.019716e-5
KCAL_M2H_TO_W_M2 = 1.163

def q_rad_co2(T_aw, T_wg, P_CO2, L_e):
    """
    Radiation from CO2, returns W/m^2.
    """
    P = P_CO2 * PA_TO_KGCM2
    q_kcal = 3.5 * (P * L_e)**(1.0/3.0) * ((T_aw / 100.0)**3.5 - (T_wg / 100.0)**3.5)
    return q_kcal * KCAL_M2H_TO_W_M2

def q_rad_h2o(T_aw, T_wg, P_H2O, L_e):
    """
    Radiation from H2O, returns W/m^2.
    """
    P = P_H2O * PA_TO_KGCM2
    q_kcal = 3.5 * (P**0.8) * (L_e**0.6) * ((T_aw / 100.0)**3.0 - (T_wg / 100.0)**3.0)
    return q_kcal * KCAL_M2H_TO_W_M2
# =================================
# BARTZ
# =================================
def bartz_sigma(T_wg, T_0, k, M):
    """
    Bartz correction factor sigma
    """
    term_M = 1.0 + 0.5 * (k - 1.0) * M**2
    base = 0.5 * (T_wg/T_0) * term_M + 0.5
    sigma = 1.0 / (base**0.68 * term_M**0.12)
    return sigma

def bartz_htc(T_wg, T_0, k, M, mu, cp, Pr, mdot, A_th, d_th, r_local, A_local):
    """
    Bartz heat transfer coefficient in SI
    """
    sigma = bartz_sigma(T_wg, T_0 ,k , M)
    hg = (
        (0.026 / (d_th**0.2))
        * ((mu**0.2) * cp / (Pr**0.6))
        * ((mdot / A_th)**0.8)
        * ((d_th / (r_local))**0.1)
        * ((A_th / A_local)**0.9)
        * sigma
    )
    return hg



k_wall   = 167.0    # [W/m/K]
rho_wall = 2700.0   # [kg/m^3]
cp_wall  = 896.0    # [J/kg/K]
a_wall = k_wall/(rho_wall*cp_wall)
dt = 1e-4
t_burn = 5.0
steps = int(t_burn / dt)
q_hot = np.zeros(Nx)
T_air = 300.0
htc_cold = 0.0
emsv_cold = 0.8   # emissivity [-]

T = np.full((Nx, Nr), 300.0)

# # Animacja
# frames = []
# times = []
#
# save_every = 1000   # zapisuj co 200 kroków

for _ in range(steps):
    # hot-wall temperature from current solution
    T_wg = T[:, 0]

    # Bartz heat-transfer coefficient
    htc = bartz_htc(
        T_wg=T_wg,
        T_0=T_ch,
        k=k,
        M=M_gas,
        mu=mu_gas,
        cp=cp_gas,
        Pr=Pr_gas,
        mdot=mdot,
        A_th=A_th,
        d_th=d_th,
        r_local=r_b2,
        A_local=A_gas
    )

    # Convective heat flux
    q_conv_hot = htc * (T_aw - T_wg)

    # Radiative heat flux
    q_rad_co2_hot = q_rad_co2(T_aw, T_wg, P_CO2, L_e)
    q_rad_h2o_hot = q_rad_h2o(T_aw, T_wg, P_H2O, L_e)
    q_rad_hot = q_rad_co2_hot + q_rad_h2o_hot

    # Total hot-side heat flux
    #q_hot = q_conv_hot + q_rad_hot
    q_hot = q_conv_hot

    # wall conduction step
    T_ext = apply_bc(T, k_wall, q_hot=q_hot, T_air=T_air, htc_cold=htc_cold, emsv=emsv_cold)
    L = laplacian(T, A, B, C, J, R, T_ext)
    T = T + dt * a_wall * L

    # if _ % save_every == 0:
    #     frames.append(T.copy())
    #     times.append(_ * dt)

print("Test Tmin/Tmax =", T.min(), T.max())

plt.figure()
plt.pcolormesh(X, R, T, shading="auto")
plt.colorbar(label="T [K]")
plt.axis("equal")
plt.title("Test")
plt.show()

plt.figure()
plt.plot(x_wall, M_gas)
plt.xlabel("x [m]")
plt.ylabel("Mach [-]")
plt.grid(True)
plt.title("Mach number")
plt.show()

T_wg = T[:, 0]      # hot-gas-side wall temperature
T_wc = T[:, -1]     # outer wall temperature

plt.figure()
plt.plot(x_wall, np.full_like(x_wall, T_ch), label="T_ch")
plt.plot(x_wall, T_static, label="T_static")
plt.plot(x_wall, T_aw, label="T_aw")
plt.plot(x_wall, T_wg, label="T_wg")
plt.plot(x_wall, T_wc, label="T_wc")

plt.xlabel("x [m]")
plt.ylabel("Temperature [K]")
plt.grid(True)
plt.legend()
plt.title("Temperatures")
plt.show()

plt.figure()
plt.plot(x_wall, htc)
plt.xlabel("x [m]")
plt.ylabel("htc [W/m^2/K]")
plt.grid(True)
plt.title("Bartz heat-transfer coefficient")
plt.show()

plt.figure()
plt.plot(x_wall, P_static / 1e5)
plt.xlabel("x [m]")
plt.ylabel("P_static [bar]")
plt.grid(True)
plt.title("Static pressure")
plt.show()

plt.figure()
plt.plot(x_wall, q_conv_hot / 1e6, label="q_conv")
plt.plot(x_wall, q_rad_hot / 1e6, label="q_rad")
plt.plot(x_wall, q_hot / 1e6, label="q_total")
plt.xlabel("x [m]")
plt.ylabel("Heat flux [MW/m^2]")
plt.grid(True)
plt.legend()
plt.title("Hot-side heat flux components")
plt.show()

# from matplotlib.animation import FuncAnimation, PillowWriter
#
# fig, ax = plt.subplots()
# ax.set_xlabel("x [m]")
# ax.set_ylabel("r [m]")
# ax.set_aspect("equal")
#
# Tmin = min(frame.min() for frame in frames)
# Tmax = max(frame.max() for frame in frames)
#
# def update(frame_idx):
#     ax.clear()
#     ax.set_xlabel("x [m]")
#     ax.set_ylabel("r [m]")
#     ax.set_aspect("equal")
#     cf = ax.contourf(X, R, frames[frame_idx], levels=30, vmin=Tmin, vmax=Tmax)
#     ax.set_title(f"Temperature field, t = {times[frame_idx]:.4f} s")
#     return []
#
# anim = FuncAnimation(fig, update, frames=len(frames), interval=100, blit=False)
# anim.save("temperature_animation.gif", writer=PillowWriter(fps=20))
# plt.show()