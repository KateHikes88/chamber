import numpy as np
import gmsh
import meshio
import matplotlib.pyplot as plt
import os
import pandas as pd

from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from matplotlib.tri import Triangulation

from rocketcea.cea_obj_w_units import CEA_Obj

# ============================================================
# USER SETTINGS
# ============================================================

MESH_FILE = "chamber_mesh.msh"
GENERATE_MESH = True
SHOW_MESH_PLOT = True

# ============================================================
# ENGINE SPECS
# ============================================================

OXIDIZER = '98_H2O2'
FUEL = 'Ethanol'
F_t = 500.0
P_ch = 30e5
MR = 3.69
Pe = 101325.0
P3 = 101325.0
eta_n = 0.98
eta_cs = 0.8

# ============================================================
# CONSTANTS
# ============================================================

R_univ = 8.31446261815324
g0 = 9.80665
sigma_sb = 5.670374419e-8

# ============================================================
# THRUST CHAMBER GEOMETRY
# ============================================================

L_ch = 0.08
L_th = 0.003
beta = np.deg2rad(30.0)
alpha = np.deg2rad(15.0)
omega1 = 1.5
omega2 = 1.3
omega_a = 0.8
# OUTER WALL GEOMETRY
d_out_1 = 0.080
d_out_2 = 0.068
d_out_3 = 0.060

x_step_1 = 0.090
x_step_2 = 0.125
# ============================================================
# MESH SETTINGS
# ============================================================

lc_mesh = 0.001
geom_to_mesh_ratio = 3.0
min_N_wall = 120

# ============================================================
# WALL MATERIAL
# ============================================================

MATERIALS_DIR = "materials"
WALL_MATERIAL = "6061_T6"

# ============================================================
# TIME SETTINGS
# ============================================================

dt = 1.0e-1
t_end = 2.0
n_steps = int(np.ceil(t_end / dt))

T_init = 300.0

# ============================================================
# COLD SIDE BC
# ============================================================

T_air = 300.0
htc_cold = 0.0
emiss_cold = 0.8

# ============================================================
# OPTIONS
# ============================================================

include_hot_radiation = True
save_every = max(1, n_steps // 100)

# ============================================================
# INITIALIZE CEA OBJECT
# ============================================================

ispObj = CEA_Obj(
    oxName=OXIDIZER,
    fuelName=FUEL,
    isp_units='sec',
    cstar_units='m/s',
    pressure_units='Pa',
    temperature_units='K',
    sonic_velocity_units='m/s',
    enthalpy_units='J/kg',
    density_units='kg/m^3',
    specific_heat_units='J/kg-K',
    viscosity_units='millipoise',
    thermal_cond_units='W/cm-degC'
)

# ============================================================
# ENGINE / GAS CALCULATIONS
# ============================================================

eps = ispObj.get_eps_at_PcOvPe(
    Pc=P_ch, MR=MR, PcOvPe=P_ch / Pe, frozen=1, frozenAtThroat=0
)
c_star = ispObj.get_Cstar(Pc=P_ch, MR=MR)
M_exit = ispObj.get_MachNumber(
    Pc=P_ch, MR=MR, eps=eps, frozen=1, frozenAtThroat=0
)
_, _, a_e = ispObj.get_SonicVelocities(
    Pc=P_ch, MR=MR, eps=eps, frozen=1, frozenAtThroat=0
)
v_e = M_exit * a_e
Isp = ((eta_cs * eta_n * v_e / g0 + eta_cs * eps * c_star * (Pe - P3) / P_ch / g0) * g0) / g0
T_ch = ispObj.get_Tcomb(Pc=P_ch, MR=MR)

print(f'P_ch = {P_ch / 1e5:.2f} bar | MR = {MR:.2f} | Tcomb = {T_ch:.2f} K | Isp = {Isp:.2f} s | eps = {eps:.2f}')

mdot = F_t / Isp / g0
mdot_ox = MR * mdot / (MR + 1.0)
mdot_fu = mdot / (MR + 1.0)
print(f"mdot = {mdot*1000:.2f} g/s | mdot_ox = {mdot_ox*1000:.2f} g/s | mdot_fu = {mdot_fu*1000:.2f} g/s")

mw, k_gas = ispObj.get_Chamber_MolWt_gamma(Pc=P_ch, MR=MR, eps=eps)
A_th = mdot / P_ch * (
    R_univ * T_ch / (mw / 1e3) / (k_gas * (2.0 / (k_gas + 1.0)) ** ((k_gas + 1.0) / (k_gas - 1.0)))
) ** 0.5
d_th = (4.0 * A_th / np.pi) ** 0.5
A_ex = A_th * eps
d_ex = (4.0 * A_ex / np.pi) ** 0.5
d_ch = 4.0 * d_th

print(f'd_th = {d_th*1000:.2f} mm | d_ex = {d_ex*1000:.2f} mm | d_ch = {d_ch*1000:.2f} mm')

# ============================================================
# RADII BASED ON OMEGA COEFFICIENTS
# ============================================================

r_b1 = omega1 * d_ch / 2.0
r_b2 = omega2 * d_th / 2.0
r_a = omega_a * d_th / 2.0

# ============================================================
# INNER PROFILE GEOMETRY
# ============================================================

x1 = L_ch
y1 = d_ch / 2.0

x2 = r_b1 * np.sin(beta)
y2 = d_ch / 2.0 - r_b1 * (1.0 - np.cos(beta))

y3 = (d_th / 2.0) * (1.0 + omega2 * (1.0 - np.cos(beta)))
if y2 <= y3:
    raise ValueError("Condition y2 > y3 is not met: omega1 too large for given beta")

x3 = (y2 - y3) / np.tan(beta)

x4 = r_b2 * np.sin(beta)
y4 = d_th / 2.0

x5 = r_a * np.sin(alpha)
y5 = (d_th / 2.0) * (1.0 + omega_a * (1.0 - np.cos(alpha)))

x6 = (d_ex / 2.0 - y5) / np.tan(alpha)
y6 = d_ex / 2.0

L_tot = x1 + x2 + x3 + x4 + L_th + x5 + x6
x_throat = x1 + x2 + x3 + x4

# ============================================================
# PROFILE FUNCTION
# ============================================================

def chmb_curve(x):
    s1_end = x1
    s2_end = x1 + x2
    s3_end = x1 + x2 + x3
    s4_end = x1 + x2 + x3 + x4
    s5_end = x1 + x2 + x3 + x4 + L_th
    s6_end = x1 + x2 + x3 + x4 + L_th + x5
    s7_end = L_tot

    if 0.0 <= x < s1_end:
        return d_ch / 2.0

    elif s1_end <= x < s2_end:
        beta_i = np.arcsin((x - x1) / r_b1)
        return y1 - r_b1 * (1.0 - np.cos(beta_i))

    elif s2_end <= x < s3_end:
        return y2 - (x - x1 - x2) * np.tan(beta)

    elif s3_end <= x < s4_end:
        beta_i = np.arcsin((x4 - (x - x1 - x2 - x3)) / r_b2)
        return y3 - r_b2 * (np.cos(beta_i) - np.cos(beta))

    elif s4_end <= x < s5_end:
        return d_th / 2.0

    elif s5_end <= x < s6_end:
        beta_i = np.arcsin((x - x1 - x2 - x3 - x4 - L_th) / r_a)
        return y4 + r_a * (1.0 - np.cos(beta_i))

    elif s6_end <= x <= s7_end:
        return y5 + (x - x1 - x2 - x3 - x4 - L_th - x5) * np.tan(alpha)

    else:
        return np.nan

def outer_wall_curve(x):
    if 0.0 <= x < x_step_1:
        return d_out_1 / 2.0
    elif x_step_1 <= x < x_step_2:
        return d_out_2 / 2.0
    elif x_step_2 <= x <= L_tot:
        return d_out_3 / 2.0
    else:
        return np.nan
# ============================================================
# FIND L*
# ============================================================

N_int_Lstar = 2000
xs = np.linspace(0.0, x_throat, N_int_Lstar)
rs = np.array([chmb_curve(x) for x in xs])
Vc = np.trapezoid(np.pi * rs**2, xs)
L_star = Vc / A_th

print(f"L_star = {L_star:.4f} m")
print(f"Total profile length in x-direction L_tot = {L_tot:.6f} m")

# ============================================================
# MATERIAL PROPERTY HANDLING
# ============================================================

class TemperatureDependentMaterial:
    def __init__(self, filepath):
        df = pd.read_excel(filepath)

        required_cols = ["temperature", "density", "cp", "k"]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing material properties: {filepath}: {missing}")

        df = df.sort_values("temperature").reset_index(drop=True)

        self.name = os.path.splitext(os.path.basename(filepath))[0]
        self.T_tab = df["temperature"].to_numpy(dtype=float)
        self.rho_tab = df["density"].to_numpy(dtype=float)
        self.cp_tab = df["cp"].to_numpy(dtype=float)
        self.k_tab = df["k"].to_numpy(dtype=float)

        if len(self.T_tab) < 2:
            raise ValueError(f"The {filepath} file must contain at least 2 lines of data")

        if np.any(np.diff(self.T_tab) <= 0.0):
            raise ValueError(f"Column 'temperature' in {filepath} must be strictly increasing")

    def rho(self, T):
        T = np.asarray(T, dtype=float)
        return np.interp(
            T, self.T_tab, self.rho_tab,
            left=self.rho_tab[0],
            right=self.rho_tab[-1]
        )

    def cp(self, T):
        T = np.asarray(T, dtype=float)
        return np.interp(
            T, self.T_tab, self.cp_tab,
            left=self.cp_tab[0],
            right=self.cp_tab[-1]
        )

    def k(self, T):
        T = np.asarray(T, dtype=float)
        return np.interp(
            T, self.T_tab, self.k_tab,
            left=self.k_tab[0],
            right=self.k_tab[-1]
        )

    def summary(self):
        print(f"\nWall material: {self.name}")
        print(f"T range: {self.T_tab[0]:.1f} K -> {self.T_tab[-1]:.1f} K")
        print(f"rho(Tmin/Tmax): {self.rho_tab[0]:.3f} / {self.rho_tab[-1]:.3f}")
        print(f"cp(Tmin/Tmax):  {self.cp_tab[0]:.3f} / {self.cp_tab[-1]:.3f}")
        print(f"k(Tmin/Tmax):   {self.k_tab[0]:.3f} / {self.k_tab[-1]:.3f}")

def load_wall_material(material_name, materials_dir=MATERIALS_DIR):
    filepath = os.path.join(materials_dir, f"{material_name}.xlsx")
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Nie znaleziono pliku materiału: {filepath}")
    material = TemperatureDependentMaterial(filepath)
    material.summary()
    return material
# ============================================================
# MESH GENERATION HELPERS
# ============================================================

def generate_mesh():
    ds_geom = lc_mesh / geom_to_mesh_ratio
    N_wall = max(min_N_wall, int(np.ceil(L_tot / ds_geom)) + 1)

    if not (0.0 < x_step_1 < x_step_2 < L_tot):
        raise ValueError("Musi być spełnione: 0 < x_step_1 < x_step_2 < L_tot")

    x_in = np.linspace(0.0, L_tot, N_wall)
    r_in = np.array([chmb_curve(x) for x in x_in])

    if np.any(~np.isfinite(r_in)):
        raise ValueError("Inner wall contains invalid values")

    mask_1 = x_in <= x_step_1
    mask_2 = (x_in >= x_step_1) & (x_in <= x_step_2)
    mask_3 = x_in >= x_step_2

    if d_out_1 / 2.0 <= np.max(r_in[mask_1]):
        raise ValueError("d_out_1 jest za małe - outer wall przecina inner wall w segmencie 1")

    if d_out_2 / 2.0 <= np.max(r_in[mask_2]):
        raise ValueError("d_out_2 jest za małe - outer wall przecina inner wall w segmencie 2")

    if d_out_3 / 2.0 <= np.max(r_in[mask_3]):
        raise ValueError("d_out_3 jest za małe - outer wall przecina inner wall w segmencie 3")

    print(f"N_wall = {N_wall}")
    print(f"Mean geometry sampling step = {L_tot / (N_wall - 1):.6e} m")
    print(f"Mesh characteristic length lc_mesh = {lc_mesh:.6e} m")

    gmsh.initialize()
    gmsh.model.add("chamber_mesh")
    geo = gmsh.model.geo

    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lc_mesh)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lc_mesh)
    gmsh.option.setNumber("Mesh.Algorithm", 6)

    # --------------------------------------------------------
    # INNER WALL
    # --------------------------------------------------------
    p_inner = []
    for x, r in zip(x_in, r_in):
        p_inner.append(geo.addPoint(float(x), float(r), 0.0, lc_mesh))

    inner_curve = geo.addSpline(p_inner)

    # --------------------------------------------------------
    # OUTER WALL: 3 cylindry + 2 uskoki
    # --------------------------------------------------------
    p_o0 = geo.addPoint(0.0,             float(d_out_1 / 2.0), 0.0, lc_mesh)
    p_o1 = geo.addPoint(float(x_step_1), float(d_out_1 / 2.0), 0.0, lc_mesh)
    p_o2 = geo.addPoint(float(x_step_1), float(d_out_2 / 2.0), 0.0, lc_mesh)
    p_o3 = geo.addPoint(float(x_step_2), float(d_out_2 / 2.0), 0.0, lc_mesh)
    p_o4 = geo.addPoint(float(x_step_2), float(d_out_3 / 2.0), 0.0, lc_mesh)
    p_o5 = geo.addPoint(float(L_tot),    float(d_out_3 / 2.0), 0.0, lc_mesh)

    right_line   = geo.addLine(p_inner[-1], p_o5)

    outer_line_3 = geo.addLine(p_o5, p_o4)   # prawy cylinder
    outer_step_2 = geo.addLine(p_o4, p_o3)   # drugi uskok
    outer_line_2 = geo.addLine(p_o3, p_o2)   # środkowy cylinder
    outer_step_1 = geo.addLine(p_o2, p_o1)   # pierwszy uskok
    outer_line_1 = geo.addLine(p_o1, p_o0)   # lewy cylinder

    left_line = geo.addLine(p_o0, p_inner[0])

    curve_loop = geo.addCurveLoop([
        inner_curve,
        right_line,
        outer_line_3,
        outer_step_2,
        outer_line_2,
        outer_step_1,
        outer_line_1,
        left_line
    ])
    surface = geo.addPlaneSurface([curve_loop])

    geo.synchronize()

    # --------------------------------------------------------
    # PHYSICAL GROUPS
    # --------------------------------------------------------
    tag_hot = 1
    tag_cold = 2
    tag_left = 3
    tag_right = 4
    tag_domain = 10

    # opcjonalnie osobne tagi dla segmentów outer wall
    tag_cold_1 = 21
    tag_cold_step_1 = 22
    tag_cold_2 = 23
    tag_cold_step_2 = 24
    tag_cold_3 = 25

    gmsh.model.addPhysicalGroup(1, [inner_curve], tag_hot)
    gmsh.model.setPhysicalName(1, tag_hot, "hot_wall")

    gmsh.model.addPhysicalGroup(1, [outer_line_1, outer_step_1, outer_line_2, outer_step_2, outer_line_3], tag_cold)
    gmsh.model.setPhysicalName(1, tag_cold, "cold_wall")

    gmsh.model.addPhysicalGroup(1, [outer_line_1], tag_cold_1)
    gmsh.model.setPhysicalName(1, tag_cold_1, "cold_wall_1")

    gmsh.model.addPhysicalGroup(1, [outer_step_1], tag_cold_step_1)
    gmsh.model.setPhysicalName(1, tag_cold_step_1, "cold_wall_step_1")

    gmsh.model.addPhysicalGroup(1, [outer_line_2], tag_cold_2)
    gmsh.model.setPhysicalName(1, tag_cold_2, "cold_wall_2")

    gmsh.model.addPhysicalGroup(1, [outer_step_2], tag_cold_step_2)
    gmsh.model.setPhysicalName(1, tag_cold_step_2, "cold_wall_step_2")

    gmsh.model.addPhysicalGroup(1, [outer_line_3], tag_cold_3)
    gmsh.model.setPhysicalName(1, tag_cold_3, "cold_wall_3")

    gmsh.model.addPhysicalGroup(1, [left_line], tag_left)
    gmsh.model.setPhysicalName(1, tag_left, "left_end")

    gmsh.model.addPhysicalGroup(1, [right_line], tag_right)
    gmsh.model.setPhysicalName(1, tag_right, "right_end")

    gmsh.model.addPhysicalGroup(2, [surface], tag_domain)
    gmsh.model.setPhysicalName(2, tag_domain, "wall_domain")

    gmsh.model.mesh.generate(2)
    gmsh.write(MESH_FILE)
    gmsh.finalize()

    print(f"Mesh written to {MESH_FILE}")

    if SHOW_MESH_PLOT:
        mesh_preview = meshio.read(MESH_FILE)
        points_preview = mesh_preview.points[:, :2]

        triangles_preview = None
        for cell_block in mesh_preview.cells:
            if cell_block.type == "triangle":
                triangles_preview = cell_block.data
                break

        if triangles_preview is None:
            raise RuntimeError("No triangle cells found in mesh")

        x_out_plot = np.array([0.0, x_step_1, x_step_1, x_step_2, x_step_2, L_tot])
        r_out_plot = np.array([
            d_out_1 / 2.0,
            d_out_1 / 2.0,
            d_out_2 / 2.0,
            d_out_2 / 2.0,
            d_out_3 / 2.0,
            d_out_3 / 2.0
        ])

        plt.figure(figsize=(14, 5))
        plt.triplot(
            points_preview[:, 0],
            points_preview[:, 1],
            triangles_preview,
            linewidth=0.35,
            color="tab:blue"
        )
        plt.plot(x_in, r_in, color="red", linewidth=1.2, label="inner wall")
        plt.plot(x_out_plot, r_out_plot, color="blue", linewidth=1.6, label="outer wall")
        plt.xlabel("x [m]")
        plt.ylabel("r [m]")
        plt.axis("equal")
        plt.grid(True)
        plt.legend()
        plt.title("Mesh")
        plt.show()

# ============================================================
# AXIAL GAS TABLES
# ============================================================

def area_mach_function(M, k):
    expo = (k + 1.0) / (2.0 * (k - 1.0))
    return (1.0 / M) * ((1.0 + ((k - 1.0) / 2.0) * M**2) / ((k + 1.0) / 2.0))**expo


def mach_from_area_ratio(area_ratio, k, supersonic=False, tol=1e-8, max_iter=200):
    if np.isclose(area_ratio, 1.0, atol=1e-8):
        return 1.0

    if supersonic:
        lo, hi = 1.000001, 20.0
    else:
        lo, hi = 1e-6, 0.999999

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_lo = area_mach_function(lo, k) - area_ratio
        f_mid = area_mach_function(mid, k) - area_ratio

        if abs(f_mid) < tol:
            return mid

        if f_lo * f_mid < 0.0:
            hi = mid
        else:
            lo = mid

    return 0.5 * (lo + hi)


def recovery_temperature(T_0, M, k, Pr):
    r_rec = Pr ** (1.0 / 3.0)
    num = 1.0 + r_rec * 0.5 * (k - 1.0) * M**2
    den = 1.0 + 0.5 * (k - 1.0) * M**2
    return T_0 * num / den


cp_gas, mu_gas, _, Pr_gas = ispObj.get_Chamber_Transport(Pc=P_ch, MR=MR, eps=eps, frozen=1)
mu_gas = mu_gas / 10000.0
print("Transport:", cp_gas, mu_gas, Pr_gas)

N_ax = 1500
x_ax = np.linspace(0.0, L_tot, N_ax)
r_ax = np.array([chmb_curve(x) for x in x_ax])

A_gas_ax = np.pi * r_ax**2
Arat_ax = A_gas_ax / A_th

M_gas_ax = np.zeros_like(x_ax)
for i, x in enumerate(x_ax):
    if x < x_throat:
        M_gas_ax[i] = mach_from_area_ratio(Arat_ax[i], k_gas, supersonic=False)
    elif x > x_throat:
        M_gas_ax[i] = mach_from_area_ratio(Arat_ax[i], k_gas, supersonic=True)
    else:
        M_gas_ax[i] = 1.0

T_aw_ax = recovery_temperature(T_ch, M_gas_ax, k_gas, Pr_gas)
T_static_ax = T_ch / (1.0 + 0.5 * (k_gas - 1.0) * M_gas_ax**2)
P_static_ax = P_ch / (1.0 + 0.5 * (k_gas - 1.0) * M_gas_ax**2) ** (k_gas / (k_gas - 1.0))

molWtD, molFracD = ispObj.get_SpeciesMoleFractions(
    Pc=P_ch, MR=MR, eps=eps, frozen=1, frozenAtThroat=0,
)

X_CO2 = molFracD['*CO2'][1]
X_H2O = molFracD['H2O'][1]

P_CO2_ax = X_CO2 * P_static_ax
P_H2O_ax = X_H2O * P_static_ax

D_local_ax = 2.0 * r_ax
L_e_ax = 0.6 * D_local_ax

PA_TO_KGCM2 = 1.019716e-5
KCAL_M2H_TO_W_M2 = 1.163


def q_rad_co2(T_aw, T_wg, P_CO2, L_e):
    P = P_CO2 * PA_TO_KGCM2
    q_kcal = 3.5 * (P * L_e)**(1.0 / 3.0) * ((T_aw / 100.0)**3.5 - (T_wg / 100.0)**3.5)
    return q_kcal * KCAL_M2H_TO_W_M2


def q_rad_h2o(T_aw, T_wg, P_H2O, L_e):
    P = P_H2O * PA_TO_KGCM2
    q_kcal = 3.5 * (P**0.8) * (L_e**0.6) * ((T_aw / 100.0)**3.0 - (T_wg / 100.0)**3.0)
    return q_kcal * KCAL_M2H_TO_W_M2


def bartz_sigma(T_wg, T_0, k, M):
    term_M = 1.0 + 0.5 * (k - 1.0) * M**2
    base = 0.5 * (T_wg / T_0) * term_M + 0.5
    sigma = 1.0 / (base**0.68 * term_M**0.12)
    return sigma


def bartz_htc(T_wg, T_0, k, M, mu, cp, Pr, mdot, A_th, d_th, r_local, A_local):
    sigma = bartz_sigma(T_wg, T_0, k, M)
    hg = (
        (0.026 / (d_th**0.2))
        * ((mu**0.2) * cp / (Pr**0.6))
        * ((mdot / A_th)**0.8)
        * ((d_th / r_local)**0.1)
        * ((A_th / A_local)**0.9)
        * sigma
    )
    return hg


def interp_axial(arr, x):
    return np.interp(x, x_ax, arr)


def q_hot_fun_bartz(x, T_w):
    M_loc = interp_axial(M_gas_ax, x)
    T_aw_loc = interp_axial(T_aw_ax, x)
    A_local = interp_axial(A_gas_ax, x)
    P_CO2_loc = interp_axial(P_CO2_ax, x)
    P_H2O_loc = interp_axial(P_H2O_ax, x)
    L_e_loc = interp_axial(L_e_ax, x)

    htc = bartz_htc(
        T_wg=T_w,
        T_0=T_ch,
        k=k_gas,
        M=M_loc,
        mu=mu_gas,
        cp=cp_gas,
        Pr=Pr_gas,
        mdot=mdot,
        A_th=A_th,
        d_th=d_th,
        r_local=r_b2,
        A_local=A_local
    )

    q_conv = htc * (T_aw_loc - T_w)

    if include_hot_radiation:
        q_rad = q_rad_co2(T_aw_loc, T_w, P_CO2_loc, L_e_loc) + q_rad_h2o(T_aw_loc, T_w, P_H2O_loc, L_e_loc)
    else:
        q_rad = 0.0

    return q_conv + q_rad

# ============================================================
# HELPERS: READING GMSH / MESHIO
# ============================================================

def build_physical_name_map(mesh):
    name_to_tag = {}
    tag_to_name = {}
    for name, arr in mesh.field_data.items():
        tag = int(arr[0])
        name_to_tag[name] = tag
        tag_to_name[tag] = name
    return name_to_tag, tag_to_name


def get_cells_and_phys(mesh, cell_type):
    cells_list = []
    phys_list = []

    gmsh_phys_blocks = mesh.cell_data.get("gmsh:physical", None)
    if gmsh_phys_blocks is None:
        raise RuntimeError("No 'gmsh:physical' data found in mesh.")

    for i, cell_block in enumerate(mesh.cells):
        if cell_block.type == cell_type:
            cells_list.append(cell_block.data)
            phys_list.append(np.asarray(gmsh_phys_blocks[i], dtype=int))

    if not cells_list:
        return np.empty((0, 0), dtype=int), np.empty((0,), dtype=int)

    cells = np.vstack(cells_list)
    phys = np.concatenate(phys_list)
    return cells, phys


def extract_boundary_edges(line_cells, line_phys, wanted_tag):
    mask = (line_phys == wanted_tag)
    return line_cells[mask]

# ============================================================
# FEM
# ============================================================

def tri_area_and_gradients(xy):
    x1_, r1_ = xy[0]
    x2_, r2_ = xy[1]
    x3_, r3_ = xy[2]

    detJ = (x2_ - x1_) * (r3_ - r1_) - (x3_ - x1_) * (r2_ - r1_)
    area = 0.5 * abs(detJ)

    if area <= 0.0:
        raise ValueError("Degenerate or inverted triangle detected.")

    b1 = r2_ - r3_
    b2 = r3_ - r1_
    b3 = r1_ - r2_

    c1 = x3_ - x2_
    c2 = x1_ - x3_
    c3 = x2_ - x1_

    grads = np.array([
        [b1, c1],
        [b2, c2],
        [b3, c3]
    ], dtype=float) / (2.0 * area)

    return area, grads


def element_mass_axisym(xy, rho_cp):
    area, _ = tri_area_and_gradients(xy)
    r_bar = np.mean(xy[:, 1])

    m_std = (area / 12.0) * np.array([
        [2.0, 1.0, 1.0],
        [1.0, 2.0, 1.0],
        [1.0, 1.0, 2.0]
    ], dtype=float)

    return rho_cp * r_bar * m_std


def element_stiffness_axisym(xy, kappa):
    area, grads = tri_area_and_gradients(xy)
    r_bar = np.mean(xy[:, 1])

    Ke = np.zeros((3, 3), dtype=float)
    for a in range(3):
        for b in range(3):
            Ke[a, b] = kappa * r_bar * area * np.dot(grads[a], grads[b])

    return Ke


def edge_length_and_rbar(xy_edge):
    dx = xy_edge[1, 0] - xy_edge[0, 0]
    dr = xy_edge[1, 1] - xy_edge[0, 1]
    length = np.sqrt(dx * dx + dr * dr)
    r_bar = 0.5 * (xy_edge[0, 1] + xy_edge[1, 1])
    return length, r_bar


def edge_neumann_vector_axisym(xy_edge, qn):
    L, r_bar = edge_length_and_rbar(xy_edge)
    return qn * r_bar * L * 0.5 * np.array([1.0, 1.0])


def edge_robin_axisym(xy_edge, h):
    L, r_bar = edge_length_and_rbar(xy_edge)

    H_e = h * r_bar * (L / 6.0) * np.array([
        [2.0, 1.0],
        [1.0, 2.0]
    ], dtype=float)

    return H_e


def edge_robin_rhs_axisym(xy_edge, h, T_inf):
    L, r_bar = edge_length_and_rbar(xy_edge)
    return h * T_inf * r_bar * L * 0.5 * np.array([1.0, 1.0])

# ============================================================
# ASSEMBLY
# ============================================================

def assemble_global_matrices(points, triangles, T_prev, material):
    n_nodes = points.shape[0]
    M = lil_matrix((n_nodes, n_nodes), dtype=float)
    K = lil_matrix((n_nodes, n_nodes), dtype=float)

    for tri in triangles:
        xy = points[tri]

        T_elem = np.mean(T_prev[tri])

        rho_e = float(material.rho(T_elem))
        cp_e = float(material.cp(T_elem))
        k_e = float(material.k(T_elem))

        Me = element_mass_axisym(xy, rho_e * cp_e)
        Ke = element_stiffness_axisym(xy, k_e)

        for a_local, a_global in enumerate(tri):
            for b_local, b_global in enumerate(tri):
                M[a_global, b_global] += Me[a_local, b_local]
                K[a_global, b_global] += Ke[a_local, b_local]

    return M.tocsr(), K.tocsr()

def assemble_hot_flux_vector(points, hot_edges, T_prev, q_hot_fun):
    n_nodes = points.shape[0]
    f = np.zeros(n_nodes, dtype=float)

    for edge in hot_edges:
        n1, n2 = edge
        xy = points[[n1, n2]]

        x_mid = 0.5 * (xy[0, 0] + xy[1, 0])
        T_mid = 0.5 * (T_prev[n1] + T_prev[n2])

        qn = q_hot_fun(x_mid, T_mid)
        fe = edge_neumann_vector_axisym(xy, qn)

        f[n1] += fe[0]
        f[n2] += fe[1]

    return f


def assemble_cold_robin(points, cold_edges, T_prev, h_cold, T_inf, emissivity=0.0):
    n_nodes = points.shape[0]
    H = lil_matrix((n_nodes, n_nodes), dtype=float)
    f = np.zeros(n_nodes, dtype=float)

    for edge in cold_edges:
        n1, n2 = edge
        xy = points[[n1, n2]]

        He = edge_robin_axisym(xy, h_cold)
        fe = edge_robin_rhs_axisym(xy, h_cold, T_inf)

        Tm = 0.5 * (T_prev[n1] + T_prev[n2])
        q_rad = emissivity * sigma_sb * (T_inf**4 - Tm**4)
        fe_rad = edge_neumann_vector_axisym(xy, q_rad)

        idx = [n1, n2]
        for a in range(2):
            f[idx[a]] += fe[a] + fe_rad[a]
            for b in range(2):
                H[idx[a], idx[b]] += He[a, b]

    return H.tocsr(), f

# ============================================================
# POSTPROCESSING HELPERS
# ============================================================

def unique_boundary_nodes(edges):
    if edges.size == 0:
        return np.array([], dtype=int)
    return np.unique(edges.reshape(-1))


def sort_nodes_by_x(points, node_ids):
    if node_ids.size == 0:
        return node_ids
    return node_ids[np.argsort(points[node_ids, 0])]


def compute_hot_edge_flux_distribution(points, hot_edges, T):
    x_mid = []
    q_mid = []
    h_mid = []

    for edge in hot_edges:
        n1, n2 = edge
        xy = points[[n1, n2]]

        xm = 0.5 * (xy[0, 0] + xy[1, 0])
        Tm = 0.5 * (T[n1] + T[n2])

        M_loc = interp_axial(M_gas_ax, xm)
        A_local = interp_axial(A_gas_ax, xm)

        htc = bartz_htc(
            T_wg=Tm,
            T_0=T_ch,
            k=k_gas,
            M=M_loc,
            mu=mu_gas,
            cp=cp_gas,
            Pr=Pr_gas,
            mdot=mdot,
            A_th=A_th,
            d_th=d_th,
            r_local=r_b2,
            A_local=A_local
        )

        qn = q_hot_fun_bartz(xm, Tm)

        x_mid.append(xm)
        q_mid.append(qn)
        h_mid.append(htc)

    x_mid = np.asarray(x_mid)
    q_mid = np.asarray(q_mid)
    h_mid = np.asarray(h_mid)

    idx = np.argsort(x_mid)
    return x_mid[idx], q_mid[idx], h_mid[idx]


# ============================================================
# MAIN SOLVER
# ============================================================

def main():
    if GENERATE_MESH:
        generate_mesh()

    mesh = meshio.read(MESH_FILE)
    points = mesh.points[:, :2].copy()

    wall_material = load_wall_material(WALL_MATERIAL)

    name_to_tag, tag_to_name = build_physical_name_map(mesh)

    print("\nPhysical groups found:")
    for name, tag in name_to_tag.items():
        print(f"  {name:12s} -> tag {tag}")

    required = ["wall_domain", "hot_wall", "cold_wall"]
    for name in required:
        if name not in name_to_tag:
            raise RuntimeError(f"Missing physical group '{name}'")

    triangles, tri_phys = get_cells_and_phys(mesh, "triangle")
    lines, line_phys = get_cells_and_phys(mesh, "line")

    wall_tag = name_to_tag["wall_domain"]
    hot_tag = name_to_tag["hot_wall"]
    cold_tag = name_to_tag["cold_wall"]
    left_tag = name_to_tag.get("left_end", None)
    right_tag = name_to_tag.get("right_end", None)

    triangles = triangles[tri_phys == wall_tag]
    hot_edges = extract_boundary_edges(lines, line_phys, hot_tag)
    cold_edges = extract_boundary_edges(lines, line_phys, cold_tag)

    left_edges = np.empty((0, 2), dtype=int)
    right_edges = np.empty((0, 2), dtype=int)

    if left_tag is not None:
        left_edges = extract_boundary_edges(lines, line_phys, left_tag)
    if right_tag is not None:
        right_edges = extract_boundary_edges(lines, line_phys, right_tag)

    print(f"\nMesh stats:")
    print(f"  Nodes      : {points.shape[0]}")
    print(f"  Triangles  : {triangles.shape[0]}")
    print(f"  Hot edges  : {hot_edges.shape[0]}")
    print(f"  Cold edges : {cold_edges.shape[0]}")
    print(f"  Left edges : {left_edges.shape[0]}")
    print(f"  Right edges: {right_edges.shape[0]}")

    n_nodes = points.shape[0]
    T = np.full(n_nodes, T_init, dtype=float)

    hot_nodes = sort_nodes_by_x(points, unique_boundary_nodes(hot_edges))
    cold_nodes = sort_nodes_by_x(points, unique_boundary_nodes(cold_edges))

    saved_fields = []
    saved_times = []

    qhot_max_hist = []
    Tmax_hist = []

    for step in range(1, n_steps + 1):
        t = step * dt

        M, K = assemble_global_matrices(points, triangles, T, wall_material)
        A_base = M / dt + K

        f_hot = assemble_hot_flux_vector(points, hot_edges, T, q_hot_fun_bartz)

        H_cold, f_cold = assemble_cold_robin(
            points=points,
            cold_edges=cold_edges,
            T_prev=T,
            h_cold=htc_cold,
            T_inf=T_air,
            emissivity=emiss_cold
        )

        A = A_base + H_cold
        b = (M @ T) / dt + f_hot + f_cold

        T = spsolve(A, b)

        x_flux, q_flux, h_flux = compute_hot_edge_flux_distribution(points, hot_edges, T)
        qhot_max_hist.append(np.max(q_flux))
        Tmax_hist.append(np.max(T))

        #rho_now = wall_material.rho(T)
        cp_now = wall_material.cp(T)
        k_now = wall_material.k(T)

        if step % save_every == 0 or step == 1 or step == n_steps:
            saved_fields.append(T.copy())
            saved_times.append(t)

        if step % max(1, n_steps // 20) == 0:
            print(
                f"step {step:6d}/{n_steps} | "
                f"t = {t:.5f} s | "
                f"Tmin = {T.min():.2f} K | "
                f"Tmax = {T.max():.2f} K | "
                f"q_hot,max = {np.max(q_flux) / 1e6:.3f} MW/m^2 | "
                #f"rho[min/max] = {rho_now.min():.2f}/{rho_now.max():.2f} | "
                f"cp[min/max] = {cp_now.min():.1f}/{cp_now.max():.1f} | "
                f"k[min/max] = {k_now.min():.1f}/{k_now.max():.1f}"
            )

    print("\nDone.")
    print(f"Final Tmin/Tmax = {T.min():.3f} / {T.max():.3f} K")
    print(f"Final Tmin/Tmax = {T.min()-273.15:.3f} / {T.max()-273.15:.3f} oC")

    # --------------------------------------------------------
    # Final field
    # --------------------------------------------------------
    tri_plot = Triangulation(points[:, 0], points[:, 1], triangles)

    plt.figure(figsize=(13, 4.5))
    plt.tricontourf(tri_plot, T - 273.15, levels=40)
    plt.colorbar(label="T [°C]")
    plt.triplot(tri_plot, color="k", linewidth=0.12, alpha=0.25)
    plt.xlabel("x [m]")
    plt.ylabel("r [m]")
    plt.axis("equal")
    plt.grid(True)
    plt.title(f"Temperature field (t = {t_end:.1f} s)")
    plt.show()

    # --------------------------------------------------------
    # Wall temperatures
    # --------------------------------------------------------
    plt.figure(figsize=(10, 4))
    plt.plot(points[hot_nodes, 0], T[hot_nodes] - 273.15, color="red", linewidth=1.5, label="hot wall")
    plt.plot(points[cold_nodes, 0], T[cold_nodes] - 273.15, color="black", linewidth=1.5, label="cold wall")
    plt.xlabel("x [m]")
    plt.ylabel("T [°C]")
    plt.grid(True)
    plt.legend()
    plt.title(f"Wall temperatures (t = {t_end:.1f} s)")
    plt.show()

    # --------------------------------------------------------
    # Heat fluxes on hot and cold wall
    # --------------------------------------------------------
    x_hot_flux = []
    q_conv_hot = []
    q_rad_hot = []
    q_tot_hot = []

    for edge in hot_edges:
        n1, n2 = edge
        xy = points[[n1, n2]]

        xm = 0.5 * (xy[0, 0] + xy[1, 0])
        Tm = 0.5 * (T[n1] + T[n2])

        M_loc = interp_axial(M_gas_ax, xm)
        T_aw_loc = interp_axial(T_aw_ax, xm)
        A_local = interp_axial(A_gas_ax, xm)
        P_CO2_loc = interp_axial(P_CO2_ax, xm)
        P_H2O_loc = interp_axial(P_H2O_ax, xm)
        L_e_loc = interp_axial(L_e_ax, xm)

        htc = bartz_htc(
            T_wg=Tm,
            T_0=T_ch,
            k=k_gas,
            M=M_loc,
            mu=mu_gas,
            cp=cp_gas,
            Pr=Pr_gas,
            mdot=mdot,
            A_th=A_th,
            d_th=d_th,
            r_local=r_b2,
            A_local=A_local
        )

        qconv = htc * (T_aw_loc - Tm)
        qrad = q_rad_co2(T_aw_loc, Tm, P_CO2_loc, L_e_loc) + q_rad_h2o(T_aw_loc, Tm, P_H2O_loc, L_e_loc)
        qtot = qconv + qrad

        x_hot_flux.append(xm)
        q_conv_hot.append(qconv)
        q_rad_hot.append(qrad)
        q_tot_hot.append(qtot)

    x_hot_flux = np.asarray(x_hot_flux)
    q_conv_hot = np.asarray(q_conv_hot)
    q_rad_hot = np.asarray(q_rad_hot)
    q_tot_hot = np.asarray(q_tot_hot)

    idx_hot = np.argsort(x_hot_flux)
    x_hot_flux = x_hot_flux[idx_hot]
    q_conv_hot = q_conv_hot[idx_hot]
    q_rad_hot = q_rad_hot[idx_hot]
    q_tot_hot = q_tot_hot[idx_hot]

    x_cold_flux = []
    q_conv_cold = []
    q_rad_cold = []
    q_tot_cold = []

    for edge in cold_edges:
        n1, n2 = edge
        xy = points[[n1, n2]]

        xm = 0.5 * (xy[0, 0] + xy[1, 0])
        Tm = 0.5 * (T[n1] + T[n2])

        qconv = htc_cold * (T_air - Tm)
        qrad = emiss_cold * sigma_sb * (T_air ** 4 - Tm ** 4)
        qtot = qconv + qrad

        x_cold_flux.append(xm)
        q_conv_cold.append(qconv)
        q_rad_cold.append(qrad)
        q_tot_cold.append(qtot)

    x_cold_flux = np.asarray(x_cold_flux)
    q_conv_cold = np.asarray(q_conv_cold)
    q_rad_cold = np.asarray(q_rad_cold)
    q_tot_cold = np.asarray(q_tot_cold)

    idx_cold = np.argsort(x_cold_flux)
    x_cold_flux = x_cold_flux[idx_cold]
    q_conv_cold = q_conv_cold[idx_cold]
    q_rad_cold = q_rad_cold[idx_cold]
    q_tot_cold = q_tot_cold[idx_cold]

    plt.figure(figsize=(11, 5))
    plt.plot(x_hot_flux, q_rad_hot / 1e6, '--', linewidth=1.8, color='tab:orange', label='hot wall radiation')
    plt.plot(x_hot_flux, q_conv_hot / 1e6, '--', linewidth=1.8, color='tab:red', label='hot wall convection')
    plt.plot(x_hot_flux, q_tot_hot / 1e6, '-', linewidth=2.5, color='red', label='hot wall total')

    plt.plot(x_cold_flux, q_rad_cold / 1e6, ':', linewidth=2.0, color='tab:blue', label='cold wall radiation')
    plt.plot(x_cold_flux, q_conv_cold / 1e6, ':', linewidth=2.0, color='black', label='cold wall convection')
    plt.plot(x_cold_flux, q_tot_cold / 1e6, '-', linewidth=2.2, color='dimgray', label='cold wall total')

    plt.xlabel("x [m]")
    plt.ylabel("Heat flux [MW/m²]")
    plt.grid(True)
    plt.legend()
    plt.title(f"Wall heat fluxes (t = {t_end:.1f} s)")
    plt.show()

    # plt.figure(figsize=(10, 4))
    # plt.plot(x_ax, np.full_like(x_ax, T_ch), label="T_ch")
    # plt.plot(x_ax, T_static_ax, label="T_static")
    # plt.plot(x_ax, T_aw_ax, label="T_aw")
    # plt.xlabel("x [m]")
    # plt.ylabel("Temperature [K]")
    # plt.grid(True)
    # plt.legend()
    # plt.title("Gas temperatures")
    # plt.show()

    # plt.figure(figsize=(10, 4))
    # plt.plot(x_ax, M_gas_ax)
    # plt.xlabel("x [m]")
    # plt.ylabel("Mach [-]")
    # plt.grid(True)
    # plt.title("Mach number")
    # plt.show()
    #
    # plt.figure(figsize=(10, 4))
    # plt.plot(x_ax, P_static_ax / 1e5)
    # plt.xlabel("x [m]")
    # plt.ylabel("P_static [bar]")
    # plt.grid(True)
    # plt.title("Static pressure")
    # plt.show()
    #
    # x_flux, q_flux, h_flux = compute_hot_edge_flux_distribution(points, hot_edges, T)
    #
    # plt.figure(figsize=(10, 4))
    # plt.plot(x_flux, h_flux)
    # plt.xlabel("x [m]")
    # plt.ylabel("htc [W/m²/K]")
    # plt.grid(True)
    # plt.title("Bartz heat transfer coefficient on hot wall")
    # plt.show()
    #
    # plt.figure(figsize=(10, 4))
    # plt.plot(x_flux, q_flux / 1e6)
    # plt.xlabel("x [m]")
    # plt.ylabel("q_hot [MW/m²]")
    # plt.grid(True)
    # plt.title("Hot-side heat flux")
    # plt.show()
    #
    # time_hist = dt * np.arange(1, n_steps + 1)
    #
    # plt.figure(figsize=(9, 4))
    # plt.plot(time_hist, Tmax_hist)
    # plt.xlabel("time [s]")
    # plt.ylabel("max(T) [K]")
    # plt.grid(True)
    # plt.title("Maximum temperature history")
    # plt.show()
    #
    # plt.figure(figsize=(9, 4))
    # plt.plot(time_hist, np.array(qhot_max_hist) / 1e6)
    # plt.xlabel("time [s]")
    # plt.ylabel("max(q_hot) [MW/m²]")
    # plt.grid(True)
    # plt.title("Maximum hot-side flux history")
    # plt.show()


if __name__ == "__main__":
    main()