import numpy as np
from scipy.interpolate import griddata
from scipy.optimize import brentq
import matplotlib.pyplot as plt
plt.style.use('./paper_stylesheet.mplstyle')

# CONSTANTS
# Turbo Design:
PR = 1.5
eta_c = 0.8  # compressor isentropic efficiency
eta_t=0.9  # turbine isentropic efficiency
D_c = 4/39.37  # compressor diameter (m)
D_hub_c = 0.6/39.37  # compressor hub diameter (m)
beta_i_c = -55 * np.pi/180  # compressor inlet angle
DH_c = 0.6  # compressor diffusion ratio
lambda_t = 1  # turbine work coeff. 1 for best eff (0.5 deg of reaction)
phi1_t = 1  # 1 for best eff. Higher allows more mdot and PR, but decreases
# choke margin. Higher also makes turbine area smaller.
blockage_c = 0.85  # impeller outlet effective area reduction from BL

# Thermo:
R = 287.05  # air gas constant (J/kgK)
T_t0 = 288.15  # ambient air temp (K)
p_t0 = 101.35e3  # ambient air pressure (Pa)
rho_t0 = p_t0/R/T_t0
k = 1.4  # specific heat ratio
cp = k*R/(k-1)  # constant pressure specific heat (J/kgK)
h_t0 = cp*T_t0  # air total enthalpy, J/kg
a_t0 = np.sqrt(k*R*T_t0) # total sonic speed, m/s
def calc_TR(Ma): return 1+(k-1)/2*Ma**2  # isenthalpic temp ratio
def calc_area_ratio(M1, M2):
    """Calculate the isentropic, conserved mass area ratio A1/A2.
    Takes in two mach and performs generalized area mach.
    """
    return ((calc_TR(M1)/calc_TR(M2))**(0.5+1/(k-1)) * M2/M1)

# Combustor
T_tt = 1150  # turbine inlet total temp, K
p_tt = p_t0*PR  # turbine inlet total pressure, Pa (lossless)
rho_tt = p_tt/(T_tt*R)  # turbine inlet total density, kg/m3
a_tt = np.sqrt(k*R*T_tt)


# DESIGN SPACE
# automatically pick reasonable bounds for the plot
lambda_c_max = 0.8
lambda_c_min = 0.6
phi1_t_max = 0.1
phi1_t_min = 0.06
dh_c=h_t0*(PR**((k-1)/k)-1) / eta_c
max_N = np.sqrt(dh_c*4/(D_c**2*lambda_c_min))*30/np.pi
min_N = np.sqrt(dh_c*4/(D_c**2*lambda_c_max))*30/np.pi
max_m = phi1_t_max*rho_t0*D_c**3*max_N/2*np.pi/30
min_m = phi1_t_min*rho_t0*D_c**3*min_N/2*np.pi/30
num_pts = 400
m = np.linspace(min_m, max_m, num_pts)  # mass flow, kg/s
N = np.linspace(min_N, max_N, num_pts)  # shaft speed, RPM
m, N = np.meshgrid(m, N)
omega = N*np.pi/30  # shaft speed, rad/s



# COMPRESSOR
u2_c = omega*D_c/2  # compressor tip speed, m/s
dh_c=h_t0*(PR**((k-1)/k)-1) / eta_c
lambda_c = dh_c/u2_c**2  # compressor work coefficient
Mu2_c = u2_c / a_t0  # compressor tip speed mach
phi_t1_c  = m/rho_t0/D_c**2/u2_c
# inlet sizing
# compute grid with given Mw1_c and then interpolate to given RPM
Mw1_c = np.linspace(0.2, 2.5, num_pts)  # inducer tip relative mach
_, Mw1_c = np.meshgrid(m[0], Mw1_c)
Mc1_c = Mw1_c * np.cos(beta_i_c)  # inducer axial mach
Mu1_c = -Mw1_c * np.sin(beta_i_c)  # inducer axial static tip mach
T_1_c = T_t0/calc_TR(Mc1_c)  # inducer static temp, K
h_1_c = T_1_c*cp  # inducer static enthalpy, J/kg
p_1_c = p_t0*(T_1_c/T_t0)**(k/(k-1))  # inducer static pressure, Pa
a_1_c = np.sqrt(k*R*T_1_c)  # inducer sonic speed, m/s
cm1_c = a_1_c*Mc1_c  # inducer axial velocity, m/s
u1_c = a_1_c*Mu1_c # inducer tip speed, m/s
rho_1_c = rho_t0*(T_1_c/T_t0)**(1/(k-1))  # inducer static density, m3/kg
A1_c = m/rho_1_c/cm1_c  # inducer flow area, m2
D1_c = np.sqrt(4*A1_c/np.pi + D_hub_c**2)  # inducer diameter, m
w1_c = Mw1_c*a_1_c
# calc what the shaft speed must be, then use that to interpolate
# all other data on to the regular grid
interped_data = griddata(
    np.c_[np.ravel(m), np.ravel(u1_c/(D1_c/2)*30/np.pi)],
    np.c_[np.ravel(Mw1_c), np.ravel(D1_c), np.ravel(w1_c)],
    (m,N), method="linear",rescale=True
    )
Mw1_c = interped_data[...,0]
D1_c = interped_data[...,1]
w1_c = interped_data[...,2]
Mc1_c = Mw1_c*np.cos(beta_i_c)
T_1_c = T_t0/calc_TR(Mc1_c); h_1_c = cp*T_1_c
p_1_c = p_t0*(T_1_c/T_t0)**(k/(k-1))
rho_1_c = rho_t0*(T_1_c/T_t0)**(1/(k-1))
cm1_c = np.sqrt(k*R*T_1_c)*Mc1_c
A1_c = m/rho_1_c/cm1_c
# outlet conditions
w2_c = w1_c*DH_c  # impeller outlet relative velocity, m/s
cm2_c = np.sqrt(w2_c**2 - u2_c**2*(lambda_c-1)**2)
c2_c = np.sqrt(w2_c**2 - u2_c**2*(1-2*lambda_c))
h_2_c = (h_t0+dh_c) - 0.5*c2_c**2  # impeller outlet static enthalpy
beta2_c = np.arcsin((lambda_c-1)*u2_c/w2_c)  # impeller backsweep, rad
PR_c_static = PR*p_t0/p_1_c  # compressor inlet to outlet static PR
TR_c_static = (h_t0+dh_c)/h_1_c  # compressor inlet to outlet static TR
temp = np.log(PR_c_static)/np.log(TR_c_static)  # temporary value
n_c = temp/(temp-1)  # compressor polytropic static exponent
p2_c = p_1_c*(h_2_c/h_1_c)**(n_c/(n_c-1))  # impeller outlet static pressure
rho_2_c = rho_1_c*(h_2_c/h_1_c)**(1/(n_c-1))  # impeller outlet static density
b2_c = m/(rho_2_c*D_c*np.pi*cm2_c)/blockage_c
# thrust force
F_ax_c = 0  # compressor thrust force, N
F_ax_c +=  -p_1_c*(np.pi*D1_c**2/4)  # inlet eye+nose pressure force
F_ax_c += -m**2/rho_1_c/A1_c  # inlet momentum flux
F_ax_c += -(p_1_c + p2_c)/2 * np.pi/4*(D_c**2 - D1_c**2)  # shroud force
back_disk_rot_constant = 1/np.sqrt(3)
temp = (back_disk_rot_constant*omega)**2/(2*R*h_2_c/cp)
# back disk force (isothermal solid body vortex)
F_ax_c += np.pi*p2_c/temp*(1-np.exp(temp/4*(D_hub_c**2 - D_c**2)))



# TURBINE
U_t = np.sqrt(dh_c/lambda_t)  # turbine rms tip speed
D_t = U_t/omega*2  # turbine rms diam
cm1_t = U_t*phi1_t  # turbine merid speed, m/s
# solve for mach given speed/total sonic
temp = cm1_t/a_tt  # pseudo Laval number, wrt total insead of sonic conds
Mc1_t = np.sqrt(temp**2 / (1 - temp**2 *(k-1)/2))  # turb inlet mach
print(f"{Mc1_t=}")
# A_t is turbine area, m2
A_t = m/(rho_tt*a_tt*Mc1_t)*calc_TR(Mc1_t)**(0.5 + 1/(k-1)) # area mach
# A_t/=turb_blade_blockage
D_ot = np.sqrt(D_t**2 + 2/np.pi*A_t)  # turbine OD, m
D_it = np.sqrt(D_ot**2 - 4/np.pi*A_t)  # turbine ID, m
# calculate required turn to get desired c_u
# single axis area mach, since not a func of N or m
def guess_cu2_stator(Mc2_t):
    swirl_area_ratio = calc_area_ratio(Mc2_t, Mc1_t)
    c2 = Mc2_t * a_tt / np.sqrt(calc_TR(Mc2_t))
    cu2 = c2 * np.sqrt(1 - swirl_area_ratio**2)
    return cu2
Mc2_t = brentq(lambda x: guess_cu2_stator(x) - lambda_t*U_t, Mc1_t, 1)
stator_choke_ratio = calc_area_ratio(Mc2_t, 1)
print(f"{Mc2_t=}")
print(f"{stator_choke_ratio=}")
a2_t = a_tt / np.sqrt(calc_TR(Mc2_t))
print(f"{a2_t/a_tt=}")
phi2_t = np.sqrt((Mc2_t*a2_t)**2-(lambda_t*U_t)**2)/U_t
print(f"{phi2_t=}")
Mw2_t = np.sqrt(phi2_t**2 + (1-lambda_t)**2)*U_t / a2_t
print(f"{Mw2_t=}")
def guess_cu3_rotor(Mw3_t):
    swirl_area_ratio = calc_area_ratio(Mw3_t, Mw2_t)
    # adjust the area ratio so its w3 area / merid area
    swirl_area_ratio *= ((phi2_t) 
                         / np.sqrt(phi2_t**2 + (lambda_t-1)**2))
    w3 = Mw3_t * a2_t * np.sqrt(calc_TR(Mw2_t)/ calc_TR(Mw3_t))
    wu3 = w3 * np.sqrt(1 - swirl_area_ratio**2)
    cu3 = wu3 - U_t
    return cu3

Mw3_t = brentq(guess_cu3_rotor, Mw2_t, 1)
rotor_choke_ratio = calc_area_ratio(Mw3_t, 1)
print(f"{rotor_choke_ratio=}")




# PLOT LIMITS
f = plt.figure()
plt.xlim(np.min(m), np.max(m))
plt.ylim(np.min(N), np.max(N))
plt.grid()
plt.xlabel(r"$\dot{m}$, kg/s")
plt.ylabel(r"$N$, RPM")
plt.gca().set_facecolor("palegreen")
plt.title(rf"PR={PR}, $\beta_{{i,c}}={-beta_i_c*180/np.pi:.0f}^\circ$")

def plot_limit(val, limit, is_max, text):
    if is_max:
        levels = [limit, np.nanmax(val)]
    else:
        levels = [np.nanmin(val), limit]
    if not np.diff(levels)[0]>0:
        return
    plt.gca().contourf(m, N, val, levels=levels, colors=["lightcoral"],
                       hatches=[r"/"])
    c = plt.gca().contour(m, N, val, levels=levels, colors=["b"], 
                          linestyles=":")
    plt.clabel(c, [limit], fmt={limit:text})

def plot_preferred(val, pref_level, text):
    c = plt.gca().contour(m, N, val, levels=[pref_level], colors=["g"], 
                      linestyles=["--"])
    plt.clabel(c, [pref_level], 
           fmt={pref_level: text})


Mw1_c_max = 0.85
inducer_ratio_c_max = 0.65
beta2_c[np.isnan(beta2_c)]=-np.pi/2
plot_limit(lambda_c, lambda_c_max, True, r"$\lambda_{c,\mathit{max}}$")
plot_limit(lambda_c, lambda_c_min, False, r"$\lambda_{c,\mathit{min}}$")
plot_limit(Mw1_c, Mw1_c_max, True, r"$M_{w1,c}$")
plot_limit(D1_c/D_c, inducer_ratio_c_max, True, 
           r"$D_{1c}/D_c$")
plot_limit(phi_t1_c, 0.06, False, r"$\phi_{t1,c,\mathit{min}}$")
plot_limit(phi_t1_c, 0.1, True, r"$\phi_{t1,c,\mathit{max}}$")
plot_limit(beta2_c, -np.pi/6, True, r"$\beta_{2,c}$")
plot_limit(beta2_c, -np.pi/180*65, False, r"$\beta_{2,c}$")
plot_limit(D_ot, D_c-3e-3, True, r"$\mathit{OD}_t$")
plot_limit(D_ot/D_it, 1.35, True, "(OD/ID)$_t$")
plot_limit(np.abs(F_ax_c), 500, True, "$F_{c}$")
plot_limit(b2_c, 0.8/100, False, "$b_{2,c}$")
plot_limit((D_ot-D_it)/2, .8/100, False, "$b_t$")

plot_preferred(beta2_c, -50*np.pi/180, r"$\beta_{2,c}=-50^\circ$")
# plot_preferred(D_ot/D_it, 1.25, r"(OD/ID)$_t$=1.25")
plot_preferred(b2_c, 1/100, r"$b_{2,c}=1\mathrm{cm}$")
plot_preferred((D_ot-D_it)/2, 1/100, r"$b_{t}=1\mathrm{cm}$")


# c = plt.gca().contour(m, N, F_ax_c)
# plt.colorbar(c)
# plt.legend(handles=[
#     plt.Line2D([],[], color="k", label=r"$\beta_{2}=-50^\circ$") #type:ignore
# ])

# fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
# ax.plot_surface(m, N, D1_c/D_c)
# # ax.plot_surface(m, u1_c/(D1_c/2)*30/np.pi, Mw1_c)
# plt.xlabel("m")
# plt.ylabel("N")
plt.savefig(f"Images/N_m_plot.png")
# plt.show()
