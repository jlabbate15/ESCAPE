import numpy as np
from pathlib import Path
import time
import pickle
import matplotlib.pyplot as plt

from escape.ESCAPE.ESCAPE_api import ESCAPE
from escape.helpers.parse_prof import read_sparcpublic_profiles, psi_n_and_rho_psi, build_manual_profs
from escape.helpers.parse_popcon import read_popcon, _to_watts
from escape.helpers.parse_equil import mhd_load
from escape.helpers.parse_prof import kprof_load, read_digitized_profile
from escape.helpers.ped_width_proxy import ped_width



# ---------------------- USER SPECIFY: Equilibrium input, profiles inputs, output structure ----------------------

# Import the SPARC baseline scenario geqdsk (freely available from SPARCPublic)
# 'https://raw.githubusercontent.com/cfs-energy/SPARCPublic/main/PrimaryReferenceDischarge'

# Method to load in equilibrium and profiles
mhd_loc = 'eqdsk'
kprof_loc = 'manual profs'

# Filepath to geqdsk equilibrium state and profiles
mhd_fp = 'inputs/gSPARC_DN_PRD.geqdsk'

# Profiles (choice of TRANSP or CGYRO)
TRANSP_PATH = Path('inputs/5 - transp_20221013.txt')
CGYRO_PATH = Path('inputs/6 - cgyro_20221013.txt')
PROFILE_SOURCE = 'cgyro'   # 'transp' or 'cgyro' — feeds manual_profs for the solve

# Import heating power and Zeff from SPARCPublic POPCON table
POPCON_PATH = Path('inputs/1 - PRD_POPCON_20221013.csv')

# Output directory
output_dir = 'outputs/SPARC_EPEDNN_test' # None for no output directory, otherwise specify a path
if output_dir is not None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)


# ---------------------- USER SPECIFY: ESCAPE and EPEDNN parameters ----------------------

# ESCAPE parameters
T_rat_flag = True # True if using a temperature ratio between ions and electrons, False if doing something else
T_rat = 1
pol_norm = False # True for when the poloidal flux is not normalized by 2pi. COCOS 7 convention is pol_norm=False, so poloidal flux is normalized by 2pi
species = 'D-T' # species of ions, currently supporting: D, D-T
regime_flag = 'PT H-mode' # regime of the plasma, currently supporting: 'PT H-mode', 'NT'
ped_width_method = 'tanh+grad' # method to determine the density pedestal width
verbose = False

# EPEDNN parameters
epednn_params = {
    'epednn_model': 'EPED_SCOPING', # 'EPED1' or 'EPED_SPARC' or 'EPED_SCOPING'
    'pres_gfile': False, # 'True' uses pressure from gfile, 'False' uses pressure from profiles
}
Zi=1 # Z of ions, not Zeff


# xxxxxxxxxxxxxxxxxxxxxx User input not needed below here xxxxxxxxxxxxxxxxxxxxxx

# Import SPARC kinetic profiles from local SPARCPublic exports (TRANSP or CGYRO).
# Sections: rho, polflux, q, te [keV], ti [keV], ne [10^19/m^3] (ni optional).
PROFILE_PATHS = {'transp': TRANSP_PATH, 'cgyro': CGYRO_PATH}

source = PROFILE_SOURCE.strip().lower()
if source not in PROFILE_PATHS:
    raise ValueError(f"PROFILE_SOURCE must be 'transp' or 'cgyro', got {PROFILE_SOURCE!r}")

prof_path = PROFILE_PATHS[source]
profiles = read_sparcpublic_profiles(prof_path)   # Te [keV], ne [m^-3]
psi_N, _ = psi_n_and_rho_psi(profiles)            # psi_N from polflux

# Load in profiles: n_e [m^-3], T_e [keV] on their psi_N grids
manual_profs = {
    'ne': profiles['ne'],   # m^-3
    'psi_N_ne': psi_N,
    'Te': profiles['Te'],   # keV
    'psi_N_Te': psi_N,
}
kprof_params = kprof_load(kprof_loc=kprof_loc, manual_profs=manual_profs)
print(f'Loaded {source.upper()} profiles from {prof_path} ({len(psi_N)} points)')

# Load in equilibrium: read_eqdsk dictionary (psirz, fpol, pres, ip, rzout, ...)
equil_params = mhd_load(None, mhd_loc, mhd_fp)

# Import heating power and Zeff from SPARCPublic POPCON table
popcon = read_popcon(POPCON_PATH, keys=('Ohmic power', 'RF power', 'Zeff'))

P_ohmic = _to_watts(popcon['Ohmic power']['value'], popcon['Ohmic power']['unit'])  # W
P_RF = _to_watts(popcon['RF power']['value'], popcon['RF power']['unit'])            # W
Zeff = float(popcon['Zeff']['value'])  # dimensionless

# P_tot_e: heating power to electrons [W].
# Saarelma et al. 2023: Assume half of the total (Ohmic+RF) heating power goes to electrons.
P_tot_e = (P_ohmic + P_RF) / 2

fig,ax = plt.subplots()
ax.plot(kprof_params['psin_ne'], kprof_params['n_e'] / 1e20, label='ne')
ax.set_xlabel(r'$\psi_N$')
ax.set_ylabel('ne [10^20 particles/m^3]')
ax.set_xlim(0.0, 1)
ax.set_ylim(0, 7)

fig1,ax1 = plt.subplots()
ax1.plot(kprof_params['psin_Te'], kprof_params['T_e'], label='Te')
ax1.set_xlabel(r'$\psi_N$')
ax1.set_ylabel('Te [keV]')
ax1.set_xlim(0.0, 1)
ax1.set_ylim(0, 25)

def plot_equil_boundary(eq, title=None):
    """Plot the boundary (rzout), limiter (rzlim) and magnetic axis of a loaded equilibrium."""
    bdry, lim = np.asarray(eq['rzout']), np.asarray(eq['rzlim'])

    print(f'{len(bdry)} boundary points, {len(lim)} limiter points')
    print(f'Boundary: R = {bdry[:, 0].min():.3f} to {bdry[:, 0].max():.3f} m, Z = {bdry[:, 1].min():.3f} to {bdry[:, 1].max():.3f} m')
    print(f'Limiter:  R = {lim[:, 0].min():.3f} to {lim[:, 0].max():.3f} m, Z = {lim[:, 1].min():.3f} to {lim[:, 1].max():.3f} m')

    fig, ax = plt.subplots(figsize=(6, 7), layout='constrained')
    ax.plot(*np.vstack([lim, lim[:1]]).T, color='k', lw=1.5, label='Limiter (rzlim)')
    ax.plot(*bdry.T, '.-', color='#2a78d6', lw=1, ms=4, label='Boundary (rzout)')
    ax.plot(eq['raxis'], eq['zaxis'], '+', color='k', ms=10, label='Magnetic axis')
    ax.set_aspect('equal')
    ax.set_xlabel('R [m]')
    ax.set_ylabel('Z [m]')
    ax.grid(alpha=0.3)
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), frameon=False)
    if title is not None:
        ax.set_title(title)
    return fig, ax

fig2, ax2 = plot_equil_boundary(equil_params, title=Path(mhd_fp).name)

if output_dir is not None:
    fig.savefig(Path(output_dir) / 'check_input_ne_profile.png', dpi=150, bbox_inches='tight')
    fig1.savefig(Path(output_dir) / 'check_input_Te_profile.png', dpi=150, bbox_inches='tight')
    fig2.savefig(Path(output_dir) / 'check_input_equil_boundary.png', dpi=150, bbox_inches='tight')

# Close the check figures so they are never displayed
plt.close(fig)
plt.close(fig1)
plt.close(fig2)


# !!!!!!!!!!!!!!!!! Run EPEDNN !!!!!!!!!!!!!!!!!
# Initialize ESCAPE and the EPEDNN model
t0 = time.perf_counter()
state = ESCAPE(
    Z_eff = Zeff,
    Z_i = Zi, # Z of ions
    P_tot_e = P_tot_e, # W, not used by EPEDNN
    equil_params = equil_params, # dictionary of required equilibrium parameters
    kprof_params = kprof_params, # dictionary of required kinetic profile (density, temperature) parameters
    T_rat_flag = T_rat_flag, # True if using a temperature ratio between ions and electrons, False if doing something else
    T_rat = T_rat,
    pol_norm = pol_norm, # True for when the poloidal flux is not normalized by 2pi. COCOS 7 convention is pol_norm=False, so poloidal flux is normalized by 2pi
    species = species, # species of ions, currently supporting: D, D-T
    regime_flag = regime_flag, # regime of the plasma, currently supporting: 'PT H-mode', 'NT'
    verbose = verbose,
)
state.setup_epednn(model=epednn_params['epednn_model'])

# Input neped: n_e at the pedestal top psi_N = 1 - width (width proxy)
ped_wid_in = float(ped_width(state.psi_ne_eval, state.n_e, method=ped_width_method)) # normalized poloidal flux
neped = float(np.interp(1.0 - ped_wid_in, state.psi_ne_eval, state.n_e)) # m^-3

ped_h, ped_wid, betan = state.feed_epednn(model=epednn_params['epednn_model'], ne_ped_h=neped,pres_gfile=epednn_params['pres_gfile'])
t1 = time.perf_counter()
print(f'EPEDNN input and runtime: {t1-t0:.3f} sec')


# <<<<<<<<<<<< Saving EPEDNN output >>>>>>>>>>>>>

# EPED1 returns MPa; convert to
# Pa to match the input p_Pa below
ped_wid = float(ped_wid) # normalized poloidal flux
ped_h_out = float(ped_h) * 1e6 # Pa
betan = float(np.ravel(betan)[0])

def state_to_dict(state):
    """Picklable snapshot of an ESCAPE state's attributes, for np.save.

    The state object itself can't be pickled: it holds the juliacall EPEDNN
    model. juliacall values also pickle, but only unpickle inside a live Julia
    session ("error deserializing this value"), which makes the whole
    .npy unreadable elsewhere, so those are left out too and their names
    recorded under '_not_saved'.
    """
    saved, not_saved = {}, []
    for name, val in vars(state).items():
        try:
            blob = pickle.dumps(val)
        except Exception:
            not_saved.append(name)
            continue
        if b'juliacall' in blob:
            not_saved.append(name)
        else:
            saved[name] = val
    saved['_not_saved'] = not_saved
    return saved

# Save model output
out_dict = {
    'mhd_fp': str(mhd_fp),
    'TRANSP_PATH': TRANSP_PATH,
    'CGYRO_PATH': CGYRO_PATH,
    'PROFILE_SOURCE': PROFILE_SOURCE,
    'POPCON_PATH': POPCON_PATH,
    'neped': neped, # m^-3, EPEDNN input
    'ped_width_method': ped_width_method,
    'input_ped_wid': ped_wid_in, # width proxy
    'epednn_inputs': {'a': float(state.a), 'betan': betan, 'bt': float(abs(np.ravel(state.bt)[0])),
                      'delta': float(state.delta), 'ip': float(abs(state.Ip)), 'kappa': float(state.kappa),
                      'm': float(state.M_eff), 'neped': neped / 1e19, 'r': float(state.Rmajor),
                      'zeffped': float(state.Z_eff)},
    'EPEDNN_ped_h': ped_h_out, # Pa
    'EPEDNN_ped_wid': ped_wid,
    'epednn_model': epednn_params['epednn_model'],
    'EPEDNN_pres_gfile': epednn_params['pres_gfile'],
    'EPEDNN_runtime': t1-t0,
    'state': state_to_dict(state), # picklable ESCAPE state attributes
}
np.save(Path(output_dir) / 'EPEDNN_output.npy', out_dict)