import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle
import time

from escape.ESCAPE.ESCAPE_api import ESCAPE
from escape.helpers.parse_equil import mhd_load
from escape.helpers.ped_width_proxy import ped_width



# ---------------------- USER SPECIFY: Equilibrium input, profiles inputs, output structure ----------------------

# Filepath to geqdsk equilibrium state and profiles
mhd_fp = 'inputs/geqdsk-ARCv3a_fixedbdry'
ne_fp = 'inputs/ARC_ne.csv'
Te_fp = 'inputs/ARC_Te.csv'

# Method to load in profiles and equilibrium
mhd_loc = 'eqdsk'
kprof_loc = 'manual profs'

# Output directory
output_dir = 'outputs/ARC_EPEDNN_test' # None for no output directory, otherwise specify a path
if output_dir is not None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)


# ---------------------- USER SPECIFY: ESCAPE and EPEDNN parameters ----------------------

# ESCAPE parameters
ESCAPE_tol_max = 1e-5
ESCAPE_iter_max = 5
ne_x0 = None # m^-3, electron density at the separatrix (boundary condition, default is to use from profiles)        
T_rat_flag = True # True if using a temperature ratio between ions and electrons, False if doing something else
T_rat = 1
pol_norm = False # True for when the poloidal flux is not normalized by 2pi. COCOS 7 convention is pol_norm=False, so poloidal flux is normalized by 2pi
species = 'D-T' # species of ions, currently supporting: D, D-T
regime_flag = 'PT H-mode' # regime of the plasma, currently supporting: 'PT H-mode', 'NT'
ped_width_method = 'tanh+grad' # method to determine the density pedestal width
verbose = False

# Manually specify power and Z
P_tot_e = ( 21.5 + 0.8 + 227 ) * 0.5 * 1e6 # table 4 of Hillesheim et al. 2026
Z_eff = 1.52 # https://www.cambridge.org/core/journals/journal-of-plasma-physics/article/overview-of-the-physics-basis-for-the-arc-fusion-power-plant/B472B3A64EF71DA1899B9EFB65D7C390
Z_i = 1

# EPEDNN parameters
epednn_params = {
    'epednn_model': 'EPED1', # 'EPED1' or 'EPED_SPARC'
    'pres_gfile': False, # 'True' uses pressure from gfile, 'False' uses pressure from profiles
}


# xxxxxxxxxxxxxxxxxxxxxx User input not needed below here xxxxxxxxxxxxxxxxxxxxxx
# Load in profiles
def load_digitized_profile(filepath):
    """Load psi_N and profile data from a Web Plot Digitizer CSV export.

    Parameters
    ----------
    filepath : str or Path
        Path to an ARC_ne.csv / ARC_Te.csv file.

    Returns
    -------
    psi_N : ndarray
        Normalized poloidal flux, sorted ascending and clipped to [0, 1].
    profile : ndarray
        ne in 10^20 m^-3 or Te in keV, depending on the file.
    """
    data = np.loadtxt(filepath, delimiter=',')
    psi_N, profile = data[:, 0], data[:, 1]

    # Digitization noise can push the outermost point just past the separatrix
    psi_N = np.clip(psi_N, 0.0, 1.0)

    order = np.argsort(psi_N, kind='stable')
    psi_N, profile = psi_N[order], profile[order]

    # Clipping can collide two points at psi_N = 1; keep the outermost sample
    unique = np.append(np.diff(psi_N) > 0, True)
    return psi_N[unique], profile[unique]

psi_N_ne, ne_ref = load_digitized_profile(ne_fp)   # 10^20 m^-3
psi_N_Te, Te_ref = load_digitized_profile(Te_fp)   # keV

kprof_params = {
    'n_e': ne_ref * 1e20,   # 10^20 m^-3 -> m^-3
    'T_e': Te_ref,          # keV
    'psin_ne': psi_N_ne,
    'psin_Te': psi_N_Te,
}

# Load in equilibrium
def load_equilibrium(mhd_fp, mhd_loc):
    """Build the ESCAPE_state inputs for one g-file.

    Returns
    -------
    equil_params : dict
        read_eqdsk dictionary of the g-file (psirz, fpol, pres, ip, rzout, ...),
        which is what ESCAPE_state.set_equil_params consumes.
    """
    equil_params = mhd_load(None, mhd_loc, mhd_fp)
    return equil_params

equil_params = load_equilibrium(mhd_fp, mhd_loc)

# Save profiles and equilibrium to output directory as a check
fig,ax = plt.subplots()
ax.plot(kprof_params['psin_ne'], kprof_params['n_e'] / 1e20, label='ne')
ax.set_xlabel(r'$\psi_N$')
ax.set_ylabel('ne [10^20 particles/m^3]')

fig1,ax1 = plt.subplots()
ax1.plot(kprof_params['psin_Te'], kprof_params['T_e'], label='Te')
ax1.set_xlabel(r'$\psi_N$')
ax1.set_ylabel('Te [keV]')

ax.set_xlim(0.0, 1)
ax.set_ylim(0, 3.5)
ax1.set_xlim(0.0, 1)
ax1.set_ylim(0, 25)

def plot_equil_boundary(eq, title=None):
    """Plot the boundary (rzout), limiter (rzlim) and magnetic axis of a loaded equilibrium."""
    bdry, lim = np.asarray(eq['rzout']), np.asarray(eq['rzlim'])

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
    Z_eff = Z_eff,
    Z_i = Z_i, # Z of ions
    P_tot_e = P_tot_e, # W, not used by EPEDNN
    ne_x0 = ne_x0, # m^-3, not needed for EPEDNN (defaults to the profile value)
    equil_params = equil_params, # dictionary of required equilibrium parameters
    kprof_params = kprof_params, # dictionary of required kinetic profile (density, temperature) parameters
    T_rat_flag = T_rat_flag, # True if using a temperature ratio between ions and electrons, False if doing something else
    T_rat = T_rat,
    pol_norm = pol_norm, # True for when the poloidal flux is not normalized by 2pi. COCOS 7 convention is pol_norm=False, so poloidal flux is normalized by 2pi
    species = species, # species of ions, currently supporting: D, D-T
    regime_flag = regime_flag, # regime of the plasma, currently supporting: 'PT H-mode', 'NT'
    verbose = verbose,
)
state.setup_epednn(model=epednn_params['epednn_model']) # also sets state.bt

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
    'ne_fp': str(ne_fp),
    'Te_fp': str(Te_fp),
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