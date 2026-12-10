import os
import numpy as np
from pathlib import Path
import time
import matplotlib.pyplot as plt
import itertools
import traceback
import urllib.request

from escape.ESCAPE.ESCAPE_solve import ESCAPE_solve
from escape.epednn.epednn_call import load_epednn_model
from escape.helpers.parse_equil import mhd_load
from escape.helpers.parse_prof import kprof_load, read_digitized_profile



# ---------------------- USER SPECIFY: Equilibrium input, profiles inputs, output structure ----------------------

# Filepath to geqdsk equilibrium state and profiles
mhd_fp = 'https://zenodo.org/records/19498373/files/ARC_V3A_kinetic_tokamaker_800res.eqdsk'
ne_fp = 'inputs/ARC_ne.csv'
Te_fp = 'inputs/ARC_Te.csv'

# Method to load in profiles and equilibrium
mhd_loc = 'eqdsk'
kprof_loc = 'manual profs'

# Output directory
output_dir = 'outputs/ARC_scan_test' # None for no output directory, otherwise specify a path
if output_dir is not None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)


# ---------------------- USER SPECIFY: ESCAPE, Saarelma-Connor, and EPEDNN parameters ----------------------

# ESCAPE parameters
ESCAPE_tol_max = 1e-5
ESCAPE_iter_max = 5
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

# Saarelma-Connor initialization parameters
sc_params = {
    'psi_N_inner_boundary': 0.85, # normalized poloidal flux at the inner boundary (boundary condition); overridden by find_inner_boundary if nFC_threshold or nCX_threshold is set
    'model': '1D',
    'implementation': 'scipy',
}

# Saarelma-Connor free parameters
nFC_x0s = np.array([1e15, 1e16])
De_chie_etgs = np.array([0.001,0.01])
if sc_params['model'] == '3D':
    ncx_x0_ratios = np.array([15])
else:
    ncx_x0_ratios = np.array([1.0]) # Placeholder value, will be ignored if not 3D
C_KBMs = np.array([0.0]) # likely unused, but left here for reference
alpha_crits = np.array([0.01]) # likely unused, but left here for reference

# Saarelma-Connor shared solver parameters
sc_params.update({
    'x_res':40,
    'picard_gate_mode':'steep_grad',
    'picard_max_it':50,
    'picard_rtol':1e-6,
    'picard_relax':1.0,
    'reuse_setup':False,
})

# Boundary conditions, 'None' will read from input profiles
sc_params.update({
    'ne_grad_bc_loc':'inner',
    'ne_x0': None, # m^-3, n_e(x=0); None reads it off the input n_e profile at psi_N = 1
    'dne_dx_bc': None, # m^-4, Neumann dn_e/dx at ne_grad_bc_loc; omit to read it off the input profile
    'psi_N_dne_dx_neginf': None, # psi_N where dn_e/dx(x=-inf) is read (default psi_N_inner_boundary)
    'dne_dx_neginf': None, # m^-4, 1D dn_e/dx(x=-inf); omit to read it off the input profile
})

# Saarelma-Connor scipy specific
if sc_params['implementation'] == 'scipy':
    sc_params.update({
        'bvp_tol':1e-6,
        'bvp_max_nodes':5000,
    })

# Saarelma-Connor firedrake specific
if sc_params['implementation'] == 'firedrake':
    sc_params.update({
        'fe_degree':2,
        'grad_bc_tol':1e-8,
        'grad_bc_max_it':25,
        'grad_bc_seed':None,
        'linear_solver':"lu",
        'ksp_rtol':1e-8,
        'ksp_max_it':200,
    })

# Saarelma-Connor 3D specific
if sc_params['model'] == '3D':
    sc_params.update({
        'nCX_ic':"scale nFC", # 'scale nFC' or 'solve' or 'state'
        'nFC_ic':"solve",
        'neutrals_treatment':"fem", # only for firedrake (FEM)
        'n_neutral_sub':4001, # only for firedrake (FEM)
    })

# Saarelma-Connor 1D specific
if sc_params['model'] == '1D':
    sc_params.update({
        'eq6_form':"complete",
        'eq7_form':"complete",
        'first_step':"auto",
        'D_TG_treatment':'implicit',
    })

# EPEDNN parameters
epednn_params = {
    'epednn_model': 'EPED1', # 'EPED1' or 'EPED_SPARC'
    'pres_gfile': False, # 'True' uses pressure from kprofs
}



# xxxxxxxxxxxxxxxxxxxxxx User input not needed below here xxxxxxxxxxxxxxxxxxxxxx
# Load in profiles: n_e [m^-3], T_e [keV] on their psi_N grids
psi_N_ne, ne_ref = read_digitized_profile(ne_fp)   # 10^20 m^-3
psi_N_Te, Te_ref = read_digitized_profile(Te_fp)   # keV
manual_profs = {
    'ne': ne_ref * 1e20,   # 10^20 m^-3 -> m^-3
    'psi_N_ne': psi_N_ne,
    'Te': Te_ref,          # keV
    'psi_N_Te': psi_N_Te,
}
kprof_params = kprof_load(kprof_loc=kprof_loc, manual_profs=manual_profs)

# Load in equilibrium: read_eqdsk dictionary (psirz, fpol, pres, ip, rzout, ...)
mhd_local_fp = 'inputs/ARC_V3A_kinetic_tokamaker_800res.eqdsk'
if not os.path.exists(mhd_local_fp):
    print(f'Downloading {mhd_fp} from Zenodo...', end=' ', flush=True)
    urllib.request.urlretrieve(f'{mhd_fp}?download=1', 'inputs/ARC_V3A_kinetic_tokamaker_800res.eqdsk')
equil_params = mhd_load(None, mhd_loc, mhd_local_fp)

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


# !!!!!!!!!!!!!!!!!! ESCAPE SCAN !!!!!!!!!!!!!!!!!!
# Load EPEDNN once and reuse it for every run (otherwise ESCAPE_solve reloads it per run)
epednn_model = load_epednn_model(epednn_params['epednn_model'])

scan_total = len(alpha_crits) * len(C_KBMs) * len(De_chie_etgs) * len(nFC_x0s) * len(ncx_x0_ratios)
print(f'Total number of ESCAPE runs: {scan_total}')

i=0
for combo in itertools.product(alpha_crits, C_KBMs, De_chie_etgs, nFC_x0s, ncx_x0_ratios):
    free_params = {
        'alpha_crit': combo[0],
        'C_KBM': combo[1],
        'De_chie_etg': combo[2],
        'nFC_x0': combo[3],
        'ncx_x0_ratio': combo[4]
    }
    sc_params['free_params'] = free_params

    if output_dir is not None:
        run_dir = f'{output_dir}/run_{i+1}'
        Path(run_dir).mkdir(parents=True, exist_ok=False) # fail if the directory already exists to not overwrite previous runs

    try:
        t0 = time.perf_counter()
        state = ESCAPE_solve(
            sc_params,
            epednn_params,
            Z_i = Z_i, # Z of ions
            Z_eff = Z_eff, 
            impurity_dilution = None, # 'carbon' or None
            P_tot_e = P_tot_e, # W, total heating power given to electrons (can be assumed to be half the total heating power according to S. Saarelma et al 2023 Nucl. Fusion 63 052002), will be read from TokTox
            ped_width_method = ped_width_method, # first-iteration n_e pedestal top
            equil_params = equil_params, # dictionary of required equilibrium parameters
            kprof_params = kprof_params, # dictionary of required kinetic profile (density, temperature) parameters
            T_rat = T_rat,T_rat_flag = T_rat_flag, # True if using a temperature ratio between ions and electrons, False if doing something else
            pol_norm = pol_norm, # True for when the poloidal flux is not normalized by 2pi. COCOS 7 convention is pol_norm=False, so poloidal flux is normalized by 2pi
            species = species, # species of ions, currently supporting: D, D-T
            regime_flag = regime_flag, # regime of the plasma, currently supporting: 'PT H-mode', 'NT'
            ESCAPE_iter_max = ESCAPE_iter_max, 
            ESCAPE_tol_max = ESCAPE_tol_max,
            out_dir = run_dir, # directory to output files
            verbose = verbose,
            epednn_model = epednn_model, # preloaded EPEDNN model, shared across runs
        )
        t1 = time.perf_counter()

    except Exception as e:
        t1 = time.perf_counter()
        if output_dir is not None:
            tb_str = traceback.format_exc()
            out_dict = {
                'failed': True,
                'run_index': i + 1,
                'free_params': free_params,
                'error_type': type(e).__name__,
                'error': str(e),
                'error_repr': repr(e),
                'traceback': tb_str,
                'elapsed_time': t1 - t0,
            }
            Path(run_dir).mkdir(parents=True, exist_ok=True) # in case ESCAPE_solve raised an error before creating output directory
            np.save(run_dir + '/failed.npy', out_dict)
            # also write a human-readable log
            with open(run_dir + '/failed.txt', 'w') as f:
                f.write(f'Run {i+1} failed after {t1-t0:.2f} sec\n')
                f.write('free_params:\n')
                for k, v in free_params.items():
                    f.write(f'    {k} = {v}\n')
                f.write(f'\n{type(e).__name__}: {e}\n\n')
                f.write(tb_str)

    if i%50 == 0:
        print(f'Scan {i+1} of {scan_total} completed')
        print(f'Elapsed time of most recent run: {t1-t0:.2f} sec')
    i+=1