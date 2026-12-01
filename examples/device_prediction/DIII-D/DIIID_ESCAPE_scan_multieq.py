import numpy as np
from pathlib import Path
import time
import itertools
import netCDF4 as nc # OMFIT profile files are netCDF

from escape.ESCAPE.ESCAPE_solve import ESCAPE_solve
from escape.helpers.load_equil import initialize_inputs
from escape.helpers.parse_equil import mhd_load
from escape.helpers.parse_prof import kprof_load

'''
!!!!! NOTE !!!!!
DIII-D data often comes from OMFIT, 
so you may need these packages to collect the input data: 
pip install omfit-classes uncertainties setuptools
!!!!!!!!!!!!!!!!
'''

# ---------------------- USER SPECIFY: Equilibrium input, profiles inputs, output structure ----------------------

equil_num = 2 # None gives all equilibria in specified directory

# If you want to specify a list of equilibria, you can do so here. Otherwise, set equil_list = None to use the first equilibria in the specified directory.
# equil_list = ['125729.03589','128572.03809','128578.03658','128413.04088']
equil_list = None

# Location of profiles and equilibria
geqdsk_dir = Path('/mnt/homes_global/jal2351/software/sc_inputs/gHighPerfHMode')
pfile_dir = Path('/mnt/homes_global/jal2351/software/sc_inputs/OMFITnc_HighPerfHMode')

# Method to load in profiles and equilibria
mhd_loc = 'eqdsk'
kprof_loc = 'OMFITnc'

# Output directory
output_dir = 'outputs/DIIID_scan_test' # None for no output directory, otherwise specify a path
if output_dir is not None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)


# ---------------------- USER SPECIFY: ESCAPE, Saarelma-Connor, and EPEDNN parameters ----------------------

# ESCAPE parameters
ESCAPE_tol_max = 1e-5
ESCAPE_iter_max = 5
ne_x0 = None # m^-3, electron density at the separatrix (boundary condition, default is to use from profiles)        
T_rat_flag = True # True if using a temperature ratio between ions and electrons, False if doing something else
T_rat = 1
pol_norm = False # True for when the poloidal flux is not normalized by 2pi. COCOS 7 convention is pol_norm=False, so poloidal flux is normalized by 2pi
species = 'D' # species of ions, currently supporting: D, D-T
regime_flag = 'PT H-mode' # regime of the plasma, currently supporting: 'PT H-mode', 'NT'
ped_width_method = 'tanh+grad' # method to determine the density pedestal width
verbose = False

# Saarelma-Connor initialization parameters
sc_params = {
    'psi_N_inner_boundary': 0.85, # normalized poloidal flux at the inner boundary (boundary condition); overridden by find_inner_boundary if nFC_threshold or nCX_threshold is set
    'model': '1D',
    'implementation': 'scipy',
}

# Saarelma-Connor free parameters
nFC_x0s = np.array([1e15, 1e16])
De_chie_etgs = np.array([1])
if sc_params['model'] == '3D':
    ncx_x0_ratios = np.array([15])
else:
    ncx_x0_ratios = np.array([1.0]) # Placeholder value, will be ignored if not 3D
C_KBMs = np.array([0.0]) # likely unused, but left here for reference
alpha_crits = np.array([0.01]) # likely unused, but left here for reference

# Saarelma-Connor shared solver parameters
sc_params.update({
    'x_res':40,
    'ne_grad_bc_loc':'inner',
    'picard_gate_mode':'steep_grad',
    'picard_max_it':50,
    'picard_rtol':1e-6,
    'picard_relax':1.0,
    'reuse_setup':False,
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
        'impurity_dilution':None, # 'carbon' or None
        'first_step':"auto",
        'D_TG_treatment':'implicit',
    })

# EPEDNN parameters
epednn_params = {
    'epednn_model': 'EPED1', # 'EPED1' or 'EPED_SPARC'
    'pres_gfile': False, # 'True' uses pressure from kprofs
}



# xxxxxxxxxxxxxxxxxxxxxx User input not needed below here xxxxxxxxxxxxxxxxxxxxxx
# Equilibria parameters
equil_num_total = len(list(pfile_dir.glob('*.cdf')))
if equil_num is None:
    equil_num = equil_num_total
print(f'Number of equilibria found: {equil_num_total}')
print(f'Number of equilibria to process: {equil_num}')
equilibria = initialize_inputs(equil_num, geqdsk_dir, pfile_dir, p_filetype=kprof_loc, select_equil=equil_list) # (g-file, IDA .cdf) path pairs

# ── Heating power ────────────────────────────────────────────────────────────
# The DIII-D inputs carry NO heating power: the EFIT g-files have no slot for it
# and the OMFIT IDA netCDFs hold only kinetic/geometric profiles. Until per-shot
# P_NBI/P_ECH are pulled from MDSplus, use one representative value for the set.
#
# P_HEAT_TOT below is a ballpark for this HighPerfHMode database, obtained by
# integrating W_th = 3/2 * int (p_e + p_ion) dV from these very files and
# inverting IPB98(y,2) at H98 = 1: median ~7.3 MW (quartiles ~3.6-15 MW) over
# the 300 cases. Replace with measured PINJ + P_ECH per shot when available.
P_HEAT_TOT = 7.3e6      # W, total (NBI + ECH + Ohmic) heating, set-representative
ELECTRON_FRAC = 0.5     # Saarelma et al. take ~half the heating as the electron channel

# Fallback Zeff for the two files that carry no Zeff variable
# (IDA_125732_3.45_3.55_.cdf, IDA_128578_3.6_3.7_.cdf). 1.8 is the median of
# the profile-mean Zeff over the 300 files that do have it.
ZEFF_DEFAULT = 1.8
ZEFF_PSI_N = 0.95       # evaluate Zeff at the pedestal top, not on axis


def read_omfitnc_zeff(kprof_fp, psi_eval=ZEFF_PSI_N, default=ZEFF_DEFAULT):
    """Zeff at psi_N = psi_eval from an OMFIT IDA netCDF, averaged over its
    time slices. Returns `default` if the file has no usable Zeff."""
    with nc.Dataset(kprof_fp) as f:
        if 'Zeff' not in f.variables:
            print(f'  Zeff missing in {Path(kprof_fp).name}, using {default}')
            return float(default)
        z = np.ma.filled(f.variables['Zeff'][:], np.nan)   # (time, psi_n)
        psi = np.asarray(f.variables['psi_n'][:])
    z_t = np.nanmean(z, axis=0)
    good = np.isfinite(z_t)
    if not good.any():
        print(f'  Zeff all-NaN in {Path(kprof_fp).name}, using {default}')
        return float(default)
    return float(np.interp(psi_eval, psi[good], z_t[good]))


def load_equilibrium(mhd_fp, kprof_fp):
    """Build the ESCAPE_state inputs for one (g-file, IDA netCDF) pair.

    Returns
    -------
    equil_params : dict
        read_eqdsk dictionary of the g-file (psirz, fpol, pres, ip, rzout, ...),
        which is what ESCAPE_state.set_equil_params consumes.
    kprof_params : dict
        T_e [keV] / n_e [m^-3] on their psi_N grids from kprof_load. The IDA
        files carry no main-ion channels (only carbon), so n_i = n_e is set
        explicitly here (quasi-neutrality) and T_i is left out so that
        ESCAPE_state takes T_i = T_rat * T_e.
    """
    equil_params = mhd_load(None, mhd_loc, mhd_fp)
    kprof_params = kprof_load(kprof_loc=kprof_loc, kprof_fp=kprof_fp)
    kprof_params['n_i'] = kprof_params['n_e'].copy()          # m^-3
    kprof_params['psin_ni'] = kprof_params['psin_ne'].copy()
    return equil_params, kprof_params


def kprof_to_profiles(kprof_params):
    """kprof_params -> the layout calc_pressure_profile expects, so the
    experimental pedestal pressure comes from the same profiles ESCAPE is fed.
    Keys follow kprof_load (psin_ne, n_e, psin_Te, T_e). With no T_i/n_i keys,
    calc_pressure_profile uses p = 2*ne*Te."""
    return {
        'psin_ne': kprof_params['psin_ne'],
        'n_e': kprof_params['n_e'],           # m^-3
        'psin_Te': kprof_params['psin_Te'],
        'T_e': kprof_params['T_e'],           # keV
        'units': {'ne': 'm^-3', 'Te': 'keV'},
    }


# !!!!!!!!!!!!!!!!!! ESCAPE SCAN !!!!!!!!!!!!!!!!!!
scan_total = len(alpha_crits) * len(C_KBMs) * len(De_chie_etgs) * len(nFC_x0s) * len(ncx_x0_ratios) * equil_num
print(f'Total number of ESCAPE runs: {scan_total}')

i=0
for mhd_fp, kprof_fp in equilibria:
    equil_tag = Path(mhd_fp).name[1:]
    if output_dir is not None:
        out_path = Path(output_dir) / equil_tag
        out_path.mkdir(parents=True, exist_ok=True)

    # Zeff is a profile in the OMFIT netCDF, so take it per equilibrium.
    Z_eff = read_omfitnc_zeff(kprof_fp)  # dimensionless, at psi_N = ZEFF_PSI_N
    Z_i = 1

    # ESCAPE_state inputs, plus the same profiles in calc_pressure_profile form
    # so out_dict['profiles'] and the experimental pedestal pressure match them.
    equil_params, kprof_params = load_equilibrium(mhd_fp, kprof_fp)
    profiles = kprof_to_profiles(kprof_params)

    # P_tot_e: heating power to electrons [W]. No per-shot power in the inputs,
    # so apply the set-representative estimate (see P_HEAT_TOT above).
    P_tot_e = P_HEAT_TOT * ELECTRON_FRAC

    print(f'{equil_tag}: Z_eff = {Z_eff:.3f}, P_tot_e = {P_tot_e/1e6:.2f} MW')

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
            run_dir = f'{out_path}/run_{i+1}'
            Path(run_dir).mkdir(parents=True, exist_ok=False) # fail if the directory already exists to not overwrite previous runs

        try:
            t0 = time.perf_counter()
            state = ESCAPE_solve(
                sc_params,
                epednn_params,
                Z_i = Z_i, # Z of ions
                Z_eff = Z_eff, 
                P_tot_e = P_tot_e, # W, total heating power given to electrons (can be assumed to be half the total heating power according to S. Saarelma et al 2023 Nucl. Fusion 63 052002), will be read from TokTox
                ne_x0 = ne_x0, # m^-3, electron density at the separatrix (boundary condition, default is to use from profiles)        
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
            )
            t1 = time.perf_counter()
            print(f'Elapsed time of most recent run: {t1-t0:.2f} sec')

        except Exception as e:
            out_dict = {'failed': True, 'free_params': free_params, 'error': str(e)}
            Path(run_dir).mkdir(parents=True, exist_ok=True) # in case ESCAPE_solve raised an error before creating output directory
            np.save(run_dir + '/failed.npy', out_dict)

        if i%50 == 0:
            print(f'Scan {i+1} of {scan_total} completed')
        i+=1