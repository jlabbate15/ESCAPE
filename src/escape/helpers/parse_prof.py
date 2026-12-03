from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d

def OMFITnc_load(self, filename=None):
    """
    Reads an OMFITnc file, averages T_e and n_e across the first dimension,
    and interpolates them onto a common, unified psi_N grid.

    Callable either as a bound method (``self.OMFITnc_load(path)``) or as a
    plain function (``OMFITnc_load(path)``); when only one argument is given it
    is taken as the filepath.

    Parameters:
        filename (str): Path to the NetCDF file.

    Returns:
        tuple: (psi_N_unified, Te_1d, ne_1d) as 1D numpy arrays.
        Te_1d in keV, ne_1d in m^-3.

    # Example usage:
    # psi_grid, Te_profile, ne_profile = OMFITnc_load('my_plasma_data.cdf')
    """
    if filename is None:  # called as OMFITnc_load(path), no instance
        self, filename = None, self

    from omfit_classes.omfit_nc import OMFITnc
    nc = OMFITnc(filename)

    def _nc_array(var_name):
        """OMFITnc variables are SortedDicts; numeric data lives under 'data'."""
        var = nc[var_name]
        if hasattr(var, 'keys') and 'data' in var:
            return np.asarray(var['data'], dtype=float)
        return np.asarray(var, dtype=float)

    def _nc_has(var_name):
        return var_name in nc

    def _reduce_time(arr):
        """Average over a leading time axis if present."""
        arr = np.asarray(arr, dtype=float)
        if arr.ndim > 1:
            return np.mean(arr, axis=0)
        return arr

    # 1. Extract and average the physics variables
    Te_raw = _reduce_time(_nc_array('T_e'))
    ne_raw = _reduce_time(_nc_array('n_e'))

    # Convert Te to keV if the file stores eV (IDA OMFITnc files use eV)
    te_unit = ''
    if hasattr(nc['T_e'], 'keys') and 'unit' in nc['T_e']:
        te_unit = str(nc['T_e']['unit']).lower()
    if te_unit in ('ev', 'electron volt', 'electron-volt'):
        Te_raw = Te_raw / 1e3
    elif te_unit in ('kev',):
        pass
    elif np.nanmax(np.abs(Te_raw)) > 100:
        # Heuristic: values >> 100 are almost certainly eV, not keV
        Te_raw = Te_raw / 1e3

    # 2. Determine psi_N grids (files may use psi_n / psi_N / separate Te,ne grids)
    if _nc_has('psi_N_Te') and _nc_has('psi_N_ne'):
        psi_Te = _reduce_time(_nc_array('psi_N_Te'))
        psi_ne = _reduce_time(_nc_array('psi_N_ne'))
    else:
        for psi_key in ('psi_n', 'psi_N', 'psiN', 'psin'):
            if _nc_has(psi_key):
                break
        else:
            raise KeyError(
                f"No psi_N grid found in {filename}. "
                f"Available keys: {[k for k in nc.keys() if not str(k).startswith('__')]}"
            )
        psi_shared = _reduce_time(_nc_array(psi_key))
        psi_Te = psi_shared
        psi_ne = psi_shared

    # Keep only the closed-flux domain for interpolation onto [0, 1]
    def _clip_profile(psi, prof):
        psi = np.asarray(psi, dtype=float).ravel()
        prof = np.asarray(prof, dtype=float).ravel()
        order = np.argsort(psi)
        psi, prof = psi[order], prof[order]
        mask = (psi >= 0.0) & (psi <= 1.0)
        if np.count_nonzero(mask) < 2:
            mask = np.ones_like(psi, dtype=bool)
        # Drop duplicate psi points that break interp1d
        _, uniq = np.unique(psi[mask], return_index=True)
        uniq = np.sort(uniq)
        return psi[mask][uniq], prof[mask][uniq]

    psi_Te, Te_raw = _clip_profile(psi_Te, Te_raw)
    psi_ne, ne_raw = _clip_profile(psi_ne, ne_raw)
    num_points = max(len(psi_Te), len(psi_ne))

    # 3. Unified evaluation grid on [0, 1]
    psi_N_unified = np.linspace(0.0, 1.0, num_points)

    # 4. Interpolate both profiles onto the unified grid
    Te_interp_func = interp1d(
        psi_Te, Te_raw, kind='cubic', bounds_error=False, fill_value='extrapolate'
    )
    ne_interp_func = interp1d(
        psi_ne, ne_raw, kind='cubic', bounds_error=False, fill_value='extrapolate'
    )

    Te_unified = Te_interp_func(psi_N_unified)
    ne_unified = ne_interp_func(psi_N_unified)

    return psi_N_unified, Te_unified, ne_unified



def read_pfile(path):
    """Parse a pfile into {key: values, f'{key}_psi': psi_N} numpy arrays.

    Each profile block starts with a '<npts> psinorm <name> ...' header line;
    parsing stops at the '<nspecies> N Z A' ion species block.
    """
    data = {}
    key = ''
    with open(path) as f:
        for line in f:
            if 'N Z A' in line:
                break
            if 'psinorm' in line:
                key = line.split()[2]
                data[key] = np.array([])
                data[f'{key}_psi'] = np.array([])
            else:
                psi, dat, _ = line.split()
                psi = float(psi)
                dat = float(dat)
                data[key] = np.append(data[key], dat)
                data[f'{key}_psi'] = np.append(data[f'{key}_psi'], psi)
    return data


def read_digitized_profile(path):
    """Load psi_N and profile data from a Web Plot Digitizer CSV export.

    Parameters
    ----------
    path : str or Path
        Two-column CSV (psi_N, profile), e.g. ARC_ne.csv / ARC_Te.csv.

    Returns
    -------
    psi_N : ndarray
        Normalized poloidal flux, sorted ascending and clipped to [0, 1].
    profile : ndarray
        Profile values in the units of the file (e.g. 10^20 m^-3 or keV).
    """
    data = np.loadtxt(path, delimiter=',')
    psi_N, profile = data[:, 0], data[:, 1]

    # Digitization noise can push the outermost point just past the separatrix
    psi_N = np.clip(psi_N, 0.0, 1.0)

    order = np.argsort(psi_N, kind='stable')
    psi_N, profile = psi_N[order], profile[order]

    # Clipping can collide two points at psi_N = 1; keep the outermost sample
    unique = np.append(np.diff(psi_N) > 0, True)
    return psi_N[unique], profile[unique]


def read_sparcpublic_profiles(path):
    """
    Parse a SPARCPublic-style profile text file (TRANSP or CGYRO layout).

    Format: blocks headed by ``# name | unit``, each followed by
    ``index  value`` rows.

    Returns
    -------
    dict
        Keys for available quantities, each an ndarray. Always includes
        ``rho``. Electron/ion profiles added when present:
          - ne  [m^-3]
          - Te  [keV]
          - Ti  [keV]   (if present)
          - ni  [m^-3]  (if present)
        Also keeps raw auxiliaries ``polflux``, ``q`` when present, plus
        ``units`` metadata.
    """
    path = Path(path)
    sections = {}
    current = None
    current_unit = ''
    values = []

    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith('#'):
                if current is not None:
                    sections[current] = {
                        'data': np.asarray(values, dtype=float),
                        'unit': current_unit,
                    }
                # "# te | keV"  or  "# rho | -"
                body = line[1:].strip()
                name, _, unit = body.partition('|')
                current = name.strip().lower()
                current_unit = unit.strip()
                values = []
            else:
                parts = line.split()
                if len(parts) < 2:
                    continue
                values.append(float(parts[-1]))

    if current is not None:
        sections[current] = {
            'data': np.asarray(values, dtype=float),
            'unit': current_unit,
        }

    if 'rho' not in sections:
        raise KeyError(f'No rho grid found in {path}. Sections: {list(sections)}')

    rho = sections['rho']['data']
    out = {
        'rho': rho,
        'units': {'rho': sections['rho']['unit']},
    }
    for key in ('polflux', 'q'):
        if key in sections:
            out[key] = sections[key]['data']
            out['units'][key] = sections[key]['unit']

    # Temperatures: file stores keV
    for src, dst in (('te', 'Te'), ('ti', 'Ti')):
        if src in sections:
            if len(sections[src]['data']) != len(rho):
                raise ValueError(
                    f'{src} length {len(sections[src]["data"])} != rho length {len(rho)}'
                )
            out[dst] = sections[src]['data'].copy()
            out['units'][dst] = 'keV'

    # Densities: convert known file units -> m^-3
    def _density_to_si(name, unit, data):
        u = unit.lower().replace(' ', '')
        if '10^20' in u or '10**20' in u or '1e20' in u:
            return data * 1e20
        if '10^19' in u or '10**19' in u or '1e19' in u:
            return data * 1e19
        if u in ('m^-3', 'm-3', '1/m^3', '/m^3'):
            return data.copy()
        raise ValueError(f'Unrecognized {name} unit {unit!r} in {path}')

    for src, dst in (('ne', 'ne'), ('ni', 'ni')):
        if src in sections:
            if len(sections[src]['data']) != len(rho):
                raise ValueError(
                    f'{src} length {len(sections[src]["data"])} != rho length {len(rho)}'
                )
            out[dst] = _density_to_si(src, sections[src]['unit'], sections[src]['data'])
            out['units'][dst] = 'm^-3'

    return out


def psi_n_and_rho_psi(profiles):
    """Return (psi_N, rho_psi=sqrt(psi_N)) from polflux."""
    if 'polflux' not in profiles:
        raise KeyError('Profile file needs polflux to map rho -> psi_N correctly')
    pf = profiles['polflux']
    psi_N = (pf - pf[0]) / (pf[-1] - pf[0])
    rho_psi = np.sqrt(np.clip(psi_N, 0.0, None))
    return psi_N, rho_psi


def build_manual_profs(profiles):
    """manual_profs for kprof_loc='manual psi_N grid', on psi_N from polflux.

    The profiles are handed to the solver on psi_N directly. Nothing here goes
    through rho: psi_N comes straight from the file's polflux, so the old
    psi_N -> sqrt -> square round trip through a rho grid is gone.
    """
    psi_N, _ = psi_n_and_rho_psi(profiles)
    manual_profs = {
        'Te': profiles['Te'],
        'psi_N_Te': psi_N,
        'ne': profiles['ne'] / 1e20,   # m^-3 -> 10^20 m^-3 (solver multiplies by 1e20)
        'psi_N_ne': psi_N,
    }
    if 'Ti' in profiles:
        manual_profs['Ti'] = profiles['Ti']
        manual_profs['psi_N_Ti'] = psi_N
    if 'ni' in profiles:
        manual_profs['ni'] = profiles['ni'] / 1e20
        manual_profs['psi_N_ni'] = psi_N
    return manual_profs


def _arr(x):
    """Coerce a profile or grid to a float ndarray."""
    return np.asarray(x, dtype=float)


def kprof_load(kprof_loc='pfile', kprof_fp=None, manual_profs=None, psi_N_sep=1.0):
    """Build the ``kprof_params`` dictionary consumed by
    ``SaarelmaConnorBase.set_kprof_params`` using the method specified by the
    ``kprof_loc`` flag.

    This is a pure loader: it reads/repackages profiles and returns them, and
    never touches a solver instance.  Ion temperature/density defaults
    (``T_i = T_rat * T_e`` and ``n_i = n_e``) are NOT applied here -- they are
    the responsibility of ``set_kprof_params``, which applies them whenever the
    optional ion keys are absent from the returned dictionary.

    Parameters
    ----------
    kprof_loc : string
        Which method to use to load kinetic parameters.  One of
        ``'pfile'``, ``'OMFITnc'``, ``'sparcpublic'``, ``'manual psi_N grid'``,
        ``'manual rho grid'``, ``'manual EPEDNN loop'``, ``'manual profs'``.
    kprof_fp : string
        Filepath to the ``kprof_loc``-type file with kinetic parameters
        (used by ``'pfile'``, ``'OMFITnc'`` and ``'sparcpublic'``).
    manual_profs : dict or None
        Caller-supplied profiles.  With ``kprof_loc='pfile'`` a non-None
        ``manual_profs`` overrides T_e only (n_e still comes from the pfile).
    psi_N_sep : float
        psi_N of the last pressure flux surface, used by ``'manual rho grid'``
        to map rho -> psi_N.  This is ``self.psi_N_pres[-1]``, which is 1.0 by
        construction in ``set_equil_params``; it is exposed here so the loader
        does not need an equilibrium.

    Returns
    -------
    kprof_params : dict
        Always contains:
            'T_e'      : keV, electron temperature evaluated at 'psin_Te'
            'psin_Te'  : psi_N values at which T_e is evaluated
            'n_e'      : m^-3, electron density evaluated at 'psin_ne'
            'psin_ne'  : psi_N values at which n_e is evaluated
        Contains, only when the mode supplies them:
            'T_i'      : keV, ion temperature evaluated at 'psin_Ti'
            'psin_Ti'  : psi_N values at which T_i is evaluated
            'n_i'      : m^-3, ion density evaluated at 'psin_ni'
            'psin_ni'  : psi_N values at which n_i is evaluated
        Contains, for 'manual EPEDNN loop' only (passed through for the
        boundary-condition/initial-guess helpers, ignored by
        ``set_kprof_params``):
            'nCX'      : m^-3, charge-exchange neutral density on 'psin_n'
            'nFC'      : m^-3, Franck-Condon neutral density on 'psin_n'
            'psin_n'   : psi_N values at which n_e, n_CX, n_FC are evaluated
    """

    if kprof_loc == 'pfile' and manual_profs is None:  # true pfile for both n_e and T_e
        pf = read_pfile(kprof_fp)

        kprof_params = {
            'T_e': _arr(pf['te(KeV)']),                      # keV
            'psin_Te': _arr(pf['te(KeV)_psi']),
            'n_e': _arr(pf['ne(10^20/m^3)']) * 1e20,         # 10^20/m^3 -> m^-3
            'psin_ne': _arr(pf['ne(10^20/m^3)_psi']),
        }

    elif kprof_loc == 'pfile' and manual_profs is not None:  # manual T_e, pfile n_e
        pf = read_pfile(kprof_fp)

        kprof_params = {
            'T_e': _arr(manual_profs['Te']),                 # keV
            'psin_Te': _arr(manual_profs['psi_N_Te']),
            'n_e': _arr(pf['ne(10^20/m^3)']) * 1e20,         # 10^20/m^3 -> m^-3
            'psin_ne': _arr(pf['ne(10^20/m^3)_psi']),
        }

    elif kprof_loc == 'OMFITnc':
        psi_N_unified, Te, ne = OMFITnc_load(kprof_fp)

        kprof_params = {
            'T_e': _arr(Te),                                 # keV
            'psin_Te': _arr(psi_N_unified),
            'n_e': _arr(ne),                                 # m^-3
            'psin_ne': _arr(psi_N_unified),
        }

    elif kprof_loc == 'sparcpublic':  # SPARCPublic TRANSP/CGYRO text export
        profiles = read_sparcpublic_profiles(kprof_fp)       # keV, m^-3
        psi_N, _ = psi_n_and_rho_psi(profiles)               # from polflux

        kprof_params = {
            'T_e': profiles['Te'],                           # keV
            'psin_Te': psi_N,
            'n_e': profiles['ne'],                           # m^-3
            'psin_ne': psi_N,
        }
        # Ion profiles only when the file has them
        if 'Ti' in profiles:
            kprof_params['T_i'] = profiles['Ti']             # keV
            kprof_params['psin_Ti'] = psi_N
        if 'ni' in profiles:
            kprof_params['n_i'] = profiles['ni']             # m^-3
            kprof_params['psin_ni'] = psi_N

    elif kprof_loc in ('manual psi_N grid', 'manual rho grid'):
        # Profiles supplied directly by the caller, on their own radial grid.
        #   'manual psi_N grid'  the grid IS psi_N and is used as given
        #   'manual rho grid'    legacy grid, rho treated as sqrt(psi_N), so
        #                        psi_N = psi_N_sep * rho**2. Only for inputs
        #                        genuinely on a rho grid (e.g. the digitized ARC
        #                        profiles); anything derived from polflux should
        #                        pass psi_N and use 'manual psi_N grid'.
        assert manual_profs is not None, 'manual_profs must be provided'

        def _psi_grid(psi_key, rho_key, fallback_psi=None):
            """psi_N for one profile, from its psi_N_* key or its legacy rho_* key."""
            if manual_profs.get(psi_key) is not None:
                return _arr(manual_profs[psi_key])
            if manual_profs.get(rho_key) is not None:
                rho = _arr(manual_profs[rho_key])
                return psi_N_sep * rho**2
            if fallback_psi is not None:
                return fallback_psi
            raise KeyError(
                f"manual_profs needs '{psi_key}' (or the legacy '{rho_key}')"
            )

        kprof_params = {
            # Full T_e and corresponding psi_N profile
            'T_e': _arr(manual_profs['Te']),                 # keV
            'psin_Te': _psi_grid('psi_N_Te', 'rho_Te'),
            # n_e here feeds the cross-sections and the n_e boundary conditions
            'n_e': _arr(manual_profs['ne']) * 1e20,          # 10^20/m^3 -> m^-3
            'psin_ne': _psi_grid('psi_N_ne', 'rho_ne'),
        }

        # Optional ion profiles. If omitted, set_kprof_params falls back to
        # Ti = T_rat * Te and ni = ne.
        if manual_profs.get('Ti') is not None:
            kprof_params['T_i'] = _arr(manual_profs['Ti'])   # keV
            kprof_params['psin_Ti'] = _psi_grid(
                'psi_N_Ti', 'rho_Ti', fallback_psi=kprof_params['psin_Te']
            )
        if manual_profs.get('ni') is not None:
            kprof_params['n_i'] = _arr(manual_profs['ni']) * 1e20  # 10^20/m^3 -> m^-3
            kprof_params['psin_ni'] = _psi_grid(
                'psi_N_ni', 'rho_ni', fallback_psi=kprof_params['psin_ne']
            )

    elif kprof_loc == 'manual EPEDNN loop':
        assert manual_profs is not None, 'T and n_e, n_CX, n_FC profiles must be provided if T_e_source is epednn'

        kprof_params = {
            'T_e': _arr(manual_profs['Te']),                 # keV
            'psin_Te': _arr(manual_profs['psi_N_Te']),
            'n_e': _arr(manual_profs['ne']),                 # m^-3
            'psin_ne': _arr(manual_profs['psi_N_n']),
            # Neutral profiles used by the BC/initial-guess helpers; carried
            # through here so this mode keeps all of its inputs in one dict.
            'nCX': _arr(manual_profs['nCX']),                # m^-3, on 'psin_n'
            'nFC': _arr(manual_profs['nFC']),                # m^-3, on 'psin_n'
            'psin_n': _arr(manual_profs['psi_N_n']),
        }

    elif kprof_loc == 'manual profs':
        assert manual_profs is not None, 'T and n_e, profiles must be provided'

        kprof_params = {
            'T_e': _arr(manual_profs['Te']),                 # keV
            'psin_Te': _arr(manual_profs['psi_N_Te']),
            'n_e': _arr(manual_profs['ne']),                 # m^-3
            'psin_ne': _arr(manual_profs['psi_N_ne']),
        }

    else:
        assert False, 'kprof_loc method not supported'

    return kprof_params
