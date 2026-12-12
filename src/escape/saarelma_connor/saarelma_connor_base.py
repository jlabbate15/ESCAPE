import inspect
import numpy as np
from scipy.interpolate import RectBivariateSpline, interp1d
from scipy.integrate import simpson, cumulative_trapezoid
from scipy import constants
import matplotlib.pyplot as plt
from escape.adas.adas_ionisation import scd_adas
from escape.adas.adas_cx import scx_adas
from escape.radas.radas_rates import scd_radas, scx_radas
from escape.ESCAPE.ESCAPE_state import ESCAPE_state


class SaarelmaConnorBase:
    """

    Description
    ----------
    Creates instance of a tokamak pedestal configuration that the Saarelma-Connor (S. Saarelma et al 2024 Nucl. Fusion 64 076025) model can be applied to

    Uses COCOS 7 coordinate convention (same as TokaMaker) as defined by https://crppwww.epfl.ch/~sauter/cocos/Sauter_COCOS_Tokamak_Coordinate_Conventions.pdf

    """
    def init_saarelmaconnor(
        self,
        params,
    ):

        psi_N_inner_boundary = params['psi_N_inner_boundary'] # normalized poloidal flux at the inner boundary (boundary condition); overridden by find_inner_boundary if nFC_threshold or nCX_threshold is set
        nFC_threshold = params['nFC_threshold'] # fraction of nFC at the separatrix below which the inner boundary is placed (None to disable)
        nCX_threshold = params['nCX_threshold'] # fraction of nCX at the separatrix below which the inner boundary is placed (None to disable)
        initial_guess = params['initial_guess'] # initial guess for the electron density profile
        x_method = params['x_method'] # method to use for the cross-section rates, currently supporting: 'adas', 'radas'

        self.initial_guess = initial_guess

        # Inner boundary handling
        if psi_N_inner_boundary is not None:
            self.psi_N_inner_boundary = float(psi_N_inner_boundary)
            self.nFC_threshold = None
            self.nCX_threshold = None
        else:
            if nFC_threshold is not None:
                self.nFC_threshold = nFC_threshold
            else: 
                raise NotImplementedError("nFC_threshold must be specified")
            if nCX_threshold is not None:
                self.nCX_threshold = nCX_threshold
            else:
                raise NotImplementedError("nCX_threshold must be specified")

        # Calculate velocities
        self.V_th_i = np.sqrt(2*self.k_B*self.T_i_K/(self.M_i*self.M_eff)) # m/s, per psi_N_eval for Ti
        self.V_th_e = np.sqrt(2*self.k_B*self.T_e_K/self.M_e) # m/s, per psi_N_eval for Te
        self.V_FC = np.sqrt(8*self.E_FC/((np.pi**2) * self.M_i*self.M_eff)) # m/s
        self.V_cx = np.sqrt(2*self.k_B*self.T_i_K/(np.pi * self.M_i*self.M_eff)) # m/s, per psi_N_eval for Ti

        # Load in cross-section rates, which are only a function of temperature if we use an average density (predictive models could provide a guess density)
        self.cross_section_rates(species=self.species,x_method=x_method)

        # Setup for diffusion coefficient that does not include free parameters and n_e
        self.c_s = (self.e_i * self.T_e * 1e3 / (self.M_i * self.M_eff)) ** 0.5 # m/s, cs = (e*T_e/mD)^1/2, T_e in keV -> eV via 1e3, as defined in W. Guttenfelder et al 2021 Nucl. Fusion 61 056005
        V_th_i_rz = self.psi_rz_expand(self.V_th_i, psi_N_A='T_i')
        self.rho_s = V_th_i_rz*self.M_i*self.M_eff / (self.e_i * self.B) # m, known on each RZ grid point
        self.rho_s = self.rho_s * (1/np.sqrt(2)) # remove velocity prefactor to match Saarelma et al. 2023 implementation
        self.rho_s = self.fsa(self.rho_s,flux_surfaces='T_e') # m, known on each flux surface, outputs nan for psi_N < 0.01 or psi_N > 0.99
        valid = ~np.isnan(self.rho_s)
        self.rho_s = interp1d(self.psi_Te_eval[valid], self.rho_s[valid], kind='linear',bounds_error=False, fill_value='extrapolate')(self.psi_Te_eval) # removes nan values from rho_s

        # Interpolate quantities onto the pressure psi_N grid
        T_e_pres = interp1d(self.psi_Te_eval, self.T_e, kind='linear',bounds_error=False, fill_value='extrapolate')(self.psi_N_pres)
        self.T_e_pres = T_e_pres * (1e3) # eV, on psi_N_pres grid
        self.T_i_pres = interp1d(self.psi_Ti_eval, self.T_i, kind='linear',bounds_error=False, fill_value='extrapolate')(self.psi_N_pres) * (1e3)  # eV
        self.n_e_pres = interp1d(self.psi_ne_eval, self.n_e, kind='linear',bounds_error=False, fill_value='extrapolate')(self.psi_N_pres)
        self.n_i_pres = interp1d(self.psi_ni_eval, self.n_i, kind='linear',bounds_error=False, fill_value='extrapolate')(self.psi_N_pres)
        self.c_s = interp1d(self.psi_Te_eval, self.c_s, kind='linear',bounds_error=False, fill_value='extrapolate')(self.psi_N_pres)
        self.rho_s = interp1d(self.psi_Te_eval, self.rho_s, kind='linear',bounds_error=False, fill_value='extrapolate')(self.psi_N_pres)

        grad_Te = np.gradient(self.T_e_pres * (1.60218e-19), self.r_psi) # gradient in J/m, T_e_pres is in eV
        self.D_ETG_x = self.P_tot_e / (self.S_plasma * abs(grad_Te)) # evaluated at each psi_N_pres, not including free parameter De_chie_etg and n_e
        self.D_NEO = 0.05 * (self.c_s * self.rho_s**2) / self.a

        self.setup_solver_grids()


    def calc_pressure_quantities_sc(self,n_e,x):
        """Calculate the pressure, alpha, and D_KBM on the psi_N_pres grid."""
        n_e = interp1d(x, n_e, kind='linear', bounds_error=False, fill_value='extrapolate')(self.psi_N_pres)
        _pres = n_e * self.T_e_pres * 1.60218e-19 # Pa
        _alpha = (
            -(2 * np.gradient(self.V_plasma, self.psi_pres) / ((2 * np.pi) ** 2))
            * self.mu0
            * np.gradient(_pres, self.psi_pres)
            * np.sqrt(self.V_plasma / (2 * self.Rmajor * np.pi ** 2))
        )
        self._D_KBM = np.where(
            _alpha > self.alpha_crit,
            self.C_KBM*(_alpha-self.alpha_crit)*(self.c_s*self.rho_s**2)/self.a,
            0)

    def update_free_params(self, alpha_crit=None, C_KBM=None, De_chie_etg=None, nFC_x0=None,
                           nFC_threshold=None, nCX_threshold=None,
                           psi_N_inner_boundary=None,
                           ncx_x0_ratio=None,
                           ne_inner=None, dne_dx_inner=None, ne_x0=None,
                           clear_solution=False):
        """Update free parameters.

        Call this instead of constructing a new instance when the MHD equilibrium
        is fixed.

        Parameters
        ----------
        alpha_crit : float
        C_KBM : float
        De_chie_etg : float
        nFC_x0 : float
        nFC_threshold : float or None, optional
            Override the FC-neutral threshold used by find_inner_boundary.
            If omitted, keeps the value from construction.
        nCX_threshold : float or None, optional
            Override the CX-neutral threshold used by find_inner_boundary.
            If omitted, keeps the value from construction.
        psi_N_inner_boundary : float, optional
            If given, the inner boundary is placed at this psi_N value directly
            and the adaptive threshold-based logic is disabled (both thresholds
            forced to None for this run).
        ncx_x0_ratio : float, optional
            Override the ratio of nCX at the separatrix to nFC at the separatrix (used in coupled solver).
            If omitted, keeps the value from construction.
        ne_inner : float, optional
            Override the electron density at the inner boundary.
            If omitted, keeps the value from construction.
        dne_dx_inner : float, optional
            Override the derivative of the electron density at the inner boundary.
            If omitted, keeps the value from construction.
        ne_x0 : float, optional
            Override the electron density at the outer boundary.
            If omitted, keeps the value from construction.
        clear_solution : bool, default True
            If True, drop cached BVP solution attributes from a previous
            :meth:`solve` call.  Set False inside the Picard loop.
        """
        
        # Set/update free parameters alpha_crit, C_KBM, De_chie_etg, nFC_x0, psi_N_inner_boundary
        if alpha_crit is not None:
            self.alpha_crit = alpha_crit
        if C_KBM is not None: 
            self.C_KBM = C_KBM
        if De_chie_etg is not None:
            self.De_chie_etg = De_chie_etg
        if nFC_x0 is not None:
            self.nFC_x0 = nFC_x0
        if ncx_x0_ratio is not None:
            self.ncx_x0_ratio = ncx_x0_ratio
            self.nCX_x0 = self.ncx_x0_ratio * self.nFC_x0

        if psi_N_inner_boundary is not None:
            self.psi_N_inner_boundary = float(psi_N_inner_boundary)
            self.nFC_threshold = None
            self.nCX_threshold = None
        else:
            if nFC_threshold is not None:
                self.nFC_threshold = nFC_threshold
            if nCX_threshold is not None:
                self.nCX_threshold = nCX_threshold

        if ne_inner is not None:
            self.ne_inner = ne_inner
        if dne_dx_inner is not None:
            self.dne_dx_inner = dne_dx_inner
        if ne_x0 is not None:
            self.ne_x0 = ne_x0

        if clear_solution:
            for _attr in ('sol', 'sol_first', 'x_sol', 'ne_sol', 'dne_dx_sol',
                          'exp_term_arr', 'nFC_sol', 'integral_from_0'):
                if hasattr(self, _attr):
                    delattr(self, _attr)

        self.invalidate_grid_cache()


    def check_free_params(self, model):
        """Raise if any of the free parameters of ``model`` is unset.

        The model is undefined without all of its free parameters; catching
        it here gives a readable error instead of a ``None`` propagating into
        ``construct_C_ETG`` or the KBM gate.  The coupled model needs one more
        parameter (``ncx_x0_ratio``) than the uncoupled one.

        Parameters
        ----------
        model : {'uncoupled', 'coupled'}
            Which solver's free-parameter set to validate.
        """
        if model == 'coupled':
            FREE_PARAM_NAMES = ("alpha_crit", "De_chie_etg", "C_KBM", "nFC_x0", "ncx_x0_ratio")
        elif model == "uncoupled":
            FREE_PARAM_NAMES = ("alpha_crit", "De_chie_etg", "C_KBM", "nFC_x0")
        else:
            raise ValueError(
                f"Unknown model {model!r}; expected 'uncoupled' or 'coupled'."
            )

        missing = [n for n in FREE_PARAM_NAMES
                   if getattr(self, n, None) is None]
        if missing:
            raise ValueError(
                f"The Saarelma-Connor {model} model needs all "
                f"{len(FREE_PARAM_NAMES)} free parameters "
                f"({', '.join(FREE_PARAM_NAMES)}); "
                f"missing: {', '.join(missing)}.  Set them on the "
                "constructor, with update_free_params(), or pass them in "
                "free_params={...} to the solver."
            )

    def apply_free_params(self, free_params=None, model=None):
        """Optionally update the free parameters, then validate them.

        Shared by every solver entry point so that ``free_params`` means the
        same thing everywhere.  Going through :meth:`update_free_params`
        (rather than assigning the attributes directly) is what keeps the
        derived quantities -- ``nCX_x0``, the inner-boundary thresholds, the
        cached solver grids -- consistent with the new values.

        Parameters
        ----------
        free_params : dict or None
            Any subset of ``{'alpha_crit', 'C_KBM', 'De_chie_etg',
            'nFC_x0'}``; omitted entries keep their current value.  Any
            further keyword accepted by :meth:`update_free_params` (e.g.
            ``psi_N_inner_boundary``, ``ne_x0``) may be included and is
            forwarded.  None skips the update and only validates.
        model : {'uncoupled', 'coupled'}
            Which solver's free-parameter set to validate against; passed
            straight to :meth:`check_free_params`.  The coupled model additionally
            requires ``ncx_x0_ratio``.
        """
        if free_params is not None:
            fp = dict(free_params)
            self.update_free_params(
                fp.pop("alpha_crit", self.alpha_crit),
                fp.pop("C_KBM", self.C_KBM),
                fp.pop("De_chie_etg", self.De_chie_etg),
                fp.pop("nFC_x0", self.nFC_x0),
                **fp,
            )
        self.check_free_params(model)


    def inner_boundary_limits(self, outer_threshold=None, safety_margin=0.01,
                              x_res=100, psi_N_default=0.85):
        """Return (psi_N_inner_limit, psi_N_outer_limit) — the valid range for
        psi_N_inner_boundary given current parameters (D_ped, nFC_x0).

        The OUTER limit (closest to separatrix, largest psi_N) is determined by
        the nFC/nCX threshold logic in ``find_inner_boundary``.
        The INNER limit (deepest in core, smallest psi_N) is found by scanning
        from the separatrix inward until ``dn_e/dx`` is no longer
        steeper than ``safety_margin * min(dn_e/dx)``.

        Parameters
        ----------
        outer_threshold : float, optional
            Threshold applied to BOTH nFC_threshold and nCX_threshold when
            computing the outer limit.  Default: keep current thresholds.
        safety_margin : float, default ``0.01``
            Fraction of the most negative ``dn_e/dx`` used as the inner
            slope cutoff (see ``psi_inner_safety_margin`` in scan notebooks).
        x_res : int
            Unused; ``setup_solver_grids`` builds its grid on ``psi_N_pres``.
        psi_N_default : float, default ``0.85``
            Default psi_N value used when no valid inner boundary is found.
        """
        # Ensure form-factor / solver-grid setup has been done.
        if not hasattr(self, 'fFC'):
            self.form_factor(type='FC')
        if not hasattr(self, 'fCX'):
            self.form_factor(type='cx')
        if not hasattr(self, 'x_init') or not hasattr(self, 'S_i_pres'):
            self.setup_solver_grids()

        # ---- OUTER limit ----------------------------------------------------
        saved_thr_fc = self.nFC_threshold
        saved_thr_cx = self.nCX_threshold
        saved_psi    = self.psi_N_inner_boundary
        saved_x_in   = self.x_inner

        if outer_threshold is not None:
            self.nFC_threshold = float(outer_threshold)
            self.nCX_threshold = float(outer_threshold)

        # Start from the default so find_inner_boundary doesn't compound onto
        # a previously narrowed value.
        self.find_inner_boundary()
        psi_N_outer = float(self.psi_N_inner_boundary)

        # Restore
        self.nFC_threshold = saved_thr_fc
        self.nCX_threshold = saved_thr_cx
        self.psi_N_inner_boundary = saved_psi
        self.x_inner = saved_x_in

        # ---- INNER limit ----------------------------------------------------
        dne_dx = np.gradient(self.n_e_pres, self.x_init)
        slope_cut = float(safety_margin) * float(np.min(dne_dx))
        psi_N_inner = None
        for i in range(len(dne_dx)):
            j = len(dne_dx) - i - 1  # separatrix -> core
            if dne_dx[j] >= slope_cut:
                psi_N_inner = float(self.psi_N_pres[j])
                break
        if psi_N_inner is None:
            if self.verbose:
                print(
                    "No valid inner boundary found, defaulting to psi_N=0.85 "
                    "for inner boundary"
                )
            psi_N_inner = psi_N_default

        # Guarantee monotonic ordering (inner <= outer) even with edge cases.
        if psi_N_inner > psi_N_outer:
            psi_N_inner, psi_N_outer = psi_N_outer, psi_N_inner

        return psi_N_inner, psi_N_outer

    def cross_section_rates(self,species='D',x_method='radas'):
        """Calculate ionization and charge-exchange rate coefficients.

        Parameters
        ----------
        self : object
            instance of saarelma_connor class
        species : string
            species of ions: 'D' or 'D-T' (D-T averages D and T RADAS rates)
        x_method : string
            'radas' (ADF11 from local RADAS dumps) or 'adas' (bundled ADAS files)
        """

        if x_method == 'adas':
            if species == 'D':
                
                # charge-exchange cross-section
                '''sigma_cx_perE = np.array([3.81*10**(-18), 3.85*10**(-18), 3.44*10**(-18), 2.71*10**(-18), 1.74*10**(-18), 8.10*10**(-20), 9.56*10**(-22), 1.46*10**(-23)]) # m^2
                E = np.array([3.23*10**(-16), 9.68*10**(-16), 3.23*10**(-15), 6.45*10**(-15), 9.68*10**(-15), 3.23*10**(-14), 9.68*10**(-14), 2.26*10**(-13)]) # J
                sigma_cx_interp = interp1d(E, sigma_cx_perE, kind='linear',fill_value='extrapolate',bounds_error=False)
                self.sigma_cx = sigma_cx_interp(0.5 * (self.M_i*self.M_eff) * self.V_cx**2) # m^2, charge-exchange cross-section'''

                # ionization rate coefficient profile: scd_adas(n_e, T_e[eV]) at each psi_Te_eval point.
                # also including CX rate coefficients from ADAS ADF11 https://open.adas.ac.uk/detail/adf11/ccd96/ccd96_d.dat
                # n_e is given on psi_ne_eval, so interpolate it onto psi_Te_eval first.
                n_e_at_Te = interp1d(self.psi_ne_eval, self.n_e, kind='linear',
                                    bounds_error=False, fill_value='extrapolate')(self.psi_Te_eval)
                n_e_input = np.mean(n_e_at_Te)
                T_e_eV = self.T_e * 1e3 # keV -> eV
                self.S_i = np.array([
                    # scd_adas(n_e_at_Te[i], T_e_eV[i]) for i in range(len(self.psi_Te_eval))
                    scd_adas(n_e_input, T_e_eV[i]) for i in range(len(self.psi_Te_eval))
                ]) # m^3/s, on psi_Te_eval
                self.S_cx = scx_adas(np.ones_like(T_e_eV) * n_e_input, T_e_eV)

            else:
                assert False, 'species not supported for x_method=adas (use D)'
        elif x_method == 'radas':
            # RADAS ADF11 SCD (effective ionisation) and CCD (CX cross-coupling).
            # Same evaluation pattern as adas: mean ne, rate vs Te profile.
            # Tables are 2D (ne, Te); ne is fixed at the profile mean.
            n_e_at_Te = interp1d(self.psi_ne_eval, self.n_e, kind='linear',
                                bounds_error=False, fill_value='extrapolate')(self.psi_Te_eval)
            ne_arr = n_e_at_Te
            # n_e_input = float(np.mean(n_e_at_Te))
            # ne_arr = np.ones_like(T_e_eV) * n_e_input
            T_e_eV = self.T_e * 1e3  # keV -> eV

            if species == 'D':
                self.S_i = np.asarray(scd_radas(ne_arr, T_e_eV, isotope='D'), dtype=float)
                self.S_cx = np.asarray(scx_radas(ne_arr, T_e_eV, isotope='D'), dtype=float)
            elif species == 'D-T':
                S_i_D = np.asarray(scd_radas(ne_arr, T_e_eV, isotope='D'), dtype=float)
                S_i_T = np.asarray(scd_radas(ne_arr, T_e_eV, isotope='T'), dtype=float)
                S_cx_D = np.asarray(scx_radas(ne_arr, T_e_eV, isotope='D'), dtype=float)
                S_cx_T = np.asarray(scx_radas(ne_arr, T_e_eV, isotope='T'), dtype=float)
                self.S_i = 0.5 * (S_i_D + S_i_T)
                self.S_cx = 0.5 * (S_cx_D + S_cx_T)
            else:
                assert False, "species must be 'D' or 'D-T' for x_method=radas"
                            
        else:
            assert False, f"x_method must be 'radas' or 'adas', got {x_method!r}"


    def form_factor(self,x,type = 'ex'):
        """Calculate the form factor for FC or charge-exchange cases
        Currently just sets to 1, but can be updated to use a more sophisticated to account for poloidal asymmetries in the FC and CX neutral profiles.

        Parameters
        ----------
        self : object
            instance of saarelma_connor class
        x : array
            radial grid to evaluate the form factor on
        type : string
            type of form factor to calculate, supporting: FC, cx
        """
        assert type != 'FC' or type != 'cx', 'form factor must be for FC or cx'

        # grad(r) and nFC or nCX are needed

        if type == 'FC':
            self.fFC = np.ones_like(x)
        elif type == 'cx':
            self.fCX = np.ones_like(x)


    def setup_solver_grids(self):
        """Setup the grids for the solver and calculates the flux surface-averaged |grad(r)| and |grad(r)|^2
        Parameters
        ----------
        self : object
            instance of saarelma_connor class

        Returns
        -------
        self.x_prev : ndarray, shape (n_psi,)
            Radial grid (shifted so zero is at the separatrix) only at midplane, defined on the psi_N_pres grid.
        self.gradr_fsa : ndarray, shape (n_psi,)
            Flux-surface-averaged |grad(r)| at each psi_N_pres surface.
        self.gradr2_fsa : ndarray, shape (n_psi,)
            Flux-surface-averaged |grad(r)|^2 at each psi_N_pres surface.
        self.S_i_pres : ndarray, shape (n_psi,)
            Ionization cross-section at each psi_N_pres surface.
        self.S_cx_pres : ndarray, shape (n_psi,)
            Charge-exchange cross-section at each psi_N_pres surface.
        self.V_cx_pres : ndarray, shape (n_psi,)
            Volume of the charge-exchange neutral at each psi_N_pres surface.
        """

        # self.r_psi is the outboard midplane minor radius for each flux surface for the psi_N_pres grid
        self.x_init = self.r_psi - self.r_psi[-1] # m, radial grid (shifted so zero is at the separatrix) only at midplane, defined on the psi_N_pres grid
        self.x_prev = self.x_init.copy() # m, radial grid (shifted so zero is at the separatrix) only at midplane, defined on the psi_N_pres grid

        # interpolate quantities on Te grid to psi_N_pres grid
        self.S_i_pres = interp1d(self.psi_Te_eval, self.S_i, kind='linear', bounds_error=False, fill_value='extrapolate')(self.psi_N_pres)
        self.S_cx_pres = interp1d(self.psi_Te_eval, self.S_cx, kind='linear', bounds_error=False, fill_value='extrapolate')(self.psi_N_pres)
        self.V_cx_pres = interp1d(self.psi_Te_eval, np.abs(self.V_cx), kind='linear', bounds_error=False, fill_value='extrapolate')(self.psi_N_pres)

        # all 1D quantities are now defined on the psi_N_pres grid, which is the same as the x_prev grid

        self.x_inner = interp1d(self.psi_N_pres, self.x_prev, kind='linear', bounds_error=False, fill_value='extrapolate')(self.psi_N_inner_boundary)

        # Equilibrium-only coefficient for the Connor-Hastie alpha when
        # written in the dp/dx form (the chain rule absorbs the dx/dpsi
        # Jacobian).  Precomputed on the parent (sorted) self.x_init grid
        # so that the solver grids can use np.interp without needing
        # np.gradient.  See App. A.7 in the writeup.
        _dxdpsi_xinit = np.gradient(self.x_init, self.psi_pres)
        _dVdpsi_xinit = np.gradient(self.V_plasma, self.psi_pres)
        self._alpha_nodp_xinit = (
            -(2 * _dVdpsi_xinit / ((2 * np.pi) ** 2))
            * self.mu0
            * np.sqrt(self.V_plasma / (2 * self.Rmajor * np.pi ** 2))
            * _dxdpsi_xinit
        ) # alpha = self._alpha_nodp_xinit * dp/dx (with dp/dx evaluated on the same grid)

    def find_inner_boundary(self):
        """Adaptively locate the inner boundary by finding where the neutral
        densities (FC and/or CX) fall below user-supplied thresholds.

        Uses the n_e profile as a proxy for the pre-solve electron
        density to estimate nFC(x) via its exponential attenuation integral
        (Eq. 11) and nCX(x) via the algebraic closure (Eq. 12).  The inner
        boundary is placed at the outermost x (closest to the separatrix)
        where *both* active thresholds are satisfied simultaneously.

        If neither threshold is set (both are None), the method returns
        immediately without changing ``self.psi_N_inner_boundary`` or
        ``self.x_inner``.

        Parameters used from self
        -------------------------
        self.nFC_threshold : float or None
            nFC/nFC(x=0) must drop below this fraction.  None disables.
        self.nCX_threshold : float or None
            nCX/nCX_peak must drop below this fraction.  None disables.
        self.n_e_pres, self.x_init : array
            density on equil-defined grid and radial grid.
        self.S_i_pres, self.S_cx_pres : array
            Ionization and CX rate coefficients on psi_N_pres grid.
        self.D_ped, self.gradr2_fsa, self.V_cx_pres : array
            Diffusion and geometry arrays on psi_N_pres grid.
        self.V_FC, self.fFC, self.fCX : float
            FC neutral speed and form factors.
        self.nFC_x0 : float
            FC neutral density at the separatrix (boundary condition).

        Updates
        -------
        self.psi_N_inner_boundary : float
            Updated to the adaptively found inner boundary psi_N.
        self.x_inner : float
            Updated to the corresponding physical x coordinate (m).
        """
        if self.nFC_threshold is None and self.nCX_threshold is None:
            self.x_inner = interp1d(self.psi_N_pres, self.x_init, kind='linear', bounds_error=False, fill_value='extrapolate')(self.psi_N_inner_boundary)
            return  # use fixed psi_N_inner_boundary and corresponding x_inner

        ne   = self.n_e_pres
        Si   = self.S_i_pres
        Scx  = self.S_cx_pres
        Dped = self.D_NEO + self._D_KBM + (self.D_ETG_x / ne)
        gr2  = self.gradr2_fsa
        Vcx  = self.V_cx_pres      # array, local thermal CX speed
        Vfc  = abs(self.V_FC)      # scalar FC speed
        fFC  = self.fFC            # form factor (= 1 currently)
        fCX  = self.fCX            # form factor (= 1 currently)
        x    = self.x_init         # physical x, separatrix = 0, inward < 0

        # ------------------------------------------------------------------ #
        # nFC estimate: integrate from separatrix inward (descending x)       #
        # nFC(x) / nFC_x0 = exp( ∫_0^x  ne*(Si+Scx)/(fFC*Vfc)  dx' )        #
        # ------------------------------------------------------------------ #
        order_desc = np.argsort(x)[::-1]   # index order: separatrix → core
        x_desc     = x[order_desc]
        integrand  = (ne * (Si + Scx)) / (fFC * Vfc)
        cumint     = cumulative_trapezoid(integrand[order_desc], x_desc, initial=0.0)
        nFC_ratio_desc = np.exp(cumint)    # decays < 1 going inward

        # map back to original (psi_N ascending) order
        nFC_ratio = np.empty_like(nFC_ratio_desc)
        nFC_ratio[order_desc] = nFC_ratio_desc

        # ------------------------------------------------------------------ #
        # nCX estimate: algebraic closure (Eq. 12)                            #
        # nCX = -(gr2*Dped/(Vcx*fCX))*(dne/dx - dne_dx_inner)               #
        #        - (Vfc*fFC/(Vcx*fCX))*((Si+Scx/2)/(Si+Scx))*nFC            #
        # ------------------------------------------------------------------ #
        dne_dx = np.gradient(ne, x)
        # Use the innermost gradient as the dne_dx_neginf proxy
        dne_dx_inner_est = dne_dx[np.argmin(x)]

        f_arr     = gr2 * Dped
        flux_term = -(f_arr / (Vcx * fCX)) * (dne_dx - dne_dx_inner_est)
        fc_term   = -(Vfc * fFC / (Vcx * fCX)) * ((Si + Scx / 2) / (Si + Scx)) * (self.nFC_x0 * nFC_ratio)
        nCX_est   = flux_term + fc_term
        nCX_est   = np.maximum(nCX_est, 0.0)   # physical lower bound

        nCX_peak  = np.max(nCX_est)
        nCX_ratio = nCX_est / nCX_peak if nCX_peak > 0 else np.zeros_like(nCX_est)

        # ------------------------------------------------------------------ #
        # Find the outermost x (closest to separatrix) where both active      #
        # thresholds are satisfied.                                            #
        # Work in ascending-x order (core first, separatrix last).            #
        # ------------------------------------------------------------------ #
        asc      = np.argsort(x)
        x_asc    = x[asc]
        psi_asc  = self.psi_N_pres[asc]

        # build combined mask: only consider thresholds the user activated
        mask = np.ones(len(x), dtype=bool)
        if self.nFC_threshold is not None:
            mask &= nFC_ratio[asc] < self.nFC_threshold
        if self.nCX_threshold is not None:
            mask &= nCX_ratio[asc] < self.nCX_threshold

        crossing = np.where(mask)[0]

        if len(crossing) == 0:
            import warnings
            warnings.warn(
                f"Neutral densities never fall below the requested thresholds "
                f"(nFC_threshold={self.nFC_threshold}, nCX_threshold={self.nCX_threshold}) "
                f"across the available domain.  Keeping the fixed inner boundary "
                f"at psi_N = {self.psi_N_inner_boundary:.3f}.",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        # The outermost (highest x, most separatrix-side) crossing point that
        # still satisfies both thresholds. We scan inward from the separatrix
        # (highest x in ascending order = last element) and take the first hit.
        idx       = crossing[-1]
        x_new     = float(x_asc[idx])
        psi_new   = float(psi_asc[idx])

        self.psi_N_inner_boundary = psi_new
        print(f"psi_N_inner_boundary: {self.psi_N_inner_boundary:.4f}")
        self.x_inner = x_new
        print(f"x_inner: {self.x_inner:.4f} m")

    def non_dimensionalize(self, x, y, L=None, n0=None):
        """Non-dimensionalize the BVP variables.

        Introduces xi = x / L and N = ne / n0 so that both the independent
        and dependent variables are O(1).

        Parameters
        ----------
        self : object
            instance of saarelma_connor class
        x : ndarray
            Physical radial grid (m).
        y : ndarray, shape (2, n_points)
            [ne, dne/dx] guess in physical units.
        L : float, optional
            Length scale (m).  Default ``|x_inner|``.
        n0 : float, optional
            Density scale (m^-3).  Default ``ne_x0``.

        Sets
        ----
        self._L, self._n0 : float
            Stored scales for later de-normalization.
        self.xi : ndarray
            Normalized grid (dimensionless, -1 to 0).
        self.N_guess : ndarray, shape (2, n_points)
            [N, dN/dxi] initial guess in normalized units.
        self.dNdxi_neginf : float
            Normalized Neumann BC value.
        """
        if L is None:
            L = abs(self.x_inner)
        if n0 is None:
            n0 = self.ne_x0
        self._L = L
        self._n0 = n0

        self.xi = x / L
        N = y[0] / n0
        dNdxi = y[1] * (L / n0)   # dne/dx = (n0/L)*dN/dxi  =>  dN/dxi = (L/n0)*dne/dx
        self.N_guess = np.vstack([N, dNdxi])

        self.dNdxi_neginf = self.dne_dx_neginf * (L / n0)
    
    def compute_post_solve_SC_neutrals(self):
        """Franck--Condon and charge-exchange densities after ``solve_simplified()``.

        Uses the same closures as ``find_inner_boundary`` (Eqs.~(11)--(12) in
        Saarelma et al., 2023): exponential attenuation of FC neutrals
        from the separatrix and the algebraic CX relation.

        Returns
        -------
        nFC, nCX : ndarray
            Neutral densities (m^-3) on ``x``.
        """
        x = self.x_sol
        dne_dx = self.dne_dx_sol

        ne_x = interp1d(self.x_sol, self.ne_sol, kind='linear', bounds_error=False, fill_value='extrapolate')

        D_ped = self.D_NEO + self._D_KBM + (self.D_ETG_x / ne_x(self.x_prev))

        Si = interp1d(self.x_init, self.S_i_pres, kind='linear',
                      bounds_error=False, fill_value='extrapolate')(x)
        Scx = interp1d(self.x_init, self.S_cx_pres, kind='linear',
                       bounds_error=False, fill_value='extrapolate')(x)
        gr2 = interp1d(self.x_init, self.gradr2_fsa, kind='linear',
                       bounds_error=False, fill_value='extrapolate')(x)
        Dped = interp1d(self.x_prev, D_ped, kind='linear',
                        bounds_error=False, fill_value='extrapolate')(x)
        Vcx = interp1d(self.x_init, self.V_cx_pres, kind='linear',
                       bounds_error=False, fill_value='extrapolate')(x)

        Vfc = abs(self.V_FC)
        fFC = self.fFC
        fCX = self.fCX

        integrand = self.ne_sol * (Si + Scx) / (fFC * Vfc)
        order_desc = np.argsort(x)[::-1]
        x_desc = x[order_desc]
        cumint = cumulative_trapezoid(integrand[order_desc], x_desc, initial=0.0)
        integral_from_0 = np.empty_like(cumint)
        integral_from_0[order_desc] = cumint
        nFC = self.nFC_x0 * np.exp(integral_from_0)

        flux_term = -(gr2 * Dped / (Vcx * fCX)) * (dne_dx - self.dne_dx_neginf)
        fc_term = -(Vfc * fFC / (Vcx * fCX)) * ((Si + Scx / 2) / (Si + Scx)) * nFC
        nCX = np.maximum(flux_term + fc_term, 0.0)
        return nFC, nCX
    
    def invalidate_grid_cache(self):
        """Drop the cached solver-grid setup (see _ensure_coefficient_grids).

        Called automatically by :meth:`update_free_params`.  Call manually
        after changing equilibrium inputs or other quantities that affect
        ``setup_solver_grids`` / ``calc_gradr``.
        """
        self._grid_cache = {}

    def _ensure_coefficient_grids(self, x_res, force=False):
        """Run ``form_factor`` + ``setup_solver_grids`` once per ``x_res``."""
        key = int(x_res)
        if force or self._grid_cache.get("x_res") != key:
            self.setup_solver_grids()
            self.form_factor(type='FC',x=self.x_init)
            self.form_factor(type='cx',x=self.x_init)
            self._grid_cache["x_res"] = key

    def construct_C_ETG(self): # on x_init grid
        DeltaT_e = np.gradient(self.T_e_pres * (1.60218e-19), self.x_init) # gradient in J/m, T_e_pres is in eV
        self.C_ETG = self.De_chie_etg * self.P_tot_e / (self.S_plasma * abs(DeltaT_e)) # evaluated at x_init

    def fsa(self,A,flux_surfaces='T_e'):
        """Flux surface average a quantity as defined by ⟨A⟩= int(R^2Adθ)/ int(R^2dθ) in S. Saarelma et al 2023 Nucl. Fusion 63 052002

        Parameters
        ----------
        self : object
            instance of saarelma_connor class
        A : array
            2D array of A values at each R_grid, Z_grid.
        flux_surfaces : string
            which flux surface to average over, supporting: T_e, psi_N_pres
             
        """

        R_axis = self.eq['raxis']
        Z_axis = self.eq['zaxis']

        if flux_surfaces == 'T_e':
            psi_N_vals = self.psi_Te_eval
        elif flux_surfaces == 'psi_N_pres':
            psi_N_vals = self.psi_N_pres
        else:
            assert False, 'valid flux_surfaces method must be provided'

        A_clean = np.where(np.isfinite(A), A, 0.0) # replace nan values with 0.0
        A_spl = RectBivariateSpline(self.zgrid, self.rgrid, A_clean)
        fsa_A = np.full(len(psi_N_vals), np.nan)

        fig, ax = plt.subplots()
        for i, psi_val in enumerate(psi_N_vals):
            if psi_val <= 0.01 or psi_val >= 0.99:
                continue

            ax.cla()
            cs = ax.contour(self.rgrid, self.zgrid, self.psi_RZ_N,
                            levels=[psi_val])

            segs = cs.allsegs[0]
            # Closed contour around the axis = the real flux surface
            # (not open SOL/divertor legs or islands).
            seg = ESCAPE_state._select_core_contour(segs, R_axis, Z_axis)
            if seg is None:
                continue  # stays NaN; callers interpolate over gaps
            R_c, Z_c = seg[:, 0], seg[:, 1] # R, Z coordinates of the contour

            # poloidal angle measured from the magnetic axis
            # R_c_ax = (((R_c - R_axis)**2) + ((Z_c - Z_axis)**2))**0.5
            # theta_c = np.arcsin( (Z_c - Z_axis) / R_c_ax )
            theta_c = np.arctan2(Z_c - Z_axis, R_c - R_axis) # theta at all points on contour
            theta_c, R_c, Z_c = ESCAPE_state._sort_dedup_close_theta(theta_c, R_c, Z_c)

            A_c = A_spl(Z_c, R_c, grid=False)

            den = simpson(R_c**2, theta_c)
            if abs(den) < 1e-30:
                continue
            fsa_A[i] = simpson(R_c**2 * A_c, theta_c) / den

        plt.close(fig)

        return fsa_A

    def psi_rz_expand(self,A,psi_N_A='T_e'):
        """For A defined for each psi_N, expand to all R_grid, Z_grid.

        Parameters
        ----------
        self : object
            instance of saarelma_connor class
        A : array
            1D array of A values at each psi_N.
        psi_N_A : array
            1D array of psi_N values at which A is defined.

        Returns
        -------
        A_expanded : array
            2D array of A values at each R_grid, Z_grid.
             
        """

        # psi_N values at which A is defined
        if psi_N_A == 'T_e':
            psi_N_A = self.psi_Te_eval # 1D array of psi_N values at which T_e is evaluated
        elif psi_N_A == 'T_i':
            psi_N_A = self.psi_Ti_eval # 1D array of psi_N values at which T_i is evaluated
        else:
            assert False, 'valid psi_N_A method must be provided'

        # Interpolate: psi_N -> A, then evaluate on the 2D psi_N map
        A_interp = interp1d(psi_N_A, A, kind='linear',
                            bounds_error=False, fill_value=np.nan)
        return A_interp(self.psi_RZ_N)

    # ------------------------------------------------------------------
    # Unified Saarelma-Connor solver interface
    # ------------------------------------------------------------------

    #: Model name -> the solver entry point it dispatches to.
    _MODEL_ENTRY_POINTS = {
        'coupled': 'solve_coupled',      # coupled n_e / n_FC / n_CX
        'uncoupled': 'solve_uncoupled',  # original single-equation n_e model
    }

    #: Optional per-solver attributes copied into result['diagnostics'].
    #: Read with getattr(..., None), so an attribute a given solver never
    #: sets simply comes back as None.
    _RESULT_DIAGNOSTIC_ATTRS = (
        'picard_info', 'kbm_info', 'grad_bc_info',
        'alpha_bar_ped', 'kbm_gate_on', 'dne_dx_inner_solved',
        'dne_dx_neginf',
        'hat_x_sol', 'hat_ne_sol', 'hat_nFC_sol', 'hat_nCX_sol',
        'E_sol',
    )

    @classmethod
    def _normalise_model(cls, model):
        """Map a user-supplied model name onto ``'uncoupled'`` or ``'coupled'``."""
        key = str(model).strip().lower()
        if key not in cls._MODEL_ENTRY_POINTS:
            raise ValueError(
                f"model must be 'uncoupled' or 'coupled'; got {model!r}."
            )
        return key

    def _accepted_solve_kwargs(self, model):
        """Keyword names that the solver of `model` accepts."""
        method = getattr(self, self._MODEL_ENTRY_POINTS[model])
        return {name for name, param in inspect.signature(method).parameters.items()
                if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                  inspect.Parameter.KEYWORD_ONLY)}

    def _filter_solve_kwargs(self, model, kwargs):
        """Drop kwargs that have no effect on the chosen model, printing which
        ones were dropped and why (on the first call on this instance only,
        so an ESCAPE loop does not repeat it every iteration).

        This lets one parameter dict (e.g. ``sc_params`` in ESCAPE_solve,
        which also holds the ``init_saarelmaconnor`` settings and the
        arguments of the other model) drive either solver.

        Returns
        -------
        dict
            The kwargs the chosen solver will actually use.
        """
        accepted = self._accepted_solve_kwargs(model)
        unused = sorted(set(kwargs) - accepted)
        if not unused:
            return dict(kwargs)

        other = 'uncoupled' if model == 'coupled' else 'coupled'
        other_accepted = self._accepted_solve_kwargs(other)

        if not getattr(self, '_unused_solve_kwargs_reported', False):
            detail = []
            for name in unused:
                if name in other_accepted:
                    detail.append(f"{name} (only for model={other!r})")
                else:
                    detail.append(f"{name} (not a solver argument)")
            print(f"solve_scmodel(model={model!r}): "
                  f"not using {', '.join(detail)}")
            self._unused_solve_kwargs_reported = True

        return {k: v for k, v in kwargs.items() if k in accepted}

    def solve_scmodel(self, model, **kwargs):
        """Solve the pedestal problem with the chosen physics model.

        Parameters
        ----------
        model : {'uncoupled', 'coupled'}
            ``'coupled'`` solves the coupled three-equation system for n_e,
            n_FC and n_CX via :meth:`solve_coupled`.  ``'uncoupled'`` solves
            the original single-equation Saarelma-Connor model for n_e via
            :meth:`solve_uncoupled`, with the neutrals recovered afterwards.
            Both are solved in non-dimensional form with scipy.
        free_params : dict, optional (in ``**kwargs``)
            Free parameters (``alpha_crit``, ``C_KBM``, ``De_chie_etg``,
            ``nFC_x0``, and ``ncx_x0_ratio`` for the coupled model).  Set on
            the state via :meth:`update_free_params` before dispatching, so
            they need not have been set earlier; the solver then validates
            them.
        **kwargs
            Passed to the chosen solver.  Arguments that have no effect on
            the chosen model are dropped, and their names printed; see
            :meth:`_filter_solve_kwargs`.

        Returns
        -------
        dict
            See :meth:`_build_result_dict`.
        """
        model = self._normalise_model(model)
        kwargs = dict(kwargs)

        # Initialise the free parameters here rather than in the solver's
        # apply_free_params, whose getattr defaults need them already set.
        free_params = kwargs.pop('free_params', None)
        if free_params is not None:
            self.update_free_params(**free_params)

        kwargs = self._filter_solve_kwargs(model, kwargs)
        solver = getattr(self, self._MODEL_ENTRY_POINTS[model])
        return solver(**kwargs)

    def _build_result_dict(self, model):
        """Assemble the common result dictionary returned by every solver.

        Both models fill the same keys, so callers parse one schema
        regardless of which solver ran.

        Parameters
        ----------
        model : {'uncoupled', 'coupled'}
            Which model produced the solution currently on the instance.

        Returns
        -------
        dict
            ``model`` : str

            ``x`` : ndarray
                Radial grid (m), zero at the separatrix.
            ``ne``, ``dne_dx`` : ndarray
                Electron density (m^-3) and its gradient (m^-4) on ``x``.
            ``nFC``, ``nCX`` : ndarray
                Franck-Condon and charge-exchange neutral densities
                (m^-3) on ``x``.  Solved as unknowns by the coupled model;
                derived from the converged n_e by the uncoupled model.
            ``T_e_pres``, ``psi_N_pres`` : ndarray
                Electron temperature and normalised flux of the input
                profiles, passed through for downstream convenience.
            ``diagnostics`` : dict
                Per-solver extras (Picard/KBM/shooting info, the
                non-dimensional profiles); entries the solver never set
                are ``None``.
        """
        x = np.asarray(self.x_sol, dtype=float)
        ne = np.asarray(self.ne_sol, dtype=float)

        # Branch on `model` rather than on which attributes happen to
        # exist: solving uncoupled on an instance that previously ran coupled would
        # otherwise pick up that run's stale nFC_sol / nCX_sol.
        if model == 'coupled':
            nFC = np.asarray(self.nFC_sol, dtype=float)
            nCX = np.asarray(self.nCX_sol, dtype=float)
            # The coupled solver does not carry the gradient as an unknown.
            dne_dx = np.gradient(ne, x)
        else:
            # n_FC and n_CX are not unknowns of the single-equation model;
            # they follow from the converged n_e via Saarelma Eqs. (11)-(12).
            # Not compute_post_solve_SC_neutrals(): it assumes the solution
            # grid matches x_init and omits De_chie_etg from D_ETG.
            nFC, nCX = self._post_solve_neutrals_sc()
            nFC = np.asarray(nFC, dtype=float)
            nCX = np.asarray(nCX, dtype=float)
            dne_dx = np.asarray(self.dne_dx_sol, dtype=float)

        diagnostics = {name: getattr(self, name, None)
                       for name in self._RESULT_DIAGNOSTIC_ATTRS}

        self.result = {
            'model': model,
            'x': x,
            'ne': ne,
            'dne_dx': dne_dx,
            'nFC': nFC,
            'nCX': nCX,
            'T_e_pres': np.asarray(self.T_e_pres, dtype=float),
            'psi_N_pres': np.asarray(self.psi_N_pres, dtype=float),
            'diagnostics': diagnostics,
        }
        return self.result


#: Backwards-compatible alias for the pre-refactor base-class name.  The
#: full model (base + both solver mixins) is escape.saarelma_connor.saarelma_connor_api.saarelma_connor.
saarelma_connor_base = SaarelmaConnorBase