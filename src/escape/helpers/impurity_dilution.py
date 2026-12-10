"""Ion dilution factor from a single impurity species."""

# Charge of each supported impurity (fully stripped)
IMPURITY_Z = {'carbon': 6}


def dilution_factor(impurity_dilution, Z_eff, Z_i=1):
    """Total ion density (main ions + impurity) relative to n_e.

    With quasineutrality n_e = Z_i n_i + Z_imp n_imp and
    Z_eff = (Z_i^2 n_i + Z_imp^2 n_imp) / n_e, the main-ion and impurity
    fractions are n_i/n_e = (Z_imp - Z_eff) / (Z_i (Z_imp - Z_i)) and
    n_imp/n_e = (Z_eff - Z_i) / (Z_imp (Z_imp - Z_i)). Their sum is the
    factor fd returned here, so the ion pressure is fd * n_e * T_i (impurity
    at T_i). For Z_i = 1 and carbon (Z_imp = 6), fd = (7 - Z_eff) / 6.

    imp = impurity
    eff = effective

    Parameters
    ----------
    impurity_dilution : str or None
        'carbon' (C6+), or None for no impurities (fd = 1, Z_eff ignored).
    Z_eff : float
        Effective charge; must satisfy Z_i <= Z_eff <= Z_imp.
    Z_i : float
        Main-ion charge.

    Returns
    -------
    fd : float
        (n_i + n_imp) / n_e, dimensionless.
    """
    if impurity_dilution is None:
        return 1.0
    if impurity_dilution not in IMPURITY_Z:
        raise NotImplementedError(
            f"impurity_dilution={impurity_dilution!r} is not implemented; "
            f"use None or one of {sorted(IMPURITY_Z)}.")
    Z_imp = IMPURITY_Z[impurity_dilution]
    Z_eff = float(Z_eff)
    if not Z_i <= Z_eff <= Z_imp:
        raise ValueError(
            f"Z_eff = {Z_eff} is outside [Z_i, Z_{impurity_dilution}] = "
            f"[{Z_i}, {Z_imp}]: with {impurity_dilution} as the only impurity "
            f"a density would be negative.")
    n_main = (Z_imp - Z_eff) / (Z_i * (Z_imp - Z_i))
    n_imp = (Z_eff - Z_i) / (Z_imp * (Z_imp - Z_i))
    return n_main + n_imp
