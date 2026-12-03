def read_popcon(path, keys):
    """
    Read named entries from the SPARCPublic POPCON CSV.

    Returns
    -------
    dict
        key -> {'value': float, 'unit': str}
    """
    import csv

    wanted = {k.lower(): k for k in keys}
    found = {}
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get('Variable') or row.get('variable') or '').strip()
            if name.lower() not in wanted:
                continue
            val = float(row.get('Value') or row.get('value'))
            unit = (row.get('Unit') or row.get('unit') or '').strip()
            found[wanted[name.lower()]] = {'value': val, 'unit': unit}

    missing = [k for k in keys if k not in found]
    if missing:
        raise KeyError(f'Missing {missing} in {path}')
    return found


def _to_watts(value, unit):
    unit_to_W = {'': 1.0, 'w': 1.0, 'kw': 1e3, 'mw': 1e6, 'gw': 1e9}
    key = (unit or 'W').strip().lower()
    if key not in unit_to_W:
        raise ValueError(f'Unrecognized power unit {unit!r}')
    return value * unit_to_W[key]
