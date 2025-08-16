from __future__ import annotations

import numpy as np
import numpy_financial as npf


def npv(discount_rate: float, cash_flows: np.ndarray) -> np.ndarray:
    """
    Compute NPV per run for arrays of cash flows.
    cash_flows: shape [n_runs, horizon+1] with t=0 at column 0.
    """
    t = np.arange(cash_flows.shape[1], dtype=np.float64)
    discount_factors = 1.0 / ((1.0 + discount_rate) ** t)
    return (cash_flows * discount_factors).sum(axis=1)


def irr(cash_flows: np.ndarray) -> np.ndarray:
    """
    Compute IRR per run, marking invalid cases as NaN.
    cash_flows: shape [n_runs, horizon+1]
    """
    n_runs = cash_flows.shape[0]
    irr_values = np.empty(n_runs, dtype=np.float64)
    irr_values.fill(np.nan)

    signs = np.signbit(cash_flows)  # True if negative
    has_pos = (~signs).any(axis=1)
    has_neg = signs.any(axis=1)
    valid = has_pos & has_neg

    for i in np.where(valid)[0]:
        cf = cash_flows[i]
        try:
            r = npf.irr(cf)
            irr_values[i] = r if np.isfinite(r) else np.nan
        except Exception:
            irr_values[i] = np.nan
    return irr_values
