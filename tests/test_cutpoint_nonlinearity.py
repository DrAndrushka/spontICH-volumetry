"""Step 7 — the spline basis the risk curve is drawn with."""
from __future__ import annotations

import numpy as np
import pytest


from heavy_machinery import cutpoint as nl


# --- knots -----------------------------------------------------------------
def test_knots_sit_at_harrells_quantiles_and_degrade_cleanly():
    assert nl.DEFAULT_N_KNOTS == 3

    x = np.arange(1001, dtype=float)
    knots = nl.YlivertainenCutpoint._nonlinearity_default_knots(x, 3)
    assert knots.size == 3
    assert knots == pytest.approx(np.quantile(x, (0.10, 0.50, 0.90)))

    # A third of this cohort sits at zero, which ties the lower quantiles.
    piled = np.concatenate([np.zeros(60), np.arange(1, 41, dtype=float)])
    assert nl.YlivertainenCutpoint._nonlinearity_default_knots(piled, 3).size < 3

    assert nl.YlivertainenCutpoint._nonlinearity_default_knots(np.ones(50), 3).size == 0


# --- the basis -------------------------------------------------------------
def test_the_basis_nests_the_linear_term_and_stays_linear_in_the_tails():
    """The nesting is what makes the likelihood-ratio test valid, and
    'restricted' means the tails cannot flap."""
    x = np.linspace(0, 10, 50)
    basis = nl.YlivertainenCutpoint._nonlinearity_rcs_basis(x, nl.YlivertainenCutpoint._nonlinearity_default_knots(x, 3))
    assert basis[:, 0] == pytest.approx(x)

    x = np.linspace(0, 10, 60)
    assert nl.YlivertainenCutpoint._nonlinearity_rcs_basis(x, nl.YlivertainenCutpoint._nonlinearity_default_knots(x, 3)).shape[1] == 2
    assert nl.YlivertainenCutpoint._nonlinearity_rcs_basis(np.linspace(0, 10, 30), np.array([1.0, 2.0])).shape[1] == 1

    x = np.linspace(0, 100, 400)
    knots = nl.YlivertainenCutpoint._nonlinearity_default_knots(x, 3)
    basis = nl.YlivertainenCutpoint._nonlinearity_rcs_basis(x, knots)
    tail = x > knots[-1]
    combined = basis[tail, 0] + basis[tail, 1]
    assert np.ptp(np.diff(np.diff(combined))) == pytest.approx(0.0, abs=1e-8)


# --- the test itself -------------------------------------------------------
