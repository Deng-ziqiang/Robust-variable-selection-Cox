"""Candidate PH designs for the additional simulations in Reviewer 2, Major 7.

Only X, L and R are observations. Keep T, f, active and affected outside
fitting, preprocessing and tuning. Reuse a seed across contamination settings
to replay one latent sample, including the clean intervals. Use a distinct seed
for each split and replicate. Generate the final test split with "clean".
"""

import numpy as np
from scipy.optimize import brentq


_ACTIVE = {"linear": 5, "additive": 3, "interaction": 5}
_CONTAMINATION = ("clean", "row", "cell", "active", "visit")
_RHO = 0.5
_CELL_RATE = 0.01
_GAP_UPPER = 0.1 * np.arange(3, 9)  # six gaps, before multiplying by scale


def _validate(case, baseline, n):
    if case not in _ACTIVE:
        raise ValueError(f"Unknown effect {case!r}")
    if baseline not in ("weibull", "quadratic"):
        raise ValueError(f"Unknown baseline {baseline!r}")
    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("n must be a positive integer")


def _streams(seed, calibration=False):
    # The two domains are disjoint even when the numerical seeds coincide.
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    root = np.random.SeedSequence(int(seed), spawn_key=(int(calibration),))
    return [np.random.default_rng(s) for s in root.spawn(2 if calibration else 5)]


def _covariates(rng, n, p):
    """Stationary Gaussian AR(1) with unit marginal variances."""
    x = rng.standard_normal((n, p))
    x[:, 1:] *= np.sqrt(1.0 - _RHO**2)
    for j in range(1, p):
        x[:, j] += _RHO * x[:, j - 1]
    return x


def _effect(x, case):
    if case == "linear":
        return x[:, :5].sum(axis=1)
    if case == "additive":
        b = np.sqrt(3.0) * np.eye(3)
    elif case == "interaction":
        b = np.array([[np.sqrt(3.0), 0, 0, 0, 0],
                      [0, 1, 1, 0, 0],
                      [0, 0, 0, 1, 1]])
    else:
        raise ValueError(f"Unknown effect {case!r}")

    # Z = B X_active is centered Gaussian with each Var(Z_j) = 3.
    # E sin(Z_j) = 0 and E sin(Z_j) sin(Z_k) = exp(-3) sinh(C_jk).
    # Both effects match the clean population variance of the original Case 2.
    j = np.arange(b.shape[1])
    sigma = _RHO ** np.abs(j[:, None] - j)
    c = b @ sigma @ b.T
    a = np.sqrt(1.89 / (np.exp(-3.0) * np.sinh(c).sum()))
    return a * np.sin(x[:, :b.shape[1]] @ b.T).sum(axis=1)


def cumulative(t, baseline):
    """Baseline cumulative hazard for nonnegative times, including +infinity."""
    t = np.asarray(t, dtype=float)
    if not np.all(t >= 0):
        raise ValueError("Times must be nonnegative")
    if baseline == "weibull":
        return (2.0 * t) ** 1.25
    if baseline == "quadratic":
        return t + t**2
    raise ValueError(f"Unknown baseline {baseline!r}")


def _inverse(z, baseline):
    if baseline == "weibull":
        return 0.5 * z**0.8
    if baseline == "quadratic":
        return z / (0.5 + np.sqrt(0.25 + z))  # stable for small z
    raise ValueError(f"Unknown baseline {baseline!r}")


def _visits(rng, n, scale):
    gaps = rng.uniform(0.1, _GAP_UPPER, size=(n, 6))
    return scale * gaps.cumsum(axis=1)


def _intervals(t, visits):
    """Retain the observed cell (L, R], with ties assigned to its right edge."""
    i = np.arange(t.size)
    k = (visits < t[:, None]).sum(axis=1)
    edges = np.column_stack((np.zeros(t.size), visits, np.full(t.size, np.inf)))
    return edges[i, k], edges[i, k + 1]


def _solve_scale(risk, last, baseline, target):
    def residual(scale):
        return np.exp(-risk * cumulative(scale * last, baseline)).mean() - target

    # For positive risk and last, mean survival decreases from 1 to 0.
    upper = 1.0
    while residual(upper) > 0:
        upper *= 2.0
    return brentq(residual, 0.0, upper, xtol=1e-12)


def calibrate(case, baseline, target, seed=20261220, n=100_000):
    """Calibrate once per effect, baseline and right-censoring target.

    Freeze the result for all splits, replicates and contaminations in that
    design. The independent pilot averages conditional survival at visit six.
    Only the leading active Gaussian coordinates enter this expectation.
    """
    _validate(case, baseline, n)
    if not 0 < target < 1:
        raise ValueError("target must lie strictly between 0 and 1")
    cov_rng, visit_rng = _streams(seed, calibration=True)
    x = _covariates(cov_rng, n, _ACTIVE[case])
    risk = np.exp(_effect(x, case))
    last = _visits(visit_rng, n, 1.0)[:, -1]
    return _solve_scale(risk, last, baseline, target)


def _corrupt(x, left, right, active, contamination, rate, mask_rng, error_rng):
    """Modify recorded fields in place after bracketing the true event."""
    n, p = x.shape
    affected = np.zeros(n, dtype=bool)
    if contamination == "clean":
        return affected
    if contamination == "cell":
        mask = mask_rng.random(x.shape) < _CELL_RATE
        x[mask] += error_rng.standard_t(3, size=np.count_nonzero(mask))
        return mask.any(axis=1)

    rows = mask_rng.permutation(n)[:int(np.floor(rate * n))]
    affected[rows] = True
    if contamination == "visit":
        # Scale all dates within a record together. Retain inspection statuses.
        # The reported interval can therefore fail to contain the true T.
        factor = error_rng.choice([0.5, 2.0], size=rows.size)
        left[rows] *= factor
        right[rows] *= factor
    else:
        # Share the active shifts exactly between paired row and active arms.
        shifts = error_rng.standard_t(3, size=(rows.size, p))
        if contamination == "row":
            x[rows] += shifts
        else:
            x[np.ix_(rows, active)] += shifts[:, active]
    return affected


def generate(case, baseline, contamination, seed, n, p, scale, rate=0.1):
    """Draw one sample using a fixed, externally calibrated inspection scale.

    Row, active and visit errors use floor(rate*n) randomly selected subjects.
    Cell errors use fixed independent 1% masks. All covariate shifts are t(3)
    with scale one. The affected flag marks subjects selected for any error.
    Active indices are zero-based. Right-censored R values remain infinite.
    """
    _validate(case, baseline, n)
    if contamination not in _CONTAMINATION:
        raise ValueError(f"Unknown contamination {contamination!r}")
    if not isinstance(p, (int, np.integer)) or p < _ACTIVE[case]:
        raise ValueError(f"p must be an integer >= {_ACTIVE[case]}")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")
    if not 0 <= rate <= 1:
        raise ValueError("rate must lie in [0, 1]")

    cov_rng, event_rng, visit_rng, mask_rng, error_rng = _streams(seed)
    active = np.arange(_ACTIVE[case])
    x = _covariates(cov_rng, n, p)
    f = _effect(x, case)
    e = event_rng.standard_exponential(n)
    while np.any(e == 0):
        e[e == 0] = event_rng.standard_exponential(np.count_nonzero(e == 0))
    t = _inverse(e * np.exp(-f), baseline)
    visits = _visits(visit_rng, n, scale)
    left, right = _intervals(t, visits)
    affected = _corrupt(x, left, right, active, contamination, rate, mask_rng, error_rng)
    return dict(X=x, L=left, R=right, T=t, f=f, active=active, affected=affected)
