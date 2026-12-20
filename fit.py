"""Candidate RNICVS fit for paired ablations (CPU, float64).

The caller supplies training rows and fixed raw row weights. Use unit weights
to disable Mallows weighting, alpha=0 to disable Catoni, and subset the rows
before calling for the deletion arm. The screening and pruning loop follows
the revised Algorithm 1. Finite projected SGD gives no global accuracy
certificate. Adam is a separate refit with the last pruned gates frozen.
"""

import math
from numbers import Integral

import numpy as np
from scipy.interpolate import BSpline
import torch
from torch import nn
from torch.nn import functional as F


# Common pilot settings, independent of the validation and test outcomes.
M0 = 3.0
MW = 3.0
LAMBDA1 = 5e-4
LAMBDA2 = 1.25e-3
ADAM_LR = 5e-4
WIDTH = 100
DTYPE = torch.float64


def _matrix(X, p=None):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or 0 in X.shape or (p is not None and X.shape[1] != p):
        raise ValueError("X must be a nonempty matrix with the fitted column count")
    if not np.isfinite(X).all():
        raise ValueError("X must be finite")
    return torch.tensor(np.ascontiguousarray(X), dtype=DTYPE)


def _endpoints(L, R, n):
    L, R = (np.asarray(t, dtype=np.float64) for t in (L, R))
    if L.shape != (n,) or R.shape != (n,):
        raise ValueError("L and R must be 1D with one entry per row")
    if not (np.isfinite(L).all() and (L >= 0).all() and (R > L).all()):
        raise ValueError("Require finite 0 <= L < R, allowing R=+inf")
    return L, R


def _finite(x, name):
    if not torch.isfinite(x).all():
        raise FloatingPointError(f"Nonfinite {name}")
    return x


class _Basis:
    """Integrated clamped quadratic B-splines on [0, horizon]."""

    def __init__(self, n, horizon):
        self.horizon = horizon
        v = math.ceil(n ** 0.3)
        self.k = v + 3
        self.edges = np.linspace(0.0, horizon, v + 2)
        knots = np.r_[0.0, 0.0, self.edges, horizon, horizon]
        self.derivative = BSpline(knots, np.eye(self.k), 2, extrapolate=False)

    def integral(self, a, b):
        """Integrate on [a,b] directly, even for very short finite cells."""
        # Split at knots. Two Gauss points per span are exact for quadratics.
        lo = np.maximum(a[:, None], self.edges[:-1])
        hi = np.minimum(b[:, None], self.edges[1:])
        row, col = np.nonzero(hi > lo)
        start = lo[row, col]
        width = hi[row, col] - start
        u = 0.5 - 1 / math.sqrt(12)
        pair = self.derivative(start + u * width) + self.derivative(start + (1 - u) * width)
        out = np.zeros((len(a), self.k))
        np.add.at(out, row, (0.5 * width)[:, None] * pair)
        # Later finite validation times use the endpoint hazard c[-1].
        # Infinite right endpoints are handled separately in _Cells.
        out[:, -1] += np.maximum(b - np.maximum(a, self.horizon), 0.0)
        if (out < 0).any() or not np.allclose(out.sum(1), b - a, rtol=1e-12, atol=0):
            raise FloatingPointError("Invalid integrated B-spline design")
        return torch.from_numpy(out)


class _Cells:
    def __init__(self, basis, L, R):
        finite = np.isfinite(R)
        self.finite = torch.from_numpy(finite)
        self.left = basis.integral(np.zeros_like(L), L)
        self.increment = basis.integral(L[finite], R[finite])

    def loss(self, effect, c, alpha):
        """Per-row phi_alpha(-log P(L<T<=R)), before external weighting."""
        # Write -log P = H(L) + g(Delta H), with g=0 for R=+inf.
        # Keep H(L) in log space for Catoni. L=0 contributes exactly zero.
        left = self.left @ c
        zero = left == 0
        log_h = (effect + left.masked_fill(zero, 1.0).log()).masked_fill(zero, -torch.inf)
        log_delta = effect[self.finite] + (self.increment @ c).log()
        correction = torch.zeros_like(effect)
        correction[self.finite] = _log_survival_difference(log_delta)
        if alpha == 0:
            return log_h.exp() + correction

        # q = log(1 + alpha*z). Use 1 + u + u^2/2 = ((1+u)^2+1)/2
        # to avoid forming exp(effect) or squaring a large z.
        q = torch.logaddexp(log_h + math.log(alpha), torch.log1p(alpha * correction))
        return (2 * q + torch.log1p(0.5 * torch.expm1(-2 * q))) / alpha


def _log_survival_difference(log_delta):
    """-log(1-exp(-exp(log_delta))) with float64 tail limits."""
    # Below -35 the correction to -log_delta is smaller than one ulp.
    # Above 7 the result rounds to zero. Keep both autograd branches finite.
    delta = log_delta.clamp(-35.0, 7.0).exp()
    middle = torch.where(
        delta <= math.log(2),
        -torch.log(-torch.expm1(-delta)),
        -torch.log1p(-torch.exp(-delta)),
    )
    return torch.where(log_delta < -35.0, -log_delta, middle)


class _Model(nn.Module):
    def __init__(self, p, k, seed):
        super().__init__()
        self.w = nn.Parameter(torch.full((p,), M0 / (2 * math.sqrt(p)), dtype=DTYPE))
        # softplus(inv_softplus(1)) initializes every spline coefficient at 1.
        self.raw_c = nn.Parameter(torch.full((k,), math.log(math.expm1(1.0)), dtype=DTYPE))
        rng = torch.Generator().manual_seed(seed)
        self.theta = nn.ParameterList()
        for d, width in ((p, WIDTH), (WIDTH, WIDTH), (WIDTH, 1)):
            h = min(MW / 2, d ** -0.5)
            for shape in ((width, d), (width,)):
                init = torch.empty(shape, dtype=DTYPE).uniform_(-h, h, generator=rng)
                self.theta.append(nn.Parameter(init))

    def forward(self, X):
        w1, b1, w2, b2, w3, b3 = self.theta
        h1 = F.relu(F.linear(X * self.w, w1, b1))
        h2 = F.relu(F.linear(h1, w2, b2))
        return F.linear(h2, w3, b3).squeeze(-1)

    def coefficients(self):
        return F.softplus(self.raw_c)

    def penalty(self):
        return LAMBDA1 * self.w.square().sum() + LAMBDA2 * sum(
            p.square().sum() for p in self.theta
        )

    @torch.no_grad()
    def project(self, active):
        self.w.clamp_(-M0, M0).masked_fill_(~active, 0)
        for p in self.theta:
            p.clamp_(-MW, MW)

    @torch.no_grad()
    def check(self, active):
        if self.w[~active].count_nonzero() or _finite(self.w, "gates").abs().max() > M0:
            raise RuntimeError("Gate constraint violated")
        if any(_finite(p, "affine parameters").abs().max() > MW for p in self.theta):
            raise RuntimeError("Network box constraint violated")
        if (_finite(self.coefficients(), "spline coefficients") < 0).any():
            raise RuntimeError("Negative spline coefficient")


@torch.no_grad()
def _keep(v, k):
    # Stable descending order breaks magnitude ties by lower column index.
    indices = torch.argsort(_finite(v, "threshold input").abs(), descending=True, stable=True)[:k]
    result = torch.zeros_like(v, dtype=torch.bool)
    result[indices] = v[indices] != 0
    return result


def _indices(mask):
    return torch.nonzero(mask).flatten().tolist()


class FitResult:
    """An uncentered PH pair. Apply any evaluation centering to both components."""

    def __init__(self, model, basis, trace, loss):
        self._model = model.eval()
        self._basis = basis
        self.support = _indices(model.w != 0)
        self.trace = trace
        self.loss = loss

    @torch.no_grad()
    def effect(self, X):
        x = _matrix(X, self._model.w.numel())
        return _finite(self._model(x), "predicted effect").numpy()

    @torch.no_grad()
    def baseline(self, t):
        """Cumulative baseline hazard at finite nonnegative times."""
        t = np.asarray(t, dtype=np.float64)
        if t.ndim != 1 or not np.isfinite(t).all() or (t < 0).any():
            raise ValueError("t must be a finite nonnegative vector")
        design = self._basis.integral(np.zeros_like(t), t)
        return _finite(design @ self._model.coefficients(), "predicted baseline").numpy()

    @torch.no_grad()
    def nll(self, X, L, R):
        """Ordinary mean validation negative log likelihood on all supplied rows."""
        x = _matrix(X, self._model.w.numel())
        cells = _Cells(self._basis, *_endpoints(L, R, len(x)))
        terms = cells.loss(self._model(x), self._model.coefficients(), 0.0)
        return _finite(terms.mean(), "validation NLL").item()


def fit(X, L, R, weights, s, alpha, seed, *, lr=0.005, rounds=3, steps=500,
        polish=500, horizon=None):
    """Fit one training-only candidate. All index lists are zero-based.

    X has shape (n,p). L, R and weights have shape (n,). The common finite
    horizon can be preset by design. Otherwise use the largest finite training
    endpoint. The reported loss excludes both penalties and divides by n.
    """
    x = _matrix(X)
    n, p = x.shape
    L, R = _endpoints(L, R, n)
    weights = np.asarray(weights, dtype=np.float64)
    if (weights.shape != (n,) or not np.isfinite(weights).all()
            or (weights < 0).any() or not (weights > 0).any()):
        raise ValueError("Use one finite nonnegative weight per row and positive total weight")
    controls = (s, seed, rounds, steps, polish)
    if not all(isinstance(v, Integral) and not isinstance(v, bool) for v in controls):
        raise ValueError("s, seed, rounds, steps and polish must be integers")
    s, seed, rounds, steps, polish = map(int, controls)
    if not (1 <= s <= p and 0 <= seed < 2**64 and rounds >= 1 and steps >= 1 and polish >= 0):
        raise ValueError("Invalid gate budget, seed or iteration count")
    alpha, lr = float(alpha), float(lr)
    if not (0 <= alpha < math.inf and 0 < lr < math.inf):
        raise ValueError("Require finite alpha >= 0 and finite lr > 0")

    largest = float(np.maximum(L, np.where(np.isfinite(R), R, 0.0)).max())
    horizon = largest if horizon is None else float(horizon)
    if not (0 < horizon < math.inf and horizon >= largest):
        raise ValueError("horizon must be positive, finite and cover all finite training endpoints")
    basis = _Basis(n, horizon)
    positive = weights > 0
    cells = _Cells(basis, L[positive], R[positive])
    x = x[torch.from_numpy(positive)]
    omega = torch.tensor(weights[positive], dtype=DTYPE)
    model = _Model(p, basis.k, seed)

    def objective():
        terms = cells.loss(model(x), model.coefficients(), alpha)
        risk = torch.dot(omega, terms) / n
        # Minimize -J. Its gate gradient has the same magnitude ordering as grad J.
        return _finite(risk + model.penalty(), "penalized training loss"), risk

    def optimize(optimizer, active, count):
        for _ in range(count):
            optimizer.zero_grad(set_to_none=True)
            objective()[0].backward()
            if model.w.requires_grad:
                model.w.grad.masked_fill_(~active, 0)
            for param in model.parameters():
                if param.requires_grad:
                    _finite(param.grad, "parameter gradient")
            optimizer.step()
            model.project(active)
        model.check(active)

    with torch.no_grad():
        initial = -objective()[0].item()
    trace = {
        "config": {
            "n": n, "p": p, "s": s, "alpha": alpha, "seed": seed,
            "rounds": rounds, "steps": steps, "polish": polish, "lr": lr,
            "adam_lr": ADAM_LR, "hidden_lr": lr/10, "M0": M0, "MW": MW, "lambda1": LAMBDA1,
            "lambda2": LAMBDA2, "hidden": [WIDTH, WIDTH], "horizon": horizon,
            "interior_knots": basis.k - 3, "positive_weight_rows": len(omega),
            "optimizer": "full_batch_SGD", "refit": "fixed_gate_Adam",
            "spline_left": 0.0, "tail": "constant_endpoint_hazard",
        },
        "initial_objective": initial,
        "rounds": [],
    }
    previous = None
    for i in range(1, rounds + 1):
        gradient, = torch.autograd.grad(objective()[0], model.w)
        screened = _keep(gradient, 2 * s)
        candidates = screened | (model.w != 0)
        groups = [{"params": [model.raw_c, model.w, *model.theta[4:]]},
                  {"params": list(model.theta[:4]), "lr": lr/10}]
        optimize(torch.optim.SGD(groups, lr=lr), candidates, steps)

        with torch.no_grad():
            restricted = -objective()[0].item()
            candidate_index = _indices(candidates)
            restricted_gates = model.w[candidates].tolist()
            selected = _keep(model.w, s)
            model.w.masked_fill_(~selected, 0)
            model.check(selected)
            if not torch.equal(model.w != 0, selected) or (selected & ~candidates).any():
                raise RuntimeError("Pruned support is inconsistent with the restricted fit")
            pruned = -objective()[0].item()
        trace["rounds"].append({
            "round": i, "gradient_support": _indices(screened),
            "candidates": candidate_index, "restricted_gates": restricted_gates,
            "support": _indices(selected), "retained_gates": model.w.detach()[selected].tolist(),
            "restricted_objective": restricted, "pruned_objective": pruned,
        })
        if previous is not None and torch.equal(previous, selected):
            trace["stop"] = "unchanged_support"
            break
        if i == rounds:
            trace["stop"] = "round_limit"
            break
        previous = selected

    # Preserve the last pruned gates exactly. Update the spline and all affine
    # parameters, including the second hidden layer, under the same criterion.
    gates = model.w.detach().clone()
    model.w.requires_grad_(False)
    if polish:
        optimizer = torch.optim.Adam([model.raw_c, *model.theta], lr=ADAM_LR)
        optimize(optimizer, selected, polish)
    with torch.no_grad():
        if not torch.equal(model.w, gates):
            raise RuntimeError("Polishing altered the selected gates")
        final, risk = objective()
        c = model.coefficients()
        increments = cells.increment @ c
        if (increments <= 0).any():
            raise FloatingPointError("Nonpositive fitted increment at a finite training cell")
        trace["polish"] = {
            "fixed_gates": True, "objective": -final.item(), "loss": risk.item(),
            "support": _indices(model.w != 0),
            "retained_gates": model.w[model.w != 0].tolist(),
        }
        trace["baseline"] = {
            "min_coefficient": c.min().item(), "max_coefficient": c.max().item(),
            "min_finite_increment": increments.min().item() if len(increments) else None,
            "tail_hazard": c[-1].item(),
            "at_horizon": _finite(
                basis.integral(np.array([0.]), np.array([horizon])) @ c, "baseline at horizon"
            ).item(),
        }
    return FitResult(model, basis, trace, risk.item())
