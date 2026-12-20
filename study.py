"""Revision simulations. Running without --run only lists the design.

One --run task fits one arm on one replication. It saves the planned candidates.
Full paths double as fixed-budget results when the same design is used.
No source data, historical fits or test-driven hyperparameter tuning are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
ARMS = ("full", "plain", "omega", "psi", "drop")
GRID = tuple(range(1, 11))
N, P, N_TEST = 300, 500, 2000
ERROR_RATE = .20
TGRID = np.linspace(0., 1., 201)
MASTER = 20261220
SETTINGS = dict(lr=.005, rounds=3, steps=500, polish=500)


def plan():
    # The Varying-s comparison and the fixed-s=5 ablation share these paths.
    for case in ("linear", "additive", "interaction"):
        for rate in (.2, .4):
            yield case, "weibull", rate, "clean", "full"
    for rate in (.2, .4):
        for scenario in ("clean", "row", "cell", "active", "visit"):
            for arm in ARMS:
                if (scenario, arm) != ("clean", "full"):
                    yield "interaction", "weibull", rate, scenario, arm
    # Paired sensitivity for Minor 16, paired with task 1.
    yield "linear", "quadratic", .2, "clean", "full"


def repetitions(design):
    return 50


def grid_for(design):
    case, _, rate, scenario, arm = design
    if (scenario, arm) == ("clean", "full"):
        return GRID
    return (5,)  # fixed-s mechanism comparison, no sparsity selection


def seeds(rep):
    # Reuse independent streams across paired settings, never across roles.
    return [int(s.generate_state(1)[0]) % 2147483646 + 1
            for s in np.random.SeedSequence([MASTER, rep]).spawn(4)]


def _mrcd_versions():
    from rpy2 import robjects as ro
    return dict(R=str(ro.r("R.version.string")[0]),
                rrcov=str(ro.r('as.character(packageVersion("rrcov"))')[0]))


def squared_distances(X, seed, *, metadata=None):
    """Fit on the current training X only. Do not infer the units of $mah."""
    from rpy2 import robjects as ro
    from rpy2.robjects import numpy2ri
    from rpy2.robjects.conversion import localconverter

    robust = ro.r("""function(x, seed) {
        set.seed(as.integer(seed))
        obj <- rrcov::CovMrcd(x, alpha=0.75, target="identity", maxcond=50)
        if (isS4(obj)) {
            loc <- as.numeric(rrcov::getCenter(obj))
            C <- as.matrix(rrcov::getCov(obj))
        } else {
            stopifnot(is.list(obj), all(c("center", "cov") %in% names(obj)))
            loc <- as.numeric(obj[["center"]])
            C <- as.matrix(obj[["cov"]])
        }
        stopifnot(length(loc)==ncol(x), nrow(C)==ncol(x), ncol(C)==ncol(x),
                  all(is.finite(loc)), all(is.finite(C)), isSymmetric(C))
        R <- chol(C)
        Z <- forwardsolve(t(R), t(sweep(x, 2, loc, "-")))
        rho <- if (isS4(obj)) obj@rho else obj[["rho"]]
        h <- if (isS4(obj)) obj@quan else obj[["quan"]]
        stopifnot(length(rho)==1L, length(h)==1L)
        c(colSums(Z^2), as.numeric(rho), as.numeric(h))
    }""")
    with localconverter(ro.default_converter + numpy2ri.converter):
        raw = np.asarray(robust(X, seed), dtype=float)
    values, rho, h = raw[:-2], float(raw[-2]), int(raw[-1])
    if not (0 <= rho <= 1 and 0 < h <= len(X)):
        raise ValueError("Invalid MRCD parameters")
    if metadata is not None:
        metadata.update(alpha=.75, target="identity", maxcond=50, rho=rho, h=h)
    if values.shape != (len(X),) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid squared MRCD distances")
    return values


def weights_and_mask(m, p, arm):
    """a0=2 and b0=p. No centering or z transform of the weights."""
    if m.ndim != 1 or not np.isfinite(m).all() or np.any(m < 0) or arm not in ARMS:
        raise ValueError("Invalid distances or unknown arm")
    keep = np.ones(len(m), dtype=bool)
    omega = np.ones(len(m))
    cutoff = None
    if arm in ("omega", "full"):
        omega = p / np.maximum(m, p)
    if arm == "drop":
        # Only Design D uses this fixed diagnostic. Design B uses dropcv.select.
        r = np.sqrt(m)
        center = np.median(r)
        mad = np.median(np.abs(r - center))
        if mad <= 0:
            raise ValueError("Missing dispersion for the deletion rule")
        cutoff = float(center + 3 * 1.4826 * mad)
        keep = r <= cutoff
    return omega, keep, cutoff


def selection(support, truth, p):
    selected, true = set(support), set(truth)
    if len(support) != len(selected) or not selected <= set(range(p)) or not 0 < len(true) < p:
        raise ValueError("Invalid support")
    tp, fp = len(selected & true), len(selected - true)
    return dict(size=len(selected), tp=tp, fp=fp, tpr=tp/len(true),
                fpr=fp/(p-len(true)), exact=int(selected == true))


def evaluate(fit_result, test, baseline, reference_x):
    from dgp import cumulative
    f = np.asarray(fit_result.effect(test["X"]), dtype=float)
    haz = np.asarray(fit_result.baseline(TGRID), dtype=float)
    actual = test["T"]
    if f.shape != actual.shape or haz.shape != TGRID.shape or not np.isfinite(f).all():
        raise ValueError("Invalid prediction shape or effect")
    if not np.isfinite(haz).all() or (haz < 0).any() or (np.diff(haz) < -1e-10).any():
        raise ValueError("Invalid cumulative baseline")
    # f -> f-c and Lambda -> Lambda exp(c) leave the PH distribution unchanged.
    # All three proposed effects have population mean zero. The centering
    # sample is independent of the test outcomes and never enters selection.
    c = float(np.mean(fit_result.effect(reference_x)))
    with np.errstate(over="raise", invalid="raise"):
        pred = np.exp(-np.outer(np.exp(f), haz))
        ref = actual[:, None] > TGRID
        ibs = trapezoid(np.mean((pred-ref)**2, axis=0), TGRID)/TGRID[-1]
        true_s = np.exp(-np.outer(np.exp(test["f"]), cumulative(TGRID, baseline)))
        expected = (pred-true_s)**2 + true_s*(1-true_s)
        ref_ibs = trapezoid(expected.mean(axis=0), TGRID)/TGRID[-1]
        endpoints = np.r_[test["L"], test["R"]]
        times = endpoints[np.isfinite(endpoints) & (endpoints > 0)]
        lam = np.exp(c)*fit_result.baseline(times) - cumulative(times, baseline)
        lam_rmse = np.sqrt(np.mean(lam**2))
    cases = actual <= .5
    n1, n0 = int(cases.sum()), int((~cases).sum())
    auc = None
    if n1 and n0:
        auc = float((rankdata(f)[cases].sum()-n1*(n1+1)/2)/(n1*n0))
    return dict(auc_t05=auc, events_t05=n1, ibs=float(ibs), expected_ibs=float(ref_ibs), shift=c,
                f_rmse=float(np.sqrt(np.mean((f - test["f"] - c)**2))),
                lambda_rmse=float(lam_rmse))


def winner(path):
    if set(path) != set(GRID) or not all(np.isfinite(path[k]["bic"]) for k in GRID):
        raise ValueError("A complete finite candidate grid is required")
    return min(GRID, key=lambda k: (path[k]["bic"], k))


def protocol_id():
    h = hashlib.sha256()
    for name in ("study.py", "fit.py", "dgp.py"):
        h.update((ROOT / name).read_bytes())
    return h.hexdigest()


def execute(record):
    from dgp import calibrate, generate, _covariates
    from fit import fit
    import torch
    import scipy
    import sys
    record["versions"] = dict(python=sys.version.split()[0], numpy=np.__version__,
                              scipy=scipy.__version__, torch=str(torch.__version__))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    case, baseline, target, scenario, arm = record["design"]
    train_seed, test_seed, mrcd_seed, fit_seed = record["seeds"]
    scale = calibrate(case, baseline, target, seed=MASTER)
    sample = generate(case, baseline, scenario, train_seed, N, P, scale, rate=ERROR_RATE)
    X, left, right = (sample[k] for k in ("X", "L", "R"))
    record.update(scale=scale, realized_right=float(np.isinf(right).mean()),
                  affected=int(sample["affected"].sum()))
    uses_mrcd = arm in ("omega", "full", "drop")
    info = {}
    m = squared_distances(X, mrcd_seed, metadata=info) if uses_mrcd else np.zeros(N)
    if uses_mrcd:
        record["versions"].update(_mrcd_versions())
        record["mrcd_config"] = info
    if arm == "drop":
        import dropcv
        record["drop_code"] = hashlib.sha256((ROOT / "dropcv.py").read_bytes()).hexdigest()
        try:
            multiple, record["drop_cv"] = dropcv.select(X, left, right, fit_seed, mrcd_seed, scale)
        except dropcv.DropCVError as err:
            record["drop_cv"] = err.details
            raise
        threshold = None if np.isposinf(multiple) else float(multiple * P)
        omega = np.ones(N)
        keep = m <= multiple * P
    else:
        omega, keep, threshold = weights_and_mask(m, P, arm)
    n = int(keep.sum())
    alpha = .1 if arm in ("psi", "full") else 0.
    # Fix knots' boundary for the paired arms using training endpoints only.
    horizon = float(max(TGRID[-1], 3.3*scale, left.max(), right[np.isfinite(right)].max(initial=0.)))
    record.update(n_fit=n, alpha=alpha, horizon=horizon, threshold=threshold,
                  cutoff_scale="squared_distance", mrcd_squared=m.tolist() if uses_mrcd else None, weights=omega.tolist(),
                  removed=np.flatnonzero(~keep).tolist(),
                  affected_removed=int((sample["affected"] & ~keep).sum()))
    path, fits = {}, {}
    record["path"] = path
    grid = grid_for(record["design"])
    for s in grid:
        path[s] = dict(status="started")
        try:
            obj = fit(X[keep], left[keep], right[keep], omega[keep], s, alpha,
                      fit_seed, horizon=horizon, **SETTINGS)
            bic = 2*n*obj.loss + s*np.log(n)
            if not np.isfinite(bic) or len(obj.support) > s:
                raise ValueError("Invalid fit")
            fits[s] = obj
            path[s] = dict(status="ok", loss=float(obj.loss), bic=float(bic),
                           support=list(map(int, obj.support)), trace=obj.trace)
        except Exception as error:
            path[s] = dict(status="failed", error=repr(error))
    complete = len(fits) == len(grid)
    picked = winner(path) if complete and grid == GRID else None
    ties = [s for s in grid if path[s]["bic"] == path[picked]["bic"]] if picked else []
    record.update(s_hat=picked, ties=ties)
    # Test data and ground truth enter only after the *entire* path is locked.
    test = generate(case, baseline, "clean", test_seed, N_TEST, P, scale)
    ref_key = [MASTER, record["rep"], 667]
    reference_x = _covariates(np.random.default_rng(ref_key), 10_000, P)
    record.update(s_true=len(test["active"]), truth=test["active"].tolist(), reference_seed=ref_key)
    for s, candidate in fits.items():
        path[s]["selection"] = selection(path[s]["support"], test["active"], P)
        try:
            metrics = evaluate(candidate, test, baseline, reference_x)
            if not all(v is None or np.isfinite(v) for v in metrics.values()):
                raise FloatingPointError("Nonfinite prediction metric")
            path[s]["prediction"] = metrics
        except Exception as error:
            # A failure on held-out data cannot retroactively select a different s.
            path[s]["prediction_error"] = repr(error)
            path[s]["prediction"] = dict(events_t05=int((test["T"] <= .5).sum()),
                                         auc_t05=None, ibs=None, expected_ibs=None, f_rmse=None, lambda_rmse=None)
    if not complete:
        raise RuntimeError("Incomplete grid. No BIC result. Retain a valid fixed-5 evaluation separately.")
    record["status"] = "ok"


def run_one(task, rep):
    if not 1 <= task <= len(list(plan())):
        raise ValueError('Invalid task number')
    config = list(plan())[task-1]
    if not 1 <= rep <= repetitions(config):
        raise ValueError("Replication outside the planned range")
    target = ROOT / "results" / f"task{task:02d}_rep{rep:03d}.json"
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    record = dict(task=task, design=config, rep=rep, seeds=seeds(rep), master=MASTER,
                  grid=grid_for(config), n=N, p=P, n_test=N_TEST, settings=SETTINGS,
                  protocol=protocol_id(), status="failed")
    try:
        execute(record)
    except Exception as error:
        record["error"] = repr(error)
    content = json.dumps(record, ensure_ascii=False, allow_nan=False)
    with target.open("x", encoding="utf-8") as stream:
        stream.write(content + "\n")
    print(target, record["status"])
    if record["status"] != "ok":
        raise SystemExit(record["error"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", action="store_true", help="Run only one explicitly named task and replication")
    cli.add_argument("--task", type=int, choices=range(1, len(list(plan()))+1))
    cli.add_argument("--rep", type=int)
    opt = cli.parse_args()
    if opt.run:
        if opt.task is None or opt.rep is None or not 1 <= opt.rep <= 50:
            cli.error("Provide a task and a replication between 1 and 50.")
        run_one(opt.task, opt.rep)
    else:
        for i, spec in enumerate(plan(), 1):
            print(i, *spec, repetitions(spec), "reps, candidates", grid_for(spec))
        total = sum(repetitions(d)*len(grid_for(d)) for d in plan())
        print(f"{total} fits including the paired baseline, excluding inner validation fits. No training started.")
