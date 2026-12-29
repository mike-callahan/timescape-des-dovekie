"""Command-line front end: fit both models and print comparison tables."""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
from scipy import stats

from .calibration import TRUTHS, calibrate
from .checks import (
    FREE_OFFSET_MAG,
    LOW_Z_SPLIT,
    delta_chi2,
    fit_lowz_offset,
    lowz_offset_sd,
    with_average_frame_shift,
    with_lowz_offset,
)
from .cosmology import timescape_f_v0
from .data import (
    HubbleDiagram,
    load_chain_omega_m,
    load_dovekie,
    load_sn5yr_2024,
    load_unite,
)
from .fit import FitResult, Likelihood, fit_model
from .other_models import PAPER_HALF_DELTA_AIC, ModelFit, fit_all_models

FRAMES = {"hd": "zHD (peculiar-velocity corrected)", "cmb": "zCMB (no peculiar-velocity correction)"}
CHECK_ZMINS = (0.0, 0.033)
OFFSET_WIDTHS = (0.0, 0.01, 0.02, FREE_OFFSET_MAG)
CALIBRATION_ZMINS = (0.0, 0.01, 0.021, 0.0233, 0.025, 0.028, 0.03, 0.033, 0.036, 0.04, 0.045, 0.05, 0.06, 0.075, 0.1)
"""Every cut tried in this repository's results, so the look-elsewhere correction covers them all."""
TRUTH_LABELS = {
    ("LCDM", "hd"): "LCDM true (zHD)",
    ("timescape", "hd"): "timescape true (zHD)",
    ("timescape", "cmb"): "timescape true (zCMB)",
}


def _add_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sn5yr-2024", type=Path, help="DES-SN5YR checkout at the 2024 release")
    parser.add_argument("--dovekie", type=Path, help="DES-SN5YR checkout at the DES-Dovekie release")
    parser.add_argument("--unite", type=Path, help="checkout of the Unite release (RyanCamo/Unite)")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="timescape_fit",
        description="Compare flat LCDM and timescape fits to public supernova distances.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fit = sub.add_parser("fit", help="fit both models to one or more supernova samples")
    _add_dataset_arguments(fit)
    fit.add_argument(
        "--zmin", type=float, nargs="+", default=[0.0, 0.033, 0.075, 0.1],
        help="minimum redshift cuts to run (default: %(default)s)",
    )
    fit.add_argument(
        "--frames", nargs="+", choices=sorted(FRAMES), default=["hd", "cmb"],
        help="redshift used in the cosmological model (default: %(default)s)",
    )

    checks = sub.add_parser(
        "checks", help="test how much the comparison depends on the nearby supernovae"
    )
    _add_dataset_arguments(checks)

    calib = sub.add_parser("calibrate", help="calibrate Delta chi^2 with simulated datasets")
    _add_dataset_arguments(calib)
    calib.add_argument(
        "--zmin", type=float, nargs="+", default=list(CALIBRATION_ZMINS),
        help="minimum redshift cuts, each fitted in both redshift frames (default: %(default)s)",
    )
    calib.add_argument(
        "--datasets", type=int, default=4000,
        help="simulated datasets per assumed true model (default: %(default)s)",
    )
    calib.add_argument("--seed", type=int, default=20261218, help="random seed (default: %(default)s)")

    models = sub.add_parser(
        "models", help="fit the other models of Camilleri et al. 2024 and compare them with flat LCDM"
    )
    _add_dataset_arguments(models)
    models.add_argument(
        "--zmin", type=float, nargs="+", default=[0.0, 0.033, 0.075, 0.1],
        help="minimum redshift cuts to run (default: %(default)s)",
    )
    models.add_argument(
        "--frames", nargs="+", choices=sorted(FRAMES), default=["hd", "cmb"],
        help="redshift used in the cosmological model (default: %(default)s)",
    )
    models.add_argument(
        "--workers", type=int, default=1,
        help="processes, one per cut and frame; with more than 1, set OMP_NUM_THREADS=1 (default: %(default)s)",
    )

    chain = sub.add_parser("chain", help="summarize Omega_m from DES or Unite cosmosis chain files")
    chain.add_argument("files", type=Path, nargs="+")
    return parser


def _interval(r: FitResult) -> str:
    return f"{r.omega_m:.3f} [{r.omega_m_lo:.3f}, {r.omega_m_hi:.3f}]"


def _f_v0_interval(r: FitResult) -> str:
    # f_v0 decreases as Omega_M increases, so the interval ends swap.
    best, lo, hi = (timescape_f_v0(x) for x in (r.omega_m, r.omega_m_hi, r.omega_m_lo))
    return f"{best:.3f} [{lo:.3f}, {hi:.3f}]"


def _fit_table(hd: HubbleDiagram, frames: list[str], zmins: list[float]) -> None:
    print(f"\n## {hd.name}: {len(hd)} supernovae")
    print("Best fits with the Delta chi^2 = 1 range; dchi2 = timescape - LCDM; lnB > 0 favours timescape.\n")
    header = (
        f"{'redshift':8} {'z_min':>6} {'N':>5}  {'LCDM Omega_m':22} {'(mean +- sd)':14} {'chi2':>8}  "
        f"{'timescape f_v0':22} {'Omega_M':>7} {'chi2':>8}  {'dchi2':>6} {'lnB':>6}"
    )
    print(header)
    print("-" * len(header))
    for frame in frames:
        for zmin in zmins:
            like = Likelihood(hd.select(hd.redshift(frame) > zmin), frame)
            lcdm, ts = fit_model(like, "LCDM"), fit_model(like, "timescape")
            print(
                f"{frame:8} {zmin:>6g} {len(like):5d}  {_interval(lcdm):22} "
                f"{lcdm.omega_m_mean:.3f} +- {lcdm.omega_m_std:.3f}  {lcdm.chi2_min:8.2f}  "
                f"{_f_v0_interval(ts):22} {ts.omega_m:7.3f} {ts.chi2_min:8.2f}  "
                f"{ts.chi2_min - lcdm.chi2_min:6.2f} {ts.ln_evidence - lcdm.ln_evidence:6.2f}"
            )
    print("\nRedshift used in the model: " + "; ".join(f"{k} = {v}" for k, v in FRAMES.items() if k in frames))


def _checks_tables(hd: HubbleDiagram) -> None:
    print(f"\n## {hd.name}: {len(hd)} supernovae")
    print("Delta chi^2 = timescape - LCDM; negative favours timescape.\n")
    print("Average-shift test: 'hd+avg' fits zHD data moved by only the bin-averaged")
    print("effect of dropping the peculiar-velocity corrections (see checks.py).")
    print(f"{'z_min':>6}  {'hd':>7} {'cmb':>7} {'hd+avg':>7}")
    shifted = with_average_frame_shift(hd)
    for zmin in CHECK_ZMINS:
        values = (delta_chi2(hd, "hd", zmin), delta_chi2(hd, "cmb", zmin), delta_chi2(shifted, "hd", zmin))
        print(f"{zmin:>6g}  " + " ".join(f"{v:7.2f}" for v in values))
    print("\nNearby-offset allowance: supernovae below z = 0.1 may shift together by a")
    print(f"Gaussian of width sigma mag ('free' = {FREE_OFFSET_MAG:g} mag).")
    print(f"{'frame':5} {'z_min':>6}  " + " ".join(f"{('free' if s == FREE_OFFSET_MAG else f'{s:g}'):>7}" for s in OFFSET_WIDTHS))
    for frame in FRAMES:
        for zmin in CHECK_ZMINS:
            values = [delta_chi2(with_lowz_offset(hd, frame, s), frame, zmin) for s in OFFSET_WIDTHS]
            print(f"{frame:5} {zmin:>6g}  " + " ".join(f"{v:7.2f}" for v in values))

    print(f"\nFree nearby offset: the supernovae below z = {LOW_Z_SPLIT:g} get their own fitted magnitude")
    print("offset. drop = best chi2 without it minus best chi2 with it (one extra parameter);")
    print("offset = data minus model for those supernovae, relative to the distant ones, in mag")
    print("(positive: fainter than the model predicts).")
    print(f"{'frame':5} {'z_min':>6}  {'LCDM drop':>9} {'offset':>7}  {'timescape drop':>14} {'offset':>7}")
    for frame in FRAMES:
        for zmin in CHECK_ZMINS:
            lcdm, ts = (fit_lowz_offset(hd, frame, zmin, model) for model in ("LCDM", "timescape"))
            print(
                f"{frame:5} {zmin:>6g}  {lcdm.chi2_drop:9.2f} {lcdm.offset:+7.4f}  "
                f"{ts.chi2_drop:14.2f} {ts.offset:+7.4f}"
            )

    print(f"\nThe covariance's own allowance for a common offset of the z < {LOW_Z_SPLIT:g} supernovae")
    print("(1 sigma, mag, at fixed cosmology, zHD): with the full covariance, with the")
    print("statistical errors alone, and the systematic part as an equivalent common-offset")
    print("width, sqrt(full^2 - statistical^2).")
    print(f"{'z_min':>6}  {'full':>7} {'stat':>7} {'syst':>7}")
    for zmin in CHECK_ZMINS:
        full, stat = lowz_offset_sd(hd, "hd", zmin), lowz_offset_sd(hd, "hd", zmin, statistical_only=True)
        print(f"{zmin:>6g}  {full:7.4f} {stat:7.4f} {np.sqrt(max(full**2 - stat**2, 0.0)):7.4f}")


def _model_metric_table(rows: dict[tuple[str, float], list[ModelFit]], frame: str, zmins: list[float],
                        title: str, metric: Callable[[ModelFit, ModelFit], float]) -> None:
    """One row per model, one column per cut: metric(fit, flat LCDM fit, N) with * where a fit is on a bound."""
    print(f"\n{title}, {FRAMES[frame]}:")
    names = [f.model for f in rows[(frame, zmins[0])] if f.model != "Flat-LCDM"]
    print(f"{'model':16} {'k':>2} " + "".join(f"{format(z, 'g'):>8}" for z in zmins))
    print(f"{'(N supernovae)':19} " + "".join(f"{rows[(frame, z)][0].n_used:>8}" for z in zmins))
    for name in names:
        cells = []
        for z in zmins:
            fits = {f.model: f for f in rows[(frame, z)]}
            fit = fits[name]
            cells.append(f"{metric(fit, fits['Flat-LCDM']):>+7.1f}{'*' if fit.at_bound else ' '}")
        print(f"{name:16} {fits[name].k:>2} " + "".join(cells))


def _models_tables(hd: HubbleDiagram, frames: list[str], zmins: list[float], workers: int,
                   compare_with_paper: bool) -> None:
    print(f"\n## {hd.name}: {len(hd)} supernovae")
    print("Everything relative to flat LCDM on the same supernovae; negative favours the model.")
    print("k = cosmological parameters; AIC adds 2 per parameter, BIC ln(N) per parameter.")
    print("* = the best fit lies on one of this repository's parameter bounds (the paper's priors are not published).")
    tasks = [(frame, zmin) for frame in frames for zmin in zmins]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(fit_all_models, repeat(hd), *zip(*tasks))
        rows = dict(zip(tasks, results))

    if compare_with_paper and ("hd", 0.0) in rows:
        fits = {f.model: f for f in rows[("hd", 0.0)]}
        print("\nCheck against Camilleri et al. 2024, Table 6 (DES-SN5YR alone; zHD, no cut): 1/2 Delta AIC")
        print(f"{'model':16} {'here':>7} {'paper':>7} {'diff':>7}")
        for name, paper in PAPER_HALF_DELTA_AIC.items():
            fit, base = fits[name], fits["Flat-LCDM"]
            half = 0.5 * (fit.chi2 - base.chi2 + 2 * (fit.k - base.k))
            print(f"{name:16} {half:>+7.2f} {paper:>+7.1f} {half - paper:>+7.2f}{'  *' if fit.at_bound else ''}")

    for frame in frames:
        _model_metric_table(rows, frame, zmins, "Delta chi^2", lambda f, b: f.chi2 - b.chi2)
        _model_metric_table(rows, frame, zmins, "Delta AIC", lambda f, b: f.chi2 - b.chi2 + 2 * (f.k - b.k))
        _model_metric_table(
            rows, frame, zmins, "Delta BIC", lambda f, b: f.chi2 - b.chi2 + (f.k - b.k) * math.log(f.n_used)
        )
        for zmin in (min(zmins), max(zmins)):
            print(f"\nBest fits, {FRAMES[frame]}, z > {zmin:g}:")
            for fit in rows[(frame, zmin)]:
                params = ", ".join(f"{k} {v:.3g}" for k, v in fit.params.items())
                bound = f"  [on bound: {', '.join(fit.at_bound)}]" if fit.at_bound else ""
                print(f"  {fit.model:16} {params}{bound}")


def _sigma(p: float) -> str:
    """One-sided Gaussian equivalent of a p-value."""
    return f"{stats.norm.isf(p):.1f} sigma" if p > 0 else "beyond every simulation"


def _calibration_tables(hd: HubbleDiagram, zmins: list[float], n_datasets: int, seed: int) -> None:
    cal = calibrate(hd, zmins, n_datasets, seed)
    truths = ", ".join(
        f"{TRUTH_LABELS[t]} at "
        + (f"Omega_m = {om:.3f}" if t[0] == "LCDM" else f"f_v0 = {timescape_f_v0(om):.3f}")
        for t, om in cal.truth_omega_m.items()
    )
    print(f"\n## {hd.name}: {len(hd)} supernovae, {n_datasets} simulated datasets per assumed true model")
    print(f"Assumed true models, each at its best fit to all supernovae: {truths}.")
    print("dchi2 = timescape - LCDM. Under each assumed true model: the mean and sd of the")
    print("simulated dchi2, and p = the fraction of simulations at least as far from that model")
    print("as the observation (LCDM true: dchi2 at or below it; timescape true: at or above it).\n")
    header = f"{'redshift':8} {'z_min':>6} {'N':>5} {'dchi2':>7}  " + "  ".join(
        f"{TRUTH_LABELS[t] + ': mean   sd       p':>38}" for t in TRUTHS
    )
    print(header)
    print("-" * len(header))
    p_values = {t: cal.p_values(t) for t in TRUTHS}
    for i, (frame, zmin) in enumerate(cal.rows):
        cells = []
        for t in TRUTHS:
            sims = cal.simulated[t][i]
            cells.append(f"{sims.mean():+7.2f} {sims.std():5.2f} {p_values[t][i]:7.4f}")
        print(f"{frame:8} {zmin:>6g} {cal.sizes[i]:5d} {cal.observed[i]:+7.2f}  " + "  ".join(f"{c:>38}" for c in cells))

    print(f"\nLook-elsewhere: for each assumed true model, the row furthest from it, and how often")
    print(f"a simulated dataset has some row at least that far among all {len(cal.rows)} rows.")
    print("sigma is the one-sided Gaussian equivalent of p.")
    for t in TRUTHS:
        i, p_global = cal.look_elsewhere(t)
        frame, zmin = cal.rows[i]
        p_local = p_values[t][i]
        print(
            f"{TRUTH_LABELS[t]:22} furthest row {frame} z_min {zmin:g}: p = {p_local:.4f} ({_sigma(p_local)}); "
            f"any row: p = {p_global:.4f} ({_sigma(p_global)})"
        )

    if 0.0 in zmins:
        i_hd, i_cmb = cal.rows.index(("hd", 0.0)), cal.rows.index(("cmb", 0.0))
        shifts = {t: cal.simulated[t][i_cmb] - cal.simulated[t][i_hd] for t in TRUTHS}
        print("\nDropping the peculiar-velocity corrections, all supernovae (dchi2 with zCMB minus with zHD):")
        print(
            f"observed {cal.observed[i_cmb] - cal.observed[i_hd]:+.2f}; simulated, "
            + ", ".join(f"{TRUTH_LABELS[t]} {s.mean():+.2f} +- {s.std():.2f}" for t, s in shifts.items())
        )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "chain":
        for path in args.files:
            samples, weights = load_chain_omega_m(path)
            mean = np.average(samples, weights=weights)
            std = np.sqrt(np.average((samples - mean) ** 2, weights=weights))
            print(f"{path.name}: Omega_m = {mean:.4f} +- {std:.4f} ({samples.size} samples)")
        return 0

    datasets = []
    if args.sn5yr_2024:
        datasets.append(load_sn5yr_2024(args.sn5yr_2024))
    if args.dovekie:
        datasets.append(load_dovekie(args.dovekie))
    if args.unite:
        datasets.append(load_unite(args.unite))
    if not datasets:
        parser.error("give at least one of --sn5yr-2024, --dovekie or --unite")
    for hd in datasets:
        if args.command == "models":
            _models_tables(hd, args.frames, args.zmin, args.workers, compare_with_paper=hd.name == "DES-SN5YR (2024)")
        elif args.command == "checks":
            _checks_tables(hd)
        elif args.command == "calibrate":
            _calibration_tables(hd, args.zmin, args.datasets, args.seed)
        else:
            _fit_table(hd, args.frames, args.zmin)
    return 0
