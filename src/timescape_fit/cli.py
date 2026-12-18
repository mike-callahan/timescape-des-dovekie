"""Command-line front end: fit both models and print comparison tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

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

FRAMES = {"hd": "zHD (peculiar-velocity corrected)", "cmb": "zCMB (no peculiar-velocity correction)"}
CHECK_ZMINS = (0.0, 0.033)
OFFSET_WIDTHS = (0.0, 0.01, 0.02, FREE_OFFSET_MAG)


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
        if args.command == "checks":
            _checks_tables(hd)
        else:
            _fit_table(hd, args.frames, args.zmin)
    return 0
