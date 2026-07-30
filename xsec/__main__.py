"""Command-line interface for combined excitation and ionization calculations."""

import argparse
import sys

import numpy as np


def _rate_temperatures(value):
    try:
        temperatures = np.array([float(item) for item in value.split(",")])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "--rate must be a comma-separated list of temperatures in eV"
        ) from exc
    if temperatures.size == 0 or not np.all(np.isfinite(temperatures)):
        raise argparse.ArgumentTypeError("--rate temperatures must be finite")
    if np.any(temperatures <= 0.0):
        raise argparse.ArgumentTypeError("--rate temperatures must be positive")
    return temperatures


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m xsec",
        description="ab initio electron-impact excitation + ionization cross sections",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "molecule",
        help="registry label (H2O, CO, CO2, CH4, NO, NO2, N2O, NH3, Xe) "
        "or any SMILES string",
    )
    parser.add_argument(
        "--process",
        default="both",
        choices=["both", "excitation", "ionization"],
        help="which cross sections to compute (default: both)",
    )
    parser.add_argument(
        "--level",
        default="hybrid",
        choices=["beb", "bed", "gos-bed", "hybrid"],
        help="ionization model level (default: hybrid, auto-selects)",
    )
    parser.add_argument(
        "--tmin", type=float, default=5.0, help="grid floor, eV (default 5)"
    )
    parser.add_argument(
        "--tmax", type=float, default=1000.0, help="grid ceiling, eV (default 1000)"
    )
    parser.add_argument(
        "--npts", type=int, default=200, help="log-spaced grid points (default 200)"
    )
    parser.add_argument(
        "--rate",
        type=_rate_temperatures,
        default=None,
        help="comma list of Te (eV) for Maxwellian rate coefficients k(Te)",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="output label (default: registry label or sanitized SMILES)",
    )
    parser.add_argument(
        "--out", default="results", help="output directory (default: results)"
    )
    parser.add_argument(
        "--verbose", action="store_true", help="solver progress logging"
    )
    args = parser.parse_args(argv)

    if not np.isfinite(args.tmin) or args.tmin <= 0.0:
        parser.error("--tmin must be a finite, positive energy")
    if not np.isfinite(args.tmax) or args.tmax <= args.tmin:
        parser.error("--tmax must be finite and greater than --tmin")
    if args.npts < 2:
        parser.error("--npts must be at least 2")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        import rdkit, pyscf  # noqa: F401
    except ImportError as exc:
        sys.exit(
            f"missing dependency: {exc.name}. Activate your venv "
            "and/or pip install rdkit pyscf."
        )

    from xsec import CrossSectionPipeline

    grid = np.geomspace(args.tmin, args.tmax, args.npts)
    pipeline = CrossSectionPipeline.from_input(
        args.molecule,
        grid,
        processes=args.process,
        level=args.level,
        verbose=args.verbose,
    )
    result = pipeline.run()

    if args.name:
        import dataclasses

        result.species = dataclasses.replace(result.species, label=args.name)

    print(result.summary())
    if args.rate is not None:
        if args.tmax < 10 * args.rate.max():
            print(
                f"  (warning: --tmax {args.tmax:.0f} eV < 10*max(Te); raise it for an "
                "accurate high-Te rate)"
            )
        for process, rates in result.rates(args.rate).items():
            print(f"  {process} Maxwellian rate k(Te) [m^3/s]:")
            for temperature, rate in zip(args.rate, np.atleast_1d(rates)):
                print(f"    Te = {temperature:6.2f} eV   k = {rate:.4e}")

    print(f"  wrote {result.save_csv(args.out)}")
    print(f"  wrote {result.plot(args.out)}")


if __name__ == "__main__":
    main()
