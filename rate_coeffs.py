#!/usr/bin/env python3
"""Quasi-Monte Carlo rate coefficients from tabulated cross sections."""

import argparse
import logging
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.stats.qmc as qmc

logger = logging.getLogger(__name__)

VERSION = "0.2.0"
Q_E = 1.602176634e-19  # J/eV
M_E = 9.10938356e-31  # kg
A2_TO_M2 = 1e-20


@lru_cache(maxsize=None)
def _speed_samples(num_samples, seed):
    distribution = qmc.MultivariateNormalQMC(
        np.zeros(3),
        np.eye(3),
        rng=seed,
    )
    velocity = distribution.random(num_samples)
    speed_squared = np.sum(velocity**2, axis=1)
    return speed_squared, np.sqrt(speed_squared)


def compute_rate_coefficients(
    temperatures_eV,
    energy_eV,
    sigma_m2,
    num_samples=8192,
    seed=0,
):
    """Average ``sigma(v) * v`` over a 3D Maxwellian using QMC samples."""
    temperatures_eV = np.asarray(temperatures_eV, float)
    energy_eV = np.asarray(energy_eV, float)
    sigma_m2 = np.asarray(sigma_m2, float)

    thermal_speed_scale = np.sqrt(Q_E / M_E)
    rates = np.zeros(temperatures_eV.size)

    speed_squared, speed = _speed_samples(num_samples, seed)

    for index, temperature in enumerate(temperatures_eV):
        sampled_energy = 0.5 * speed_squared * temperature
        sampled_speed = speed * thermal_speed_scale * np.sqrt(temperature)
        sampled_sigma = np.interp(
            sampled_energy,
            energy_eV,
            sigma_m2,
            left=0.0,
        )
        rates[index] = np.mean(sampled_sigma * sampled_speed)
    return rates


def maxwell_rate(E_eV, sigma_A2, Te_eV, num_samples=131072):
    """Project adapter using a reproducible, higher-resolution QMC sample."""
    energy = np.asarray(E_eV, float)
    sigma = np.asarray(sigma_A2, float)
    temperatures = np.atleast_1d(np.asarray(Te_eV, float))

    if energy.ndim != 1 or energy.size < 2:
        raise ValueError("E_eV must be a one-dimensional grid with at least two points")
    if sigma.shape != energy.shape:
        raise ValueError("sigma_A2 must be one-dimensional and match E_eV")
    if temperatures.ndim != 1 or temperatures.size == 0:
        raise ValueError("Te_eV must be a scalar or non-empty one-dimensional array")
    if not np.all(np.isfinite(energy)) or np.any(energy < 0.0):
        raise ValueError("E_eV must contain only finite, non-negative values")
    if np.any(np.diff(energy) <= 0.0):
        raise ValueError("E_eV must be strictly increasing")
    if not np.all(np.isfinite(sigma)) or np.any(sigma < 0.0):
        raise ValueError("sigma_A2 must contain only finite, non-negative values")
    if not np.all(np.isfinite(temperatures)) or np.any(temperatures <= 0.0):
        raise ValueError("Te_eV must contain only finite, positive values")

    return compute_rate_coefficients(
        temperatures,
        energy,
        sigma * A2_TO_M2,
        num_samples=num_samples,
    )


def process_one_file(file, output_file, args):
    """Read one cross-section table and write its rate table."""
    logger.info("Reading cross section data from %s...", file)
    delimiter = "\t" if args.delimiter == "tab" else args.delimiter
    data = np.loadtxt(file, delimiter=delimiter, skiprows=args.skipheader)
    energy = data[:, 0]
    cross_section = data[:, 1] * args.cross_section_scale

    max_energy = np.max(energy) if args.max_energy is None else args.max_energy
    mean_energy_eV = np.linspace(
        0,
        max_energy,
        math.ceil(max_energy + 1),
        dtype=int,
    )
    temperature_eV = 2 / 3 * mean_energy_eV
    rates = compute_rate_coefficients(
        temperature_eV,
        energy,
        cross_section,
    )

    logger.info("Writing rate coefficients to %s...", output_file)
    threshold = args.energy if args.energy is not None else energy[0]
    with open(output_file, "w") as stream:
        print(f"Threshold energy (eV): {threshold:.4f}", file=stream)
        print("Energy (eV)\tRate coefficient (m^3/s)", file=stream)
        for mean_energy, rate in zip(mean_energy_eV, rates):
            stream.write(f"{mean_energy:2.4e}\t{rate:2.4e}\n")


def process_many_files(in_folder, out_folder, args):
    """Process every file below ``in_folder``."""
    in_folder = Path(in_folder)
    out_folder = Path(out_folder)
    for root, _, files in in_folder.walk():
        relative = root.relative_to(in_folder)
        output_path = out_folder / relative
        os.makedirs(output_path, exist_ok=True)
        for filename in files:
            process_one_file(root / filename, output_path / filename, args)


def _parser():
    parser = argparse.ArgumentParser(
        description=(
            "Calculate Maxwellian rate coefficients from a two-column "
            "cross-section file."
        )
    )
    parser.add_argument("cross_section_file")
    parser.add_argument("--energy", "-e", type=float)
    parser.add_argument("--cross-section-scale", "-s", type=float, default=1e-4)
    parser.add_argument("--output-file", "-o", default="rate_coeffs")
    parser.add_argument("--skipheader", "-H", type=int, default=0)
    parser.add_argument("--delimiter", "-D", default=",")
    parser.add_argument(
        "--loglevel",
        "-l",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default="WARNING",
    )
    parser.add_argument(
        "--version",
        "-V",
        action="version",
        version=f"%(prog)s {VERSION}",
    )
    parser.add_argument("--recursive", "-r", action="store_true")
    parser.add_argument("--max-energy", type=float)
    return parser


def main(args=None):
    """Run the standalone file converter."""
    args = _parser().parse_args(args)
    logging.basicConfig(level=args.loglevel.upper())
    logger.setLevel(args.loglevel.upper())

    if args.recursive:
        output_folder, _ = os.path.splitext(args.output_file)
        process_many_files(
            args.cross_section_file,
            output_folder,
            args,
        )
    else:
        process_one_file(
            args.cross_section_file,
            args.output_file,
            args,
        )


if __name__ == "__main__":
    main()
