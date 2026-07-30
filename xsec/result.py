"""Cross-section results, rate coefficients, CSV output, and plotting."""

import os
from dataclasses import dataclass

import numpy as np

from .species import Species


@dataclass
class CrossSections:
    """Excitation + ionization cross sections of one molecule on a shared energy grid.

    Either process result may be ``None`` when that process was not requested.
    """

    molecule: str
    species: Species
    T_eV: np.ndarray
    excitation: object = None
    ionization: object = None

    @property
    def label(self):
        return self.species.label

    @property
    def sigma_excitation(self):
        """Total excitation cross section (dipole + forbidden + triplet), A^2."""
        return None if self.excitation is None else self.excitation.sigma_total

    @property
    def sigma_ionization(self):
        """Selected ionization cross section, A^2 (= 1e-20 m^2)."""
        return None if self.ionization is None else self.ionization.sigma

    def rates(self, Te_eV):
        """Maxwellian rate coefficients k(Te) [m^3/s] for each computed process."""
        from rate_coeffs import maxwell_rate

        out = {}
        if self.excitation is not None:
            out["excitation"] = maxwell_rate(self.T_eV, self.sigma_excitation, Te_eV)
        if self.ionization is not None:
            out["ionization"] = maxwell_rate(self.T_eV, self.sigma_ionization, Te_eV)
        return out

    def summary(self):
        """Return peak values, channel counts, and model levels."""
        lines = [f"{self.label}  ({self.species.smiles})"]
        if self.excitation is not None:
            sigma = self.sigma_excitation
            peak = int(np.argmax(sigma))
            lines.append(
                f"  excitation : peak {sigma[peak]:.3f} A^2 @ {self.T_eV[peak]:.0f} eV   "
                f"[{self.excitation.n_channels} dipole + "
                f"{len(self.excitation.forbidden)} forbidden + "
                f"{len(self.excitation.triplets)} triplet channels, "
                f"IP {self.excitation.IP_eV:.2f} eV]"
            )
        if self.ionization is not None:
            sigma = self.sigma_ionization
            peak = int(np.argmax(sigma))
            lines.append(
                f"  ionization : peak {sigma[peak]:.3f} A^2 @ {self.T_eV[peak]:.0f} eV   "
                f"[model: {self.ionization.level}]"
            )
        return "\n".join(lines)

    def _outdir(self, out):
        path = os.path.join(out, self.label)
        os.makedirs(path, exist_ok=True)
        return path

    def _output_name(self, extension):
        if self.excitation is not None and self.ionization is not None:
            stem = "cross_sections"
        elif self.excitation is not None:
            stem = "excitation_cross_sections"
        elif self.ionization is not None:
            stem = "ionization_cross_sections"
        else:
            raise ValueError("cannot write an empty cross-section result")
        return f"{stem}.{extension}"

    def save_csv(self, out="results"):
        """Write the computed process data to CSV and return its path."""
        cols, names = [self.T_eV], ["T_eV"]
        if self.excitation is not None:
            result = self.excitation
            cols.append(result.sigma_total)
            names.append("sigma_excitation_A2")
            cols.append(result.sigma)
            names.append("sigma_exc_dipole_A2")
            if result.sigma_forbidden is not None:
                cols.append(result.sigma_forbidden)
                names.append("sigma_exc_forbidden_A2")
            if result.sigma_triplet is not None:
                cols.append(result.sigma_triplet)
                names.append("sigma_exc_triplet_A2")
        if self.ionization is not None:
            cols.append(self.sigma_ionization)
            names.append("sigma_ionization_A2")
            for name in ("beb", "bed", "gos_bed"):
                curve = getattr(self.ionization, name, None)
                if curve is not None:
                    cols.append(curve)
                    names.append(f"sigma_ion_{name}_A2")

        path = os.path.join(self._outdir(out), self._output_name("csv"))
        np.savetxt(
            path,
            np.column_stack(cols),
            delimiter=",",
            header=",".join(names),
            comments="",
            fmt="%.6e",
        )
        return path

    def plot(self, out="results"):
        """Plot the computed process data and return the image path."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.0, 5.4))
        if self.excitation is not None:
            ax.plot(
                self.T_eV,
                self.sigma_excitation,
                "-",
                color="#08519c",
                lw=2.2,
                label="excitation (total)",
            )
            ax.plot(
                self.T_eV,
                self.excitation.sigma,
                "--",
                color="#08519c",
                lw=1.2,
                alpha=0.7,
                label="excitation (dipole-allowed)",
            )
        if self.ionization is not None:
            ax.plot(
                self.T_eV,
                self.sigma_ionization,
                "-",
                color="#a63603",
                lw=2.2,
                label=f"ionization ({self.ionization.level})",
            )
        ax.set_xscale("log")
        ax.set_xlim(self.T_eV.min(), self.T_eV.max())
        ax.set_ylim(0, None)
        ax.set_xlabel("incident electron energy  T  (eV)")
        ax.set_ylabel(r"cross section  $\sigma$  ($\rm\AA^2$ = $10^{-20}$ m$^2$)")
        ax.set_title(f"Electron-impact cross sections: {self.label}")
        ax.legend(fontsize=9, framealpha=0.9)
        ax.grid(which="both", alpha=0.25)
        fig.tight_layout()
        path = os.path.join(self._outdir(out), self._output_name("png"))
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path
