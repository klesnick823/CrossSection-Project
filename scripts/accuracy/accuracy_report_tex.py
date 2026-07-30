#!/usr/bin/env python3
"""Build the LaTeX excitation accuracy report from saved figures.

Compilation uses Tectonic when available and otherwise tries pdflatex.
"""

# --- repo root on sys.path (script relocated under scripts/) ---
import os as _os, sys as _sys

_sys.path.insert(
    0,
    _os.path.abspath(_os.path.join(_os.path.dirname(__file__), _os.pardir, _os.pardir)),
)
# --- end path shim ---
import os
import shutil
import subprocess
import sys

OUT = os.path.join("validation_plots", "accuracy")

TEX = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=26mm]{geometry}
\usepackage{graphicx}
\usepackage{amsmath}
\usepackage[hidelinks]{hyperref}
\usepackage{textcomp}

\title{Electron-impact excitation model: accuracy report}
\author{}
\date{\today}

\begin{document}
\maketitle

\begin{abstract}
\noindent
Accuracy evidence for an ab initio electron-impact excitation model (BEf-scaled Born
with numerical generalized-oscillator-strength channels and Ochkur--Rudge exchange for
spin-forbidden states, on pyscf/TDDFT electronic structure). All figures are generated
by \texttt{accuracy\_plots.py} from the validation data written by
\texttt{test\_excitation.py}; the underlying metrics are computed by the same code the
pytest acceptance suite runs, so figures and tests cannot disagree. Cross sections are
in \AA$^2$, energies in eV.
\end{abstract}

\section{Implementation benchmark: H($1s \rightarrow 2p$)}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.9\linewidth]{benchmark_H1s2p.png}
  \caption{BEf cross section of this implementation (solid) against the published
  reference table of Stone, Kim \& Desclaux, J.~Res.~NIST \textbf{107}, 327 (2002)
  (open circles) and the exact first-Born cross section obtained by independent
  quadrature of the closed-form generalized oscillator strength
  $|\varepsilon(K)|^2 \propto K^2/(K^2+9/4)^6$ (dashed).}
  \label{fig:h2p}
\end{figure}

The BEf method was defined and validated on H($1s \rightarrow 2p$), where convergent
close-coupling theory and experiment agree and the reference values are published as a
table. The implementation reproduces every tabulated point to within $0.15\,\%$,
including the $0.653$~\AA$^2$ maximum at 40~eV. The exact Born curve diverges toward
threshold---the classic first-Born failure---while the BE-scaled curve corrects it and
merges with Born at high energy, where Born is exact. No molecular data enters this
figure: it isolates implementation correctness, so the code inherits the reference's
validation against CCC and experiment.

\paragraph{Interpretation.} The code is a faithful implementation of the published,
CCC-validated method.

\section{Matched-state peak cross sections}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.82\linewidth]{state_parity.png}
  \caption{Model versus evaluated (JPCRD) peak cross section for all 11 matched states
  across 5 species, on log--log axes. Colors separate the physics engines
  (dipole-allowed BEf; spin-forbidden Ochkur--Rudge triplets). The gray band marks a
  factor of two.}
  \label{fig:parity}
\end{figure}

All eleven matched states fall inside the factor-of-two band, most within tens of
percent. The weakest peak ratio is the CO $b\,^3\Sigma^+$ triplet at 0.64; the
strongest is NO $A\,^2\Sigma^+$ at 1.38 after applying the documented effective
oscillator strengths.

\paragraph{Interpretation.} The matched-state peak values are within the stated
factor-of-two comparison band.

\section{Maxwellian rate coefficients}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.9\linewidth]{rate_ratios.png}
  \caption{Ratio of Maxwellian rate coefficients
  $k_{\mathrm{model}}/k_{\mathrm{evaluated}}$ per matched state at
  $T_e = 2, 5, 10$~eV (light to dark). Gray band: factor of two; vertical line: unity.}
  \label{fig:rates}
\end{figure}

Plasma models use $k(T_e) = \langle \sigma v \rangle$. Most state-temperature
pairs cluster around unity, and every state lies inside the factor-of-two band at
$T_e=5$ and 10~eV. H$_2$O $A\,^1B_1$ and CO $E\,^1\Pi$ are below the band at
$T_e=2$~eV, where the integral is most sensitive to the near-threshold Born
approximation.

\paragraph{Interpretation.} All rate ratios at 5 and 10~eV are within the
factor-of-two comparison band; the two 2~eV exceptions are identified above.

\section{Excitation thresholds}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.9\linewidth]{threshold_errors.png}
  \caption{Threshold error $W_{\mathrm{model}} - W_{\mathrm{evaluated}}$ per matched
  state. Open markers: channels whose threshold is shifted to the literature value by
  the oscillator-strength override (anchoring, not prediction). Filled markers: true
  ab initio TDDFT thresholds. Gray band: $\pm 0.5$~eV.}
  \label{fig:thresholds}
\end{figure}

Where evaluated oscillator strengths exist, the threshold is anchored to the
reference value and $\Delta W=0$ is not a prediction. The unanchored NO states and
CO triplets lie between $-0.21$ and $+0.51$~eV of the evaluated thresholds.

\paragraph{Interpretation.} Unanchored threshold errors span $-0.21$ to
$+0.51$~eV for this set.

\vspace{1em}
\noindent\rule{\linewidth}{0.4pt}
\small\noindent
Companion per-species overlays against the evaluated data (with stated-uncertainty
bands) are in \texttt{validation\_plots/excitation data/}. Regeneration:
\texttt{python -m scripts.validation.excitation}, \texttt{python -m scripts.plots.accuracy\_plots}
(figures), \texttt{python -m scripts.accuracy.accuracy\_report\_tex} (this document). Acceptance bands
are enforced by \texttt{pytest tests/test\_validation.py}.

\end{document}
"""


def main():
    for name in ("benchmark_H1s2p", "state_parity", "rate_ratios", "threshold_errors"):
        if not os.path.exists(os.path.join(OUT, f"{name}.png")):
            sys.exit("missing figure; run python -m scripts.plots.accuracy_plots first")
    tex_path = os.path.join(OUT, "accuracy_report.tex")
    with open(tex_path, "w") as fh:
        fh.write(TEX)
    print(f"wrote {tex_path}")

    engine = shutil.which("tectonic") or os.path.join("venv", "bin", "tectonic")
    if os.path.exists(engine) or shutil.which(engine):
        cmd = [engine, "--outdir", OUT, tex_path]
    elif shutil.which("pdflatex"):
        cmd = [
            "pdflatex",
            "-interaction=nonstopmode",
            "-output-directory",
            OUT,
            tex_path,
        ]
    else:
        sys.exit(
            "no LaTeX engine found (expected venv/bin/tectonic or pdflatex); "
            "compile accuracy_report.tex yourself, e.g. on Overleaf"
        )
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"LaTeX compilation failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    print(f"wrote {os.path.join(OUT, 'accuracy_report.pdf')} (LaTeX)")


if __name__ == "__main__":
    main()
