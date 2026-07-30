#!/usr/bin/env python3
"""Parse and plot cross-section blocks from an LXCat text file.

Curves are grouped by process and displayed in A^2. An optional second file can be overlaid for base-versus-model comparisons.
"""

import argparse
import os
import sys

import numpy as np

BLOCK_KEYS = (
    "MOMENTUM",
    "ELASTIC",
    "EFFECTIVE",
    "EXCITATION",
    "IONIZATION",
    "ATTACHMENT",
    "ROTATIONAL",
)

# category -> (matplotlib color, linestyle) for the primary file
CAT_STYLE = {
    "elastic": ("0.35", "-"),
    "vibrational": ("#66c2a5", "-"),
    "electronic": ("#3b6fb6", "-"),
    "ionization": ("#d62728", "--"),
    "attachment": ("#2ca02c", ":"),
    "rotational": ("#9467bd", "-."),
}
VIB_CUT = 3.0  # excitation threshold (eV) below this is treated as vibrational


def _category(kind, threshold):
    if kind in ("ELASTIC", "EFFECTIVE", "MOMENTUM"):
        return "elastic"
    if kind == "EXCITATION":
        return (
            "vibrational"
            if (threshold is not None and threshold < VIB_CUT)
            else "electronic"
        )
    if kind == "IONIZATION":
        return "ionization"
    if kind == "ATTACHMENT":
        return "attachment"
    if kind == "ROTATIONAL":
        return "rotational"
    return "electronic"


def parse_lxcat(text):
    """Return a list of dicts {kind, name, threshold, E (eV), sigma (m^2), category} for each
    cross-section block in an LXCat text (CR-tolerant)."""
    lines = [ln.rstrip("\r") for ln in text.splitlines()]
    out, i = [], 0
    while i < len(lines):
        if lines[i].strip() in BLOCK_KEYS:
            kind = lines[i].strip()
            name = lines[i + 1].strip() if i + 1 < len(lines) else kind
            # locate the two dashed separators bounding the data table
            dash = []
            k = i + 1
            while k < len(lines) and len(dash) < 2:
                st = lines[k].strip()
                if set(st) == {"-"} and len(st) >= 5:
                    dash.append(k)
                k += 1
            if len(dash) < 2:
                i += 1
                continue
            # threshold = first bare number in the header (before the first dashes)
            thr = None
            for ln in lines[i + 2 : dash[0]]:
                p = ln.strip().split()
                if p:
                    try:
                        thr = float(p[0])
                        break
                    except ValueError:
                        pass
            data = []
            for ln in lines[dash[0] + 1 : dash[1]]:
                p = ln.split()
                if len(p) >= 2:
                    try:
                        data.append((float(p[0]), float(p[1])))
                    except ValueError:
                        pass
            i = dash[1] + 1
            if data:
                a = np.asarray(data, float)
                out.append(
                    dict(
                        kind=kind,
                        name=name,
                        threshold=thr,
                        E=a[:, 0],
                        sigma=a[:, 1],
                        category=_category(kind, thr),
                    )
                )
        else:
            i += 1
    return out


def plot(blocks, path, title, overlay=None, kinds=None, label_each=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if kinds:
        kinds = {k.upper() for k in kinds}
        blocks = [b for b in blocks if b["kind"] in kinds]
        if overlay:
            overlay = [b for b in overlay if b["kind"] in kinds]

    fig, ax = plt.subplots(figsize=(9.4 if label_each else 8.6, 5.6))
    seen = set()
    nb = len(blocks)
    for idx, b in enumerate(blocks):
        color, ls = CAT_STYLE[b["category"]]
        lw = 2.0 if b["category"] == "elastic" else 1.2
        if label_each:
            import matplotlib.cm as cm

            color = cm.turbo(idx / max(nb - 1, 1))
            thr = f"  {b['threshold']:.2g} eV" if b["threshold"] else ""
            lab = f"{b['name'][:26]}{thr}"
        else:
            lab = b["category"] if b["category"] not in seen else None
            seen.add(b["category"])
        ax.plot(
            b["E"], b["sigma"] * 1e20, ls, color=color, lw=lw, alpha=0.85, label=lab
        )

    if overlay:
        for b in overlay:
            ax.plot(
                b["E"],
                b["sigma"] * 1e20,
                "--",
                color="crimson",
                lw=1.3,
                alpha=0.8,
                label="model (overlay)" if "model" not in seen else None,
            )
            seen.add("model")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("electron energy  (eV)")
    ax.set_ylabel(r"cross section  ($\rm\AA^2$ = 10$^{-20}$ m$^2$)")
    ax.set_title(title)
    ax.grid(which="both", alpha=0.25)
    ax.legend(
        fontsize=(6 if label_each and len(blocks) > 10 else 8), framealpha=0.9, ncol=2
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file", help="LXCat text file (base set or model excitation)")
    ap.add_argument(
        "--overlay", help="second LXCat file to overlay (e.g. model excitation)"
    )
    ap.add_argument(
        "--kinds",
        nargs="+",
        help="restrict to these block types "
        "(ELASTIC EXCITATION IONIZATION ATTACHMENT ...)",
    )
    ap.add_argument("--out", help="output PNG (default: <file>_xsec.png)")
    ap.add_argument("--title", help="plot title (default: filename)")
    ap.add_argument(
        "--label-each",
        action="store_true",
        help="label every channel by name + threshold (vs grouping by process type)",
    )
    args = ap.parse_args(argv)

    blocks = parse_lxcat(open(args.file).read())
    if not blocks:
        sys.exit(f"no cross-section blocks parsed from {args.file!r}")
    over = parse_lxcat(open(args.overlay).read()) if args.overlay else None
    out = args.out or (os.path.splitext(args.file)[0] + "_xsec.png")
    title = args.title or os.path.basename(args.file)
    plot(blocks, out, title, overlay=over, kinds=args.kinds, label_each=args.label_each)

    # brief inventory to stdout
    from collections import Counter

    c = Counter(b["category"] for b in blocks)
    print(
        f"{args.file}: {len(blocks)} cross sections  ("
        + ", ".join(f"{n} {k}" for k, n in c.items())
        + ")"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
