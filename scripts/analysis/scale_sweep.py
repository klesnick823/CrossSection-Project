"""Scale model excitation channels and repeat the swarm comparison.

The crossing scale estimates the excitation magnitude needed to match the selected swarm observable.
"""

# --- repo root on sys.path (script relocated under scripts/) ---
import os as _os, sys as _sys

_sys.path.insert(
    0,
    _os.path.abspath(_os.path.join(_os.path.dirname(__file__), _os.pardir, _os.pardir)),
)
# --- end path shim ---

import sys
import numpy as np
import importlib.util

_HERE = _os.path.dirname(_os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "sc", _os.path.join(_HERE, "swarm_check.py")
)
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)

SWAPPED = open("CO_swarm_swapped_set.txt").read()
BASE = sc.build_variant(open("LXCat_CO_base.txt").read())
EN = np.array([170.0, 242.0, 346.0, 492.0])


def scale_blocks(text, s, which):
    """Scale sigma of model blocks ('all' electronic model blocks, or 'triplet' only)."""
    out = []
    for kind, blk in sc.split_blocks(text):
        body = "\n".join(blk)
        is_model = "BEf/Ochkur" in body
        is_trip = "triplet channel" in body
        pick = is_model and (which == "all" or (which == "triplet" and is_trip))
        if pick and kind == "EXCITATION":
            new, dashes = [], 0
            for ln in blk:
                st = ln.strip()
                if set(st) == {"-"} and len(st) > 4:
                    dashes += 1
                    new.append(ln)
                    continue
                parts = st.split()
                if dashes == 1 and len(parts) == 2:
                    try:
                        e, sig = float(parts[0]), float(parts[1])
                        new.append(f" {e:.6e}\t{sig*s:.6e}")
                        continue
                    except ValueError:
                        pass
                new.append(ln)
            out.append("\n".join(new))
        else:
            out.append(body)
    return "\n\n".join(out) + "\n"


which = sys.argv[1] if len(sys.argv) > 1 else "all"  # 'all' or 'triplet'
svals = (
    [float(x) for x in sys.argv[2].split(",")]
    if len(sys.argv) > 2
    else [1.0, 1.5, 2.0, 3.0, 4.5]
)
base = sc.solve_set(BASE, "CO", EN)
print(
    f"# reference (Morgan base) alphaN: " + " ".join(f"{a:.3e}" for a in base["alphaN"])
)
rows = []
for s in svals:
    r = sc.solve_set(scale_blocks(SWAPPED, s, which), "CO", EN)
    ratio = r["alphaN"] / base["alphaN"]
    rows.append((s, ratio))
    print(
        f"s={s:4.2f} [{which:7}]  alphaN/base @ "
        + " ".join(f"{e:.0f}Td:{x:5.2f}" for e, x in zip(EN, ratio))
    )
# s* per E/N: zero crossing of log(ratio) vs log(s)
print("s* (scale making model alphaN match reference):")
S = np.array([r[0] for r in rows])
for j, e in enumerate(EN):
    lr = np.log([r[1][j] for r in rows])
    if np.all(lr > 0) or np.all(lr < 0):
        print(f"  {e:4.0f} Td: outside scanned range")
        continue
    sstar = np.exp(np.interp(0.0, lr[::-1], np.log(S)[::-1]))
    print(f"  {e:4.0f} Td: s* = {sstar:.2f}")
