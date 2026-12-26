"""CPU reproduction. No dependency on the device benchmark or its runtime."""
import os
from pathlib import Path
from statistics import median
from subprocess import run
from tempfile import TemporaryDirectory

from src.evaluate import (DEVELOPMENT, PROJECTIONS, dimensions, targets, load, fit,
                          mape, fixed_mode, decisions)
from tests.check import synthetic

ROOT = Path(__file__).resolve().parent


def reproduce(exe):
    dev = load("development_us.csv", [x for f in DEVELOPMENT for x in dimensions(f)])
    held, pred, folds = fit(exe, dev, DEVELOPMENT, PROJECTIONS)
    old = mape(held, dev, targets(DEVELOPMENT))
    assert [round(v, 2) for v in old.values()] == [9.24, 16.98, 18.69]
    print("H200 NVL | development | 108 points | Ring MAPE %.2f%% | Roofline %.2f%% | Wave %.2f%%"
          % (old["ring"], old["roof"], old["wave"]))
    for name, (params, _) in zip("ABC", folds):
        print("omit", name, "rate / ready / sync", *(params[k] for k in ("rate","lag_us","sync_us")))
    fixed = fixed_mode(dev, DEVELOPMENT)
    assert fixed == "128/4"
    # Predictions and the fixed choice are locked before reading validation medians.
    val = load("validation_us.csv", targets(PROJECTIONS), library=True)
    errors = mape(pred, val, targets(PROJECTIONS))
    assert [round(v, 2) for v in errors.values()] == [16.31, 22.46, 24.12]
    print("H200 NVL | 4 shapes × 3 processes × 6 configs = 72 scored points")
    print("MAPE (%)", " ".join(f"{k}={v:.2f}" for k, v in errors.items()))
    cells = decisions(pred, fixed, val)
    for rule in ("ring", "fixed"):
        losses = [c[rule+"_loss"] for c in cells]
        exact = losses.count(0)
        near = sum(v <= .05 for v in losses)
        assert exact == near == (6 if rule == "ring" else 12)
        print(f"{rule}: exact {exact}/12, within 5% {near}/12, worst loss {100*max(losses):.2f}%")
    for f in PROJECTIONS:
        x = dimensions(f)[1]
        values = [pred[x, q]["ring"] for q in ("128/3","128/4")]
        assert values[0] == values[1]
        print(f"M=512 K={x[2]} | BN128 stage 3 = 4 at {values[0]:.3f} us")
        for label, (_, p) in zip("ABC", folds):
            print("  fold", label, "3/4:", *(f"{p[x,q]['ring']:.6f}" for q in ("128/3","128/4")))
        for q in ("128/3", "128/4"):
            print(f"  {q} measured median {median(val[x,j][q] for j in (1,2,3)):.3f} us")
    assert all(c["best"] == fixed and c["ring"] == ("128/3" if c["shape"][0]==512 else fixed)
               for c in cells)
    ratios = [median(c[k] for c in cells) for k in ("best_ratio","ring_ratio")]
    assert [round(v, 3) for v in ratios] == [1.174,1.259]
    print("Median paired time / cuBLAS | fastest %.3f | Ring %.3f" % tuple(ratios))


def main():
    if not __debug__:
        raise SystemExit("Run without -O so validation remains enabled")
    with TemporaryDirectory() as folder:
        for name in ("tests/model.cpp", "tests/reference.cpp", "src/main.cpp"):
            exe = Path(folder) / Path(name).stem
            run([os.environ.get("CXX","c++"),"-std=c++17","-Wall","-Wextra","-pedantic",
                 "-O2", ROOT/name, "-o", exe], check=True)
            if name.startswith("tests/"):
                run([exe], check=True)
        synthetic(exe)
        reproduce(exe)
    print("PASS  CPU fit, frozen validation and selection checks")


if __name__ == "__main__":
    main()
