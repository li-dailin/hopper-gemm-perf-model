"""Run the research executable on newly generated labels, including negative controls."""
import csv
import subprocess
from src.evaluate import (MODES, dimensions, fit, mape, select, targets, training_rows)


def synthetic(exe):
    families = ((1280, 832, (128, 320, 896)), (2048, 1216, (128, 576, 960)),
                (2304, 1984, (192, 640, 1152)))
    data = {}
    for f in families:
        for x in dimensions(f):
            m, n, k = x
            for j in (1, 2, 3):
                # An invented cost surface, independent of the measured tables.
                data[x, j] = {q: (2 + m*n*k/140e6 + .6*(q.startswith("64/"))
                                   + .19*abs(int(q[-1])-3) + .03*j) for q in MODES}
    pred, _, folds = fit(exe, data, families)
    assert len(pred) == 54 and len(folds) == 3
    baseline = mape(pred, data, targets(families))
    assert all(0 < v < 1000 for v in baseline.values())
    held = dimensions(families[0])
    altered = {key: {q: t * (100 if key[0] in held else 1) for q, t in row.items()}
               for key, row in data.items()}
    changed, _, _ = fit(exe, altered, families)
    assert all(pred[x, q] == changed[x, q] for x in held for q in MODES)
    assert any(pred[x, q] != changed[x, q] for x in dimensions(families[1]) for q in MODES)
    assert select({(held[0], q): {"ring": 1} for q in reversed(MODES)}, held[0], "ring") == "64/2"
    train = training_rows(data, families[1:])
    # Query the real executable with synthetic training labels and the validation grid.
    queries = [(m, 3584, 3584) for m in (64, 512, 1024)]
    text = "".join(" ".join(map(str, r))+"\n" for r in train+queries)
    result = subprocess.check_output([exe], input=text, text=True)
    rows = {r["stage"]: r for r in csv.DictReader(result.splitlines()[2:])
            if r["m"]=="512" and r["bn"]=="128"}
    for stage, shared, slots in (("3",73752,3), ("4",98336,2)):
        assert tuple(int(rows[stage][k]) for k in ("ctas","shared","slots","waves")) == (
            224, shared, slots, 1)
    print("M=512 BN=128 | 224 CTAs on 132 SMs | 3/4 stages: 3/2 slots, one wave each")
    for lines in (train + held + [(9,)], train + dimensions(families[1]),
                  train + [(65600,3584,3584)] + queries[1:],
                  train[:35] + [train[0]] + held, train[:-1] + [(*train[-1][:-1], "nan")] + held):
        proc = subprocess.run([exe], input="".join(" ".join(map(str, r))+"\n" for r in lines),
                              text=True, capture_output=True)
        assert proc.returncode == 2
    print("Synthetic only | 3 held-out families, 54 predictions, 108 scored points")
    print("Synthetic MAPE (%)", " ".join(f"{m}={v:.3f}" for m, v in baseline.items()))
    print("PASS  altered target labels, tie order, leakage and malformed input")
