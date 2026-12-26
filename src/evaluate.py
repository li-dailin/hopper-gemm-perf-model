"""Hold out whole (N,K) families. No target measurements enter the C++ process."""
import csv
from math import isfinite
from pathlib import Path
from statistics import mean, median
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MODES = tuple(f"{bn}/{s}" for bn in (64, 128) for s in (2, 3, 4))
MODELS = ("ring", "roof", "wave")
DEVELOPMENT = ((1024, 1024, (64, 512, 1024)), (1536, 4096, (64, 512, 1024)),
               (3584, 1536, (256, 768, 1536)))
PROJECTIONS = ((3584, 3584, (64, 512, 1024)), (3584, 18944, (64, 512, 1024)))


def dimensions(family):
    n, k, sizes = family
    return [(m, n, k) for m in sizes]


def targets(families):
    return [x for f in families for x in dimensions(f)[1:]]


def load(file, shapes, library=False):
    modes = MODES + (("cuBLAS",) if library else ())
    cells = {}
    with (ROOT / "results" / file).open() as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != ["m", "n", "k", "repeat", *modes]:
            raise ValueError("unexpected median table")
        for r in rows:
            key = (tuple(int(r[k]) for k in ("m", "n", "k")), int(r["repeat"]))
            times = {q: float(r[q]) for q in modes}
            if key in cells or None in r or not all(isfinite(t) and t > 0 for t in times.values()):
                raise ValueError("duplicate cell or invalid time")
            cells[key] = times
    if set(cells) != {(x, j) for x in shapes for j in range(1, 4)}:
        raise ValueError("incomplete or unexpected design")
    return cells


def center(data, x, q):
    return median(data[x, j][q] for j in range(1, 4))


def training_rows(data, families):
    return [(*x, *q.split("/"), center(data, x, q))
            for family in families for x in dimensions(family) for q in MODES]


def invoke(exe, train, family):
    records = train + dimensions(family)
    text = "".join(" ".join(map(str, row)) + "\n" for row in records)
    lines = subprocess.check_output([exe], input=text, text=True).splitlines()
    params, = csv.DictReader(lines[:2])
    pred = {}
    for r in csv.DictReader(lines[2:]):
        key = (tuple(int(r[k]) for k in ("m", "n", "k")), r["bn"] + "/" + r["stage"])
        pred[key] = {model: float(r[model]) for model in MODELS}
    if set(pred) != {(x, q) for x in dimensions(family) for q in MODES}:
        raise ValueError("incomplete C++ prediction")
    return params, pred


def fixed_mode(data, families):
    costs = [{q: center(data, x, q) for q in MODES} for x in targets(families)]
    return min(MODES, key=lambda q: mean(t[q] / min(t.values()) - 1 for t in costs))


def fit(exe, data, families, unseen=()):
    held, folds = {}, []
    for omit in families:
        train = training_rows(data, [f for f in families if f != omit])
        params, pred = invoke(exe, train, omit)
        held.update(pred)
        new = {}
        for family in unseen:
            check, estimates = invoke(exe, train, family)
            if check != params:
                raise ValueError("query influenced calibration")
            new.update(estimates)
        folds.append((params, new))
    forecast = {key: {model: median(p[key][model] for _, p in folds) for model in MODELS}
                for key in folds[0][1]}
    return held, forecast, folds


def select(pred, x, model):
    # MODES is in numeric (BN, stages) order. min retains the first equal score.
    return min(MODES, key=lambda q: pred[x, q][model])


def mape(pred, data, shapes):
    return {model: 100 * mean(abs(pred[x, q][model] / times[q] - 1)
                              for (x, _), times in data.items() if x in shapes for q in MODES)
            for model in MODELS}


def decisions(pred, fixed, data):
    result = []
    for (x, j), t in sorted(data.items()):
        best = min(MODES, key=t.get)
        chosen = select(pred, x, "ring")
        result.append(dict(shape=x, repeat=j, best=best, ring=chosen, fixed=fixed,
                           ring_loss=t[chosen] / t[best] - 1, fixed_loss=t[fixed] / t[best] - 1,
                           best_ratio=t[best] / t["cuBLAS"], ring_ratio=t[chosen] / t["cuBLAS"]))
    return result
