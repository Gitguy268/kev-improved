"""Paired release decision. Inputs must be complete, identically ordered reads."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

FAMILIES = ("routing", "dates", "policy", "documents", "paraphrase")


def summarize(rows):
    by_family = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_family[row["family"]][row["group"]].append(row)
    if set(by_family) != set(FAMILIES):
        raise ValueError("Incomplete family coverage")
    units = {}
    acc = {}
    for family in FAMILIES:
        units[family] = {}
        for group, items in by_family[family].items():
            values = [np.argmax(r["p"]) == r["label"] for r in items]
            if family == "policy":
                pairs = defaultdict(list)
                for r, value in zip(items, values):
                    pairs[r["pair_id"]].append((r["sibling"], value))
                if any(sorted(s for s, _ in p) != ["a", "b"] for p in pairs.values()):
                    raise ValueError("Incomplete policy pair")
                values = [all(v for _, v in p) for p in pairs.values()]
            units[family][group] = [int(sum(values)), len(values)]
        totals = np.array(list(units[family].values())).sum(axis=0)
        acc[family] = float(totals[0] / totals[1])
    from kev.metrics import metrics
    scores = metrics(rows)
    return units, {"accuracy": acc, "macro": sum(acc.values()) / len(acc),
                   "brier": scores["brier"], "coverage_at_5pct_error": scores["coverage_at_5pct_error"]}


def compare(a, b):
    fields = ("family","group","id","question","keys","label","pair_id","sibling")
    if len(a) != len(b) or any(any(x[k] != y[k] for k in fields) for x,y in zip(a,b)):
        raise ValueError("Predictions do not match by question, group, labels, and option order")
    au, sa = summarize(a)
    bu, sb = summarize(b)
    rng = np.random.default_rng(41921)
    samples = np.zeros(4000)
    for family in FAMILIES:
        groups = sorted(au[family])
        old = np.asarray([au[family][g] for g in groups])
        new = np.asarray([bu[family][g] for g in groups])
        draws = rng.integers(len(groups),size=(len(samples),len(groups)))
        samples += (new[:,0] - old[:,0])[draws].sum(1) / old[:,1][draws].sum(1) / len(FAMILIES)
    lo, hi = map(float, np.quantile(samples,[0.025,0.975]))
    delta = sb["macro"] - sa["macro"]
    checks = {"macro_gain": delta >= 0.03, "paired_ci": lo > 0,
              "document_regression": sb["accuracy"]["documents"] - sa["accuracy"]["documents"] >= -0.02,
              "brier_regression": sb["brier"] - sa["brier"] <= 0.01}
    return {"baseline": sa, "candidate": sb, "macro_delta": delta, "paired_ci95": [lo,hi],
            "gates": checks, "quality_pass": all(checks.values())}


def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
