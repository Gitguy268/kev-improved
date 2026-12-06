"""Freeze the pilot inputs against a single upstream checkout. No network required."""
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
import hashlib
import json
import random

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "evals"
DATA = ROOT / "data"
SEED = 41921
CODE = "556167b5b151152cb4101629e25d883e9ead5094"
PARENT = "jaredpalmer/kev-0.8b@9a45d25eb2ab761841196625383fa1dff0e56c1e"
BASE = "Qwen/Qwen3.5-0.8B-Base"
BASE_SHA = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def identity(record):
    text = json.dumps(record["state"], ensure_ascii=False, sort_keys=True)
    return " ".join(text.casefold().split())


def overlaps(record):
    meta = record["_meta"]
    return {("state", identity(record)), ("group", meta["group_id"]), ("id", meta["id"])}


def sample(rows, size, rng):
    return rng.sample(rows, min(len(rows), size))


def synthetic():
    rng = random.Random(SEED)
    rows = []

    def add(family, group, state, question):
        key = f"pilot/{family}/{group}"
        question["src"] = "pilot_" + family
        if question["type"] == "choice":
            options = list(question["criteria"].items())
            rng.shuffle(options)
            question["criteria"] = dict(options)
        rows.append({"state": state, "questions": {"decision": question},
                     "_meta": {"source": "pilot_" + family, "id": f"{key}/{len(rows)}",
                               "group_id": key, "variant": "clean"}})

    actions = {"invoke": "Use the available tool", "clarify": "Ask for a required detail",
               "unavailable": "Explain the requested action is unavailable",
               "answer": "Answer using the facts already provided"}
    for i in range(96):
        service, key = rng.choice([("parcel tracking", "shipment ID"), ("room availability", "room number"),
                                  ("loan status", "loan ID"), ("booking lookup", "booking code")])
        ticket = rng.randrange(10000, 99999)
        phrasing = rng.choice(("Please check the status", "Can you find the latest update", "I need the current status"))
        subject = f"for my {service.split()[0]}"
        detail = f"{key} {ticket}"
        for action, request, tool in [
            ("invoke", f"{phrasing} {subject}. {detail}.", service),
            ("clarify", f"{phrasing} {subject}.", service),
            ("unavailable", f"{phrasing} {subject}. {detail}.", "notes search"),
            ("answer", f"My confirmation shows {detail}. Which identifier should I quote?", service),
        ]:
            state = {"service": service, "case": i + 1, "available tool": tool,
                     "tool description": f"The {service} tool needs a {key}." if tool == service
                                         else "Only searches the local notes. Has no live status information.",
                     "request": request}
            add("routing", i, state, {"type": "choice", "instructions": "Choose the appropriate next step.",
                                     "criteria": actions.copy(), "label": action})
        start = date(2020, 1, 1) + timedelta(days=rng.randrange(3500))
        days = rng.randrange(2, 45)
        inclusive = rng.choice((True, False))
        wording = "on or before" if inclusive else "strictly before"
        for diff in (-1, 0, 1):
            received = start + timedelta(days=days + diff)
            patterns = [
                f"Filing opened on {start}. Applications must arrive {wording} the date {days} calendar days later. The application arrived on {received}.",
                f"Receipt date: {received}. Count {days} days forward from {start} to get the cutoff. Accept receipts {wording} that cutoff.",
                f"The clock starts {start} (day zero). Returns qualify {wording} day {days}. The customer returned the item {received}."]
            add("dates", i, patterns[i % len(patterns)],
                {"type": "noul", "instructions": "Did the item arrive in time?",
                 "label": diff < 0 or (diff == 0 and inclusive)})
        limit = rng.randrange(2, 90)
        certified, priority = rng.choice([(True, False), (False, True), (False, False), (True, True)])
        for units in (limit - 1, limit, limit + 1):
            cases = [
                (f"Approve if units are at most {limit} and either condition A or B is true.",
                 units <= limit and (certified or priority)),
                (f"Condition A waives the minimum of {limit} units. All requests require condition B.",
                 (certified or units >= limit) and priority),
                (f"Reject if units exceed {limit} or if A and B have different values.",
                 not (units > limit or certified != priority)),
                (f"Approve when A and B both hold. Otherwise approve only if units are strictly under {limit}.",
                 (certified and priority) or units < limit)]
            rule, label = cases[i % len(cases)]
            add("policy", i, {"rule":rule, "units":units, "A":certified, "B":priority},
                {"type":"noul", "instructions":"Should this case be approved?", "label":label})
    return rows


def build():
    DATA.mkdir(exist_ok=True)
    inputs, buckets, excluded = {}, {}, Counter()
    seen = set()
    rng = random.Random(SEED)

    def subset(suite, split):
        path = UPSTREAM / suite / (split + ".jsonl")
        inputs[str(path.relative_to(UPSTREAM))] = digest(path)
        return [r for r in read(path) if r["_meta"]["variant"] == "clean"]

    def add_split(name, records):
        # Remove whole groups when any sibling overlaps an earlier split.
        groups = defaultdict(list)
        for r in records:
            groups[r["_meta"]["group_id"]].append(r)
        kept = []
        for members in groups.values():
            if any(overlaps(r) & seen for r in members):
                excluded[name] += len(members)
            else:
                kept.extend(members)
        ids = [r["_meta"]["id"] for r in kept]
        assert len(set(ids)) == len(ids), name
        for r in kept:
            seen.update(overlaps(r))
        buckets[name] = kept

    for split in ("test", "development"):
        records = []
        def take(family, items):
            for r in items:
                r["_meta"]["pilot_family"] = family
                records.append(r)
        transfer = subset("v9/transfer-v9", split)
        take("dates", [r for r in transfer if any(q["src"] == "contrastive_deadline" for q in r["questions"].values())])
        take("policy", [r for r in transfer if r["_meta"]["source"] == "composition_holdout"])
        take("paraphrase", [r for r in transfer if r["_meta"]["source"] == "paws"])
        take("routing", [r for r in subset("devtools-v1", split) if r["_meta"]["source"] == "when2call"])
        take("documents", subset("documents-v1", split))
        add_split(split, records)
    add_split("calibration", [r for r in subset("round3/transfer-r3", "calibration")
                              if r["_meta"]["source"] in {"qnli","sciq","emotion","tweet_offensive","mmlu"}])
    targeted = synthetic()
    replay_pool = [r for r in subset("decision-v2", "train")
                   if r["_meta"]["source"] != "contrastive" and not overlaps(r) & seen]
    replay = sample(replay_pool, len(targeted), rng)
    assert len(targeted) == len(replay)
    training = targeted + replay
    rng.shuffle(training)
    add_split("train", training)
    assert len(buckets["train"]) == len(training)
    files = {}
    for name, records in buckets.items():
        path = DATA / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records))
        files[path.name] = {"sha256": digest(path), "records": len(records),
                            "questions": sum(len(r["questions"]) for r in records),
                            "groups": len({r["_meta"]["group_id"] for r in records}),
                            "sources": dict(Counter(r["_meta"]["source"] for r in records))}
    manifest = {"code": CODE, "parent": PARENT, "base": BASE, "base_revision": BASE_SHA, "seed": SEED,
                "inputs": inputs, "files": files, "overlap_removals": dict(excluded), "replay": len(replay)}
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    print(json.dumps({k: v["records"] for k, v in build()["files"].items()}, indent=2))
