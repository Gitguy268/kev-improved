"""Recompute the development baseline from published uncalibrated per-question reads."""
import json
from pathlib import Path
from data import DATA, ROOT, read
from kev.benchmark import labels
from kev.checkpoint import read_meta
from kev.metrics import served_at
from report import save, summarize


def main():
    panel = read(DATA/"development.jsonl")
    runs = ROOT/"upstream"/"runs"
    files = ("r15-08b-a-v9","r15-08b-a-devtools","r15-08b-a-docs")
    lookup = {(r["id"],r["question"]):r for name in files for r in json.loads((runs/name/"rows.json").read_text())
              if r["variant"]=="clean"}
    rows = []
    for record in panel:
        for qid, q in record["questions"].items():
            meta = record["_meta"]
            row = lookup[(meta["id"],qid)]
            keys, y = labels(q)
            if list(keys)!=row["keys"] or y!=row["label"] or row["group"]!=meta["group_id"]:
                raise ValueError(f"Archive differs from panel at {meta['id']}/{qid}")
            rows.append({**row,"family":meta["pilot_family"]})
    temp = read_meta(ROOT/"baseline-checkpoint").temperature
    calibrated = served_at(rows,temp)
    _, metrics = summarize(calibrated)
    save(ROOT/"results"/"archived-development.json",{"provenance":files,"temperature":temp,"questions":len(rows),
         "records":len(panel),"metrics":metrics,"kind":"recomputed from upstream predictions"})
    print(metrics)


if __name__=="__main__":
    main()
