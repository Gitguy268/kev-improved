"""Offline checks for the exact training path and frozen data. No optimizer step."""
import json
import random
from collections import Counter
import torch

from data import BASE, BASE_SHA, DATA, ROOT, SEED, digest, overlaps, read
from evaluate import long_samples
from kev.checkpoint import Checkpoint, Meta
from kev.data import augment, load_records, materialize
from kev.model import DecisionModel, fits, load_tokenizer, training_context
from report import save
from worker import PHASE_SECONDS, RATE, WORKER_SECONDS


def main():
    manifest = json.loads((DATA/"manifest.json").read_text())
    seen = set()
    for name in ("test","development","calibration","train"):
        path = DATA/(name+".jsonl")
        assert digest(path)==manifest["files"][path.name]["sha256"]
        records = load_records(path)
        keys = set().union(*(overlaps(r) for r in records))
        assert not keys & seen
        seen |= keys
    training = records
    tok = load_tokenizer(BASE,BASE_SHA)
    for r in training:
        assert fits(materialize(r),tok,**training_context())
        shuffled = augment(r,random.Random(SEED),0,0,0)
        for k,q in r["questions"].items():
            if q["type"]!="choice":
                assert shuffled["questions"][k] == q
    types = Counter(q["type"] for r in training for q in r["questions"].values())
    lengths = {}
    for nominal, _, count, _ in long_samples(tok):
        lengths.setdefault(nominal,[]).append(count)
    parent = Checkpoint(str(ROOT/"baseline-checkpoint"))
    model = DecisionModel(BASE,tok,"cpu",lora=16,revision=BASE_SHA,head_dim=256,lora_targets="all")
    meta = Meta(base=BASE,base_revision=BASE_SHA,lora=16,head_dim=256)
    warm = parent.warm_start(model,meta)
    assert warm["tensors"]>0
    totals = {"model_with_unmerged_adapter":sum(p.numel() for p in model.parameters()),
              "trainable":sum(p.numel() for p in model.parameters() if p.requires_grad)}
    save(ROOT/"results"/"preflight.json",{"warm_start_tensors":warm["tensors"],"parameters":totals,
         "training_records":len(training),"training_question_types":dict(types),"all_training_records_fit":True,
         "cross_split_state_group_or_id_overlap":0,"ordered_scale_checks_passed":True,
         "probe_token_ranges":{k:[min(v),max(v)] for k,v in lengths.items()},
         "max_worker_compute_with_startup_usd":(WORKER_SECONDS+600)*RATE,
         "phase_bounds_usd":{k:v*RATE for k,v in PHASE_SECONDS.items()},
         "device":"cpu","torch":torch.__version__})
    print("Preflight passed.")


if __name__=="__main__":
    main()
