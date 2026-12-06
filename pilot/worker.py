"""One private H100 pilot. The launcher time-limits each phase and the complete worker."""
import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from data import BASE, BASE_SHA, CODE, DATA, PARENT, SEED, digest
from report import compare, save

# USD per second, including both requested CPU cores and all 32 GiB of RAM.
RATE = 0.001192 + 2 * 0.0000131 + 32 * 0.00000222
PHASE_SECONDS = {"baseline":3300, "training":8400, "evaluation":5300}
WORKER_SECONDS = sum(PHASE_SECONDS.values()) + 600
assert RATE * (WORKER_SECONDS + 600) < 30
assert all(RATE * PHASE_SECONDS[k] < cap for k,cap in zip(PHASE_SECONDS,(6,15,9)))


def train_args(checkpoint, parent=PARENT):
    return ["-m","kev.train","--base",BASE,"--base_revision",BASE_SHA,"--init_from",parent,
            "--data",str(DATA/"train.jsonl"),"--out",str(checkpoint),"--seed",str(SEED),
            "--device","cuda","--dtype","bf16","--epochs","1","--lr","2e-5","--batch","4",
            "--accum","2","--checkpointing","1","--p_none","0","--p_none_distract","0","--p_distract","0"]


def run(stage, root):
    root.mkdir(exist_ok=True,parents=True)
    checkpoint = root/"checkpoint"
    parent = root/"baseline"
    candidate = root/"candidate"
    before = time.monotonic()
    def execute(args):
        remaining = PHASE_SECONDS[stage] - (time.monotonic()-before)
        if remaining <= 1:
            raise TimeoutError(stage)
        cmd = [sys.executable,*map(str,args)]
        print("Running", " ".join(cmd),flush=True)
        subprocess.run(cmd, check=True, timeout=remaining)
    def score(phase, model, directory):
        execute([Path(__file__).with_name("evaluate.py"),phase,model,directory])
    def rows(directory, split):
        return json.loads((directory/(split+".json")).read_text())

    manifest = json.loads((DATA/"manifest.json").read_text())
    for name, info in manifest["files"].items():
        if digest(DATA/name)!=info["sha256"]:
            raise ValueError(f"Dataset hash differs: {name}")
    if stage=="baseline":
        shutil.copyfile(DATA/"manifest.json",root/"manifest.json")
        score("baseline",PARENT,parent)
    elif stage=="training":
        if not (parent/"serving.json").exists():
            raise ValueError("Incomplete baseline")
        # Eight records per optimizer step. Use measured inference time with a
        # sixfold allowance for gradients, checkpointing and device variance.
        seconds = rows(parent,"timing")["seconds_per_record"]
        full_epoch = math.ceil(manifest["files"]["train.jsonl"]["records"]/8)
        affordable = int((PHASE_SECONDS[stage]-300)/(8*6*max(seconds,0.001)))
        if affordable < 1:
            raise RuntimeError("Measured throughput leaves no room for an optimizer step")
        steps = min(full_epoch,affordable)
        save(root/"training-plan.json",{"full_epoch_steps":full_epoch,"steps":steps,"seconds_per_baseline_record":seconds})
        execute(train_args(checkpoint)+["--max_steps",str(steps)])
    elif stage=="evaluation":
        score("train-dev",checkpoint,candidate)
        dev = compare(rows(parent,"development"),rows(candidate,"development"))
        selected = dev["macro_delta"] > 0
        save(root/"selection.json",{"selected_on_development":selected,"development":dev})
        score("final",checkpoint,candidate)
        result = compare(rows(parent,"test"),rows(candidate,"test"))
        api = rows(candidate,"serving")
        result["development_selected"] = selected
        result["serving_pass"] = api["passed"]
        result["preferred"] = "candidate" if selected and result["quality_pass"] and api["passed"] else "original"
        save(root/"comparison.json",result)
        lines = ["# Kev balanced decision pilot","",f"Preferred checkpoint: **{result['preferred']}**.","",
                 "| Locked test family | Released Kev | Candidate |","|---|---:|---:|"]
        for family, old in result["baseline"]["accuracy"].items():
            lines.append(f"| {family} | {old:.1%} | {result['candidate']['accuracy'][family]:.1%} |")
        lo, hi = result["paired_ci95"]
        lines += ["",f"Macro change {result['macro_delta']*100:+.2f} pp (paired 95% CI {lo*100:+.2f} to {hi*100:+.2f}).",
                  f"Brier score {result['baseline']['brier']:.4f} to {result['candidate']['brier']:.4f}.",
                  f"Coverage at 5% observed error {result['baseline']['coverage_at_5pct_error']:.1%} to {result['candidate']['coverage_at_5pct_error']:.1%}.",
                  "",f"Base revision `{BASE_SHA}`. Parent `{PARENT}`. Upstream code `{CODE}`.",
                  "960 targeted decisions and 960 public replay records; English only. The original, unchanged model serves as the fallback.",
                  "See the diagnostics and serving JSON files for option-order flip rates, planted-fact accuracy by depth, peak GPU memory and latency.",
                  "Long-document probes measure a synthetic lookup task. General long-document accuracy remains unvalidated beyond 8k.",
                  "Baseline and candidate were measured on the same GPU. Apple Silicon candidate performance requires a separate local check."]
        (root/"MODEL_CARD.md").write_text("\n".join(lines)+"\n")
    else:
        raise ValueError(stage)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=PHASE_SECONDS)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.stage,args.out)
