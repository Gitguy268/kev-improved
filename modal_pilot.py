"""Run from the project root using the upstream lockfile. No inference endpoint is deployed."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import modal

ROOT = Path(__file__).resolve().parent
if modal.is_local():
    sys.path.insert(0,str(ROOT/"upstream"))
    from modal_app import image as upstream_image
    image = upstream_image.add_local_dir(ROOT/"data","/root/data").add_local_dir(
        ROOT/"pilot","/root/pilot",ignore=["**/__pycache__/**","**/*.pyc"])
else:
    image = modal.Image.debian_slim()

# The first attempt failed before training. Keep its artifacts and use one
# fixed claim for the repaired run so repeat launches reconnect to that call.
JOB = "balanced-08b-v1-retry1"
app = modal.App("kev-balanced-pilot", tags={"kev_pilot": JOB})
volume = modal.Volume.from_name("kev-balanced-pilot-v1",create_if_missing=True)
cache = modal.Volume.from_name("kev-hf-cache",create_if_missing=True)
claims = modal.Dict.from_name("kev-balanced-pilot-v1-claims",create_if_missing=True)


@app.function(image=image,gpu="H100",cpu=(2,2),memory=(32768,32768),timeout=17600,
              startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,
              volumes={"/results":volume,"/hf":cache})
def pilot():
    # Upstream source, fused kernels, and the locked Python environment come from upstream_image.
    sys.path.insert(0,"/root/pilot")
    from worker import PHASE_SECONDS, RATE, WORKER_SECONDS
    from report import save
    out = Path("/results")/JOB
    out.mkdir(exist_ok=False)
    started = time.monotonic()
    ledger = {"rate_usd_per_s":RATE,"worker_timeout_s":WORKER_SECONDS,
              "compute_upper_bound_usd_with_startup":RATE*(WORKER_SECONDS+600),
              "phases":{}}
    try:
        # Exercise the exact module that failed in the first H100 environment
        # before scoring either split or starting the optimizer.
        from kev.fused_qwen35 import fuse
        from importlib.metadata import version
        print(f"Loaded {fuse.__module__} with Triton {version('triton')} and FLA {version('fla-core')}", flush=True)
        for stage, limit in PHASE_SECONDS.items():
            stamp = time.monotonic()
            print(f"Starting {stage} (limit {limit}s)", flush=True)
            try:
                log = out / (stage + ".log")
                # Mirror live worker output into Modal logs and the durable phase log.
                p = subprocess.Popen(
                    ["/bin/bash", "-o", "pipefail", "-c", '"${@:2}" 2>&1 | tee "$1"',
                     "kev-phase", str(log), sys.executable, "-u", "/root/pilot/worker.py", stage, str(out)],
                    start_new_session=True, cwd="/root",
                    env={**os.environ, "PYTHONPATH":"/root", "HF_HOME":"/hf", "PYTHONUNBUFFERED":"1"},
                )
                try:
                    if p.wait(timeout=limit+5):
                        raise RuntimeError(f"{stage} failed: "+log.read_text(errors="replace")[-1600:])
                except subprocess.TimeoutExpired:
                    import signal
                    os.killpg(p.pid,signal.SIGKILL)
                    p.wait()
                    raise
            finally:
                ledger["phases"][stage]={"seconds":round(time.monotonic()-stamp,3),"limit_s":limit}
                save(out/"spend.json",ledger)
                volume.commit()
        ledger["status"]="finished"
    except BaseException as e:
        ledger["status"]="failed"
        ledger["error"]=str(e)
        raise
    finally:
        ledger["elapsed_s"]=time.monotonic()-started
        ledger["estimated_worker_cost_usd"]=ledger["elapsed_s"]*RATE
        save(out/"spend.json",ledger)
        files = {str(f.relative_to(out)):hashlib.sha256(f.read_bytes()).hexdigest()
                 for f in out.rglob("*") if f.is_file() and f.name!="checksums.json"}
        save(out/"checksums.json",files)
        volume.commit()
    return ledger["status"]


def download():
    local=ROOT/"results"/JOB
    sums=json.loads(b"".join(volume.read_file("/"+JOB+"/checksums.json")))
    for name,expected in sums.items():
        path=local/name
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==expected:
            continue
        temp=path.with_name(path.name+".part")
        with temp.open("wb") as stream:
            volume.read_file_into_fileobj("/"+JOB+"/"+name,stream)
        if hashlib.sha256(temp.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Download hash mismatch: {name}")
        temp.replace(path)
    (local/"checksums.json").write_text(json.dumps(sums,indent=2))
    print("Verified local outputs:",local)


def billing_snapshot(started):
    billing = modal.Workspace.from_context().billing
    now = datetime.now(timezone.utc)
    items = billing.report(start=datetime.fromtimestamp(started, timezone.utc)-timedelta(hours=1),
                           end=now, resolution="h", tag_names=["kev_pilot"])
    costs = [item for item in items if item.tags.get("kev_pilot") == JOB]
    record = {"as_of":now.isoformat(), "completed_billing_intervals_only":True,
              "reported_cost_usd":str(sum((item.cost for item in costs), Decimal(0))) if costs else None,
              "intervals":[{"object_id":i.object_id,"start":i.interval_start.isoformat(),"cost_usd":str(i.cost)} for i in costs]}
    (ROOT/"results"/JOB/"billing.json").write_text(json.dumps(record,indent=2))


@app.local_entrypoint()
def main():
    # A repeat invocation reconnects to the original call instead of billing for a new worker.
    started = time.time()
    if claims.put(JOB,{"status":"reserved","started":started},skip_if_exists=True):
        call=pilot.spawn()
        claims[JOB]={"id":call.object_id,"started":started}
    else:
        entry=claims[JOB]
        if "id" not in entry:
            raise RuntimeError("The launch is reserved; inspect the Modal app's calls before retrying.")
        started=entry["started"]
        call=modal.FunctionCall.from_id(entry["id"])
    print("Modal call",call.object_id,flush=True)
    try:
        print(call.get())
    except Exception:
        try:
            download()
        except Exception as error:
            print("Partial artifacts unavailable:",error)
        raise
    download()
    try:
        billing_snapshot(started)
    except Exception as error:
        print("Billing report not yet available:",error)
