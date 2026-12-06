"""Worker phases use upstream inference, temperature fitting, and the System One server."""
import argparse
import gc
import json
import random
import statistics
import time
from pathlib import Path

import torch

from data import DATA, SEED, digest, read
from report import save
from kev.benchmark import prediction_rows
from kev.checkpoint import Checkpoint, LoadOptions, read_meta, write_meta
from kev.metrics import TEMPERATURE_FIT, fit_temperature, raw_row
from kev.model import user_tokens
from kev.predictors import LocalPredictor
from kev.suite import SERVING_CONTEXT


def score(predictor, records):
    result = []
    for i, record in enumerate(records):
        for row in prediction_rows(record, predictor(record)):
            row["family"] = record["_meta"].get("pilot_family")
            result.append(row)
        if (i + 1) % 100 == 0:
            print(f"Scored {i + 1}/{len(records)}", flush=True)
    return result


def long_samples(tok):
    options = ["amber", "green", "violet", "silver"]
    for size in (8192, 16384):
        for depth in (0.05, 0.5, 0.95):
            for i, answer in enumerate(options):
                key = f"REF-{391+i}"
                fact = f"\nThe binding classification for {key} is {answer}.\n"
                rng = random.Random(SEED + i)
                filler = "".join(f"\nArchive {k}: class {rng.choice(options)}. Inspection closed."
                                 for k in range(2300))
                tokens = tok.encode(filler, add_special_tokens=False)
                remaining = size - 1 - len(user_tokens(tok, fact))
                cut = int(remaining * depth)
                def decode(ids):
                    return tok.decode(ids, clean_up_tokenization_spaces=False)
                state = decode(tokens[:cut]) + fact + decode(tokens[cut:remaining])
                count = len(user_tokens(tok, state)) + 1
                if abs(size - count) > 8:
                    raise ValueError(f"Incorrect probe length: {count} vs {size}")
                probe = {"state":state,"questions":{"class":{"type":"choice","instructions":f"What is the binding class for {key}?",
                         "criteria":dict.fromkeys(options),"label":answer,"src":"long_lookup"}}}
                yield size, depth, count, probe


def diagnostics(p, records):
    changes = []
    eligible = [r for r in records if any(q["type"]=="choice" and len(q["criteria"])>1 for q in r["questions"].values())]
    for rec in random.Random(SEED).sample(eligible,min(len(eligible),64)):
        alt = {**rec, "questions":{k:({**q,"criteria":dict(reversed(q["criteria"].items()))}
                     if q["type"]=="choice" else q) for k,q in rec["questions"].items()}}
        before, after = p(rec)["probabilities"], p(alt)["probabilities"]
        for qid, q in rec["questions"].items():
            if q["type"] == "choice" and len(q["criteria"])>1:
                changes.append(max(before[qid],key=before[qid].get) != max(after[qid],key=after[qid].get))
    probes = []
    for size, depth, count, record in long_samples(p.tok):
        probs = p(record)["probabilities"]["class"]
        probes.append({"nominal":size,"depth":depth,"tokens":count,
                       "correct":max(probs,key=probs.get)==record["questions"]["class"]["label"]})
    return {"reordered_questions":len(changes),"option_flip_rate":sum(changes)/len(changes),
            "long_document_lookup":probes,
            "lookup_accuracy":{str(n):statistics.mean(int(r["correct"]) for r in probes if r["nominal"]==n)
                               for n in (8192,16384)}}


def serving(run, device):
    from fastapi.testclient import TestClient
    from kev.serve import Server, app
    ck = Checkpoint(run)
    cuda = device == "cuda"
    opts = LoadOptions(dtype=torch.bfloat16, fused=True, cuda_graphs=True) if cuda else LoadOptions()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    tok, model = ck.load(device, opts)
    server = Server(ck,tok,model,device,release_date="-")
    server.prefix_cache.min_tokens = 1
    app.state.server = server
    questions = {
        "sent":{"type":"noul","instructions":"Has the package shipped?"},
        "team":{"type":"choice","instructions":"Which team handles this request?","criteria":{"shipping":None,"billing":None}},
        "level":{"type":"score","instructions":"Rate the urgency.","criteria":["low","medium","high"]}}
    state = "The parcel shipped yesterday. The customer requests a routine tracking update."
    elapsed = {"fresh":[], "cached":[]}
    def probs(ans):
        return {"true":ans["noul"],"false":1-ans["noul"]} if ans["type"]=="noul" else ans["probabilities"]
    try:
        with TestClient(app) as client:
            def post(state, qs):
                res = client.post("/v1/systemone",json={"state":state,"questions":qs})
                res.raise_for_status()
                ans = res.json()["answers"]
                if set(ans)!=set(qs) or any(a["type"]!=qs[k]["type"] or
                    abs(sum(probs(a).values())-1)>0.002 for k,a in ans.items()):
                    raise ValueError("Invalid System One response")
                return ans
            mixed = post(state,questions)
            differences = []
            for key, q in questions.items():
                together, alone = probs(mixed[key]), probs(post(state,{key:q})[key])
                differences.extend(abs(v-alone[k]) for k,v in together.items())
            for i in range(10):
                for mode, text in (("fresh",f"Ticket {i}. {state}"),("cached",state)):
                    start = time.perf_counter()
                    post(text,questions)
                    elapsed[mode].append((time.perf_counter()-start)*1000)
        return {"http_types":[q["type"] for q in questions.values()], "cache_hits":server.prefix_cache.hits,
                "max_isolation_delta":max(differences),"passed":max(differences)<=0.017,
                "median_ms":{k:statistics.median(v) for k,v in elapsed.items()},
                "peak_gpu_bytes":torch.cuda.max_memory_allocated() if cuda else None}
    finally:
        server.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["baseline","train-dev","final"])
    parser.add_argument("run")
    parser.add_argument("out",type=Path)
    parser.add_argument("--device",default="cuda")
    a = parser.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    p = LocalPredictor(a.run,a.device,context=SERVING_CONTEXT)
    save(a.out/"environment.json",p.environment)
    if a.phase=="train-dev":
        cal = score(p,read(DATA/"calibration.jsonl"))
        temp = fit_temperature([raw_row(r) for r in cal],**TEMPERATURE_FIT)
        meta = read_meta(a.run)
        meta.temperature = temp
        meta.extra["pilot_calibration"] = {"sha256":digest(DATA/"calibration.jsonl"),"questions":len(cal),"method":TEMPERATURE_FIT}
        write_meta(a.run,meta)
        save(a.out/"calibration.json",{"temperature":temp,"rows":cal})
        del p
        gc.collect()
        p = LocalPredictor(a.run,a.device,context=SERVING_CONTEXT)
    if a.phase in ("baseline","train-dev"):
        development = read(DATA/"development.jsonl")
        started = time.monotonic()
        save(a.out/"development.json",score(p,development))
        save(a.out/"timing.json",{"seconds_per_record":(time.monotonic()-started)/len(development)})
    if a.phase in ("baseline","final"):
        # Test rows remain unread by the development selector.
        records = read(DATA/"test.jsonl")
        save(a.out/"test.json",score(p,records))
        save(a.out/"diagnostics.json",diagnostics(p,records))
        del p
        gc.collect()
        torch.cuda.empty_cache()
        save(a.out/"serving.json",serving(a.run,a.device))


if __name__=="__main__":
    main()
