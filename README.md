<div align="center">

# Kev balanced decision pilot

A balanced fine-tune of Kev-0.8B and the locked test that judged it.

[![CI](https://github.com/Gitguy268/kev-improved/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/kev-improved/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/Lucasgitguy-co/Kev-Improved-0.8B)

</div>

This project fine-tunes [Kev-0.8B](https://huggingface.co/jaredpalmer/kev-0.8b) on a balanced set of targeted decision questions and compares it with the released checkpoint on a locked test panel. The run finished on Modal on 2026-12-02. The candidate failed its release gate: macro accuracy fell by 2.17 points, so the original Kev remains the preferred checkpoint. The trained adapter and pointer head are published on [Hugging Face](https://huggingface.co/Lucasgitguy-co/Kev-Improved-0.8B) with these scores.

## Weights

The trained weights are on [Hugging Face](https://huggingface.co/Lucasgitguy-co/Kev-Improved-0.8B), with [GGUF](https://huggingface.co/Lucasgitguy-co/Kev-Improved-0.8B-GGUF) and [MLX](https://huggingface.co/Lucasgitguy-co/Kev-Improved-0.8B-MLX) versions. To put them where the code expects them, run this from the project folder (`pip install huggingface_hub` gives you `hf`):

```sh
hf download Lucasgitguy-co/Kev-Improved-0.8B --include "results/*" --local-dir .
```

## Result

| Locked test family | Released Kev | Candidate |
|---|---:|---:|
| routing | 13.3% | 18.0% |
| dates | 40.0% | 35.0% |
| policy | 54.2% | 47.9% |
| documents | 85.1% | 84.6% |
| paraphrase | 67.5% | 63.7% |

Macro change −2.17 pp (paired 95% CI −4.99 to +0.29). Brier score went from 0.3497 to 0.3592. Coverage at 5% observed error went from 44.6% to 44.8%. Full outputs are in `results/balanced-08b-v1-retry1/`.

## Baseline and checks

The baseline scored **48.35%** on the development panel when each of the five families received equal weight. This figure comes from aligning 1,286 published question-level predictions with the 934 records frozen for this pilot. Both policy siblings must be correct to earn credit. Routing scored 16.67%, dates 35.00%, paired policies 45.83%, document decisions 84.24%, and paraphrase 60.00%. This custom panel has its own composition and weighting.

Local CPU checks loaded all 372 expected adapter tensors through the training entry point and validated the pointer head. All 1,920 training records fit the pinned tokenizer and encoder. The training, calibration, development, and test files have disjoint normalized states, record IDs, and groups. This checks exact overlap within the pilot. The foundation model’s pretraining data is unknown.

The local HTTP test exercised choice, score, and noul through the System One route and compared combined and isolated questions. The largest observed difference was zero on this fixture. A separate local inference check ran two complete development groups per family. Results and environment details are in the results directory. Local tests used PyTorch 2.15 on CPU. The Modal image uses the upstream Linux lockfile and CUDA kernels.

## Run on Modal

From the project directory, with Modal access and credentials for the selected workspace, run:

```sh
sh run.sh
```

The first run fetches the pinned Kev source into `upstream/` and the base and parent weights into `model-cache/` and `baseline-checkpoint/` (see `fetch-upstream.sh`). This pilot uses Modal client 1.6.4 and image builder 2026.10. Each launch prints the path to its Terminal transcript under `results/modal-launch-*`. Modal installs the full training environment on the worker. A run uses one H100, two physical CPU cores and up to 32 GiB of RAM. The estimated maximum worker compute including the startup allowance is $23.47 at the recorded list prices. The remaining $6.53 of the $30 pilot budget is reserved for overhead. Resource timeouts bound the worker. The actual invoice depends on Modal billing. There are no scheduled workers or inference endpoints. The launcher reconnects to an existing call on repeat invocation.

The first H100 attempt finished baseline scoring, then failed while importing the serving kernels. Triton 3.9.0 rejected an autotune key in FLA 0.5.2. The worker recorded 183.91 seconds and an estimated $0.24 before startup and billing adjustments. Its verified outputs remain under `results/balanced-08b-v1/`. The repair pins Triton 3.7.1 and FLA 0.5.2, checks the serving import on the H100 at startup, and uses a separate claim for one retry. Accounting for both startup allowances, the estimated combined worker compute ceiling is $24.48.

The retry measures the baseline again with the same kernels it will use to evaluate the candidate. One epoch at learning rate 2e-5 mixes 960 new examples with 960 upstream replay records. A throughput check can shorten the epoch. The training code permutes choice options and preserves rating order. The workflow fits temperature on 300 separate questions. It saves the development selection before opening the candidate’s locked test results.

A candidate qualifies when it improves development macro accuracy, gains at least three percentage points on the locked macro, has a positive lower bound on the paired 95% confidence interval, keeps document regression within two points and Brier regression within 0.01, and passes the API isolation check. Bootstrap samples are paired within family, clustered by the upstream group ID. Coverage at 5% observed error is a descriptive benchmark metric.

Retry outputs return to `results/balanced-08b-v1-retry1/` with verified SHA-256 checksums. They include the trained adapter and head, per-question predictions, the test comparison, serving measurements, the model card, and the worker spend estimate. Modal billing is saved separately when the workspace reports completed billing intervals. The 8k and 16k diagnostics use 24 planted lookup cases across three evidence positions. These cases measure retrieval and do not establish a general-purpose context rating.

## Reproduce the local checks

```sh
export UV_PROJECT_ENVIRONMENT="${XDG_CACHE_HOME:-$HOME/.cache}/kev-balanced-pilot/venv"
export HF_HOME="$PWD/model-cache" HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/upstream:$PWD/pilot"
python3 pilot/data.py
uv run --project upstream --frozen --python 3.13 python pilot/preflight.py
uv run --project upstream --frozen --python 3.13 python pilot/baseline.py
uv run --project upstream --frozen --python 3.13 python -m unittest discover -s pilot
```

Source revisions, input-file hashes, split counts and the seed are in `data/manifest.json`. The upstream source and parent weights retain their original licenses. Training and evaluation stay private to the configured Modal workspace.

The file `results/launch-status.json` records the first attempt from the restricted session. For a subsequent Terminal launch, use its timestamped Modal output and the verified results directory to determine the outcome.
