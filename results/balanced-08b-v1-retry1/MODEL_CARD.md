# Kev balanced decision pilot

Preferred checkpoint: **original**.

| Locked test family | Released Kev | Candidate |
|---|---:|---:|
| routing | 13.3% | 18.0% |
| dates | 40.0% | 35.0% |
| policy | 54.2% | 47.9% |
| documents | 85.1% | 84.6% |
| paraphrase | 67.5% | 63.7% |

Macro change -2.17 pp (paired 95% CI -4.99 to +0.29).
Brier score 0.3497 to 0.3592.
Coverage at 5% observed error 44.6% to 44.8%.

Base revision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`. Parent `jaredpalmer/kev-0.8b@9a45d25eb2ab761841196625383fa1dff0e56c1e`. Upstream code `556167b5b151152cb4101629e25d883e9ead5094`.
960 targeted decisions and 960 public replay records; English only. The original, unchanged model serves as the fallback.
See the diagnostics and serving JSON files for option-order flip rates, planted-fact accuracy by depth, peak GPU memory and latency.
Long-document probes measure a synthetic lookup task. General long-document accuracy remains unvalidated beyond 8k.
Baseline and candidate were measured on the same GPU. Apple Silicon candidate performance requires a separate local check.
