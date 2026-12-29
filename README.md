# ProtoKV Reproduction

**[Full reproduction report (Google Docs)](https://docs.google.com/document/d/1ifq9SV0p3rJISPYVv9xH8IUXQzFDei8J--tF5BZcCbE/edit?tab=t.0#heading=h.ffaa6660gza3)** · [Original paper](https://arxiv.org/abs/2606.26762v1) · [Implementation](src/attention_prototype/protokv.py) · [Experiment guide](docs/experiments.md)

This independent reproduction tests whether compressing older video tokens helps a model answer questions about past events. ProtoKV keeps recent video tokens and compresses older ones into prototypes. Sliding window attention (SWA) uses the same memory budget for recent tokens alone.

**None of the 11 primary comparisons showed a statistically significant advantage for ProtoKV over SWA.** Six experiments produced 26,758 responses to 706 distinct questions across RVS-Ego, RVS-Movie, OVO-Bench and MLVU. Each response corresponds to one question under a particular model, memory configuration and delay.

## Delayed video questions

On RVS-Ego with Qwen2.5-VL-7B, ProtoKV answered 102 questions correctly at a 10-minute delay and SWA answered 101. At 30 minutes, ProtoKV scored **43/189 (22.8%)** and SWA scored **111/189 (58.7%)**. Within each benchmark, both methods answered the same questions at every delay.

![Qwen2.5-VL-7B accuracy by delay. On RVS-Ego, SWA and ProtoKV scored 53.4% and 54.0% at 10 minutes, then 58.7% and 22.8% at 30 minutes. On RVS-Movie, they scored 39.4% and 29.6% at 15 minutes.](results/delay.png)

The paired tests grouped questions by video. The gap at the longest delay was statistically significant on RVS-Ego (six videos, *p* = 0.032) and inconclusive on RVS-Movie (eight videos, *p* = 0.248). These results apply to the tested subsets and this implementation. Sampling, preprocessing and grading may differ from the paper.

[Accuracy by model and delay](results/accuracy.csv) · [Rebuild the figure](scripts/plot_results.py) · [Methods and limitations](docs/reproduction-report.md)

## Additional findings

- **Mass bias.** On a separate set of 36 RVS-Ego questions at 30 minutes, LLaVA-OneVision-7B with full ProtoKV produced no valid yes/no answers. Mass bias gives more weight to prototypes that represent more tokens. [Removing it during video processing and answering](results/ablation.csv) yielded 36 valid answers, 17 of them correct. SWA scored 20/36, the same as always answering “Yes”.
- **Video controls.** LLaVA answered 24/36 correctly without video and 22/36 with all frames sampled up to the question time. The full video inputs exceeded the model’s configured context length. For the 28 questions with verified clips, accuracy rose from 19/28 without video to 21/28 with the relevant footage alone. The difference was inconclusive.
- **Prototype merging.** Across the final memory snapshots of 53 OVO-Bench and RVS-Movie videos, only two of 2.62 billion prototype pairs met both raw L2 distance thresholds. Pairs that [merged during streaming](docs/reproduction-report.md#how-often-prototypes-merged) no longer appear as separate prototypes in these snapshots.
- **Processing time.** With Qwen2.5-VL-7B on an NVIDIA A100 (40 GB), ProtoKV took 36.2% longer than SWA to process 45 OVO-Bench videos and 76.8% longer for eight RVS-Movie videos. The timings include memory updates and diagnostics. They exclude frame extraction and question answering.

## Demo

The [CPU demo](scripts/smoke.py) compresses 16 synthetic tokens into six positions for attention. It keeps the last two tokens intact and represents the other 14 with two prototypes, each contributing two key–value pairs. It checks the attention bias against the logarithm of each prototype’s token count and verifies that reading the memory leaves it unchanged.

Use Python 3.10–3.13. The commands below use Python 3.12 and a POSIX shell. The demo and tests run without a GPU, video data or pretrained model weights.

```bash
git clone https://github.com/shu279/ProtoKV-Reproduction.git
cd ProtoKV-Reproduction
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python scripts/smoke.py
python -m pytest -q
```

## Verification

The [CPU reference implementation](src/attention_prototype/protokv_reference.py) covers Algorithms 1–4. [Numerical tests](tests/test_protokv_reference_vs_fast.py) check the reference against hand calculations, then compare its outputs with those of the optimised implementation after each update. The [implementation notes](docs/paper_alg1_4_spec_audit.md) explain how the code handles details left open by the paper.

[Regression tests](tests/test_reliability_guardrails.py) check that runs reject incompatible checkpoints, missing or duplicate responses and video frames recorded after the query time. A secondary RVS-Movie variant previously inherited the standard method’s scores for free-text answers. A regression test now guards against this error. Rescoring the variant left the main comparison unchanged. [GitHub Actions](https://github.com/shu279/ProtoKV-Reproduction/actions/workflows/ci.yml) runs the CPU suite on every push and pull request.

## Experiments

| Experiment | Entry point | What it measures |
| --- | --- | --- |
| OVO-Bench | [run_ovo.py](scripts/run_ovo.py) | Standard and delayed multiple-choice questions |
| RVS-Ego and RVS-Movie | [run_rvs.py](scripts/run_rvs.py) | Accuracy as the question is delayed |
| Offline MLVU | [run_mlvu.py](scripts/run_mlvu.py) | Four tasks with no added delay |
| LLaVA-OneVision | [run_llava.py](scripts/run_llava.py) | Ablations of mass bias, residual statistics and spatial continuity |
| Algorithm choices | [run_variants.py](scripts/run_variants.py) | Merge distances, slot reuse, attention sinks, time steps and bias placement |
| Sensitivity | [run_sensitivity.py](scripts/run_sensitivity.py) | Pseudo-token count, update parameters and position anchors |

The [experiment guide](docs/experiments.md) covers data preparation, inference and scoring. This repository includes aggregate scores for selected comparisons. Download benchmark data and model weights from their providers. The full report also covers follow-up experiments outside these six scripts.

## Reference and attribution

Le Tu Ngoc Minh, Jinyeong Lim and Dongsu Han. *ProtoKV: Streaming Video Understanding under Delayed Query with Summary-State Memory*. [arXiv:2606.26762v1](https://arxiv.org/abs/2606.26762v1), 2026.
