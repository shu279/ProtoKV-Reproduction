# ProtoKV Reproduction

An independent implementation of [*ProtoKV: Streaming Video Understanding under Delayed Query with Summary-State Memory*](https://arxiv.org/abs/2606.26762v1) by Le Tu Ngoc Minh, Jinyeong Lim and Dongsu Han.

Can a model answer questions about earlier scenes after the evidence has left its sliding window? This project compares ProtoKV with sliding window attention (SWA) at matched visual token budgets. I implemented Algorithms 1–4 from the paper and evaluated the two methods on the same inputs within each comparison.

**Main finding.** I could not reproduce the reported advantage over SWA in the delayed-query experiments. In the 30-minute RVS-Ego comparison below, ProtoKV answered 22.8% of questions correctly and SWA answered 58.7%. The results apply to this implementation and the tested subsets. Sample selection, preprocessing and grading differ from the original evaluation.

![Question-answering accuracy versus delay on RVS-Ego and RVS-Movie with Qwen2.5-VL-7B. Accuracy at the longest delay was lower for ProtoKV on both subsets.](results/delay.png)

[Reproduction report](docs/reproduction-report.md) · [Run the experiments](docs/experiments.md) · [Core implementation](src/attention_prototype/protokv.py) · [Aggregate results](results/accuracy.csv)

## Try it on CPU

Use Python 3.10–3.13. The commands below assume a POSIX shell and Python 3.12. They install the package into an isolated environment. The demo and tests use synthetic inputs and small randomly initialised models. They require no video dataset, model download, GPU or experiment-tracking account.

```bash
git clone https://github.com/shu279/ProtoKV-Reproduction.git
cd ProtoKV-Reproduction
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python scripts/smoke.py
python -m pytest -q
```

The demo streams 16 tokens into a six-token budget. The last two tokens remain intact. Two prototypes summarise the other 14 tokens and each contributes two pseudo-tokens. The script checks that the attention bias equals the log of each prototype’s mass and that querying the memory leaves the stored state unchanged.

## What you can run

| Experiment | Entry point | What it measures |
| --- | --- | --- |
| OVO-Bench | [run_ovo.py](scripts/run_ovo.py) | Standard and delayed multiple-choice questions |
| RVS-Ego and RVS-Movie | [run_rvs.py](scripts/run_rvs.py) | Accuracy as the question is delayed |
| Offline MLVU | [run_mlvu.py](scripts/run_mlvu.py) | Four tasks with no added delay |
| LLaVA-OneVision | [run_llava.py](scripts/run_llava.py) | Ablations of mass bias, residual statistics and spatial continuity |
| Algorithm choices | [run_variants.py](scripts/run_variants.py) | Merge distances, slot reuse, attention sinks, time steps and bias placement |
| Sensitivity | [run_sensitivity.py](scripts/run_sensitivity.py) | Pseudo-token count, update parameters and position anchors |

The [experiment guide](docs/experiments.md) explains how to prepare data, run inference and interpret the results. The repository includes aggregate measurements from the original reproduction runs. Obtain the benchmark data and model weights separately from their providers. The scripts write outputs locally.

## How the memory works

For each layer and KV head, ProtoKV keeps a window of recent key–value pairs. When a visual token leaves the window, the algorithm incorporates its information into a prototype. Each prototype stores key and value centres, a token count and residual statistics. At query time it reconstructs a fixed number of pseudo-tokens per prototype.

The visual budget is `W + K × S`, where `W` is the window size, `K` is the number of prototypes and `S` is the number of pseudo-tokens per prototype. The [4k](config/repro-baseline-4k.json) and [24k](config/repro-baseline-24k.json) files specify the exact experimental settings. The class defaults differ from these configurations for maintenance, slot reuse and position anchoring.

## Reference and attribution

Le Tu Ngoc Minh, Jinyeong Lim and Dongsu Han. *ProtoKV: Streaming Video Understanding under Delayed Query with Summary-State Memory*. [arXiv:2606.26762v1](https://arxiv.org/abs/2606.26762v1), 2026.

This is an independent research project. The original paper’s authors did not produce this implementation. See [upstream references](docs/experiments.md#upstream-references) for the sources of the evaluation protocols and prompts.
