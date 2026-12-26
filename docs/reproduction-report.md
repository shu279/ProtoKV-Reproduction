# Can ProtoKV answer questions after a long delay?

I tested the claim in [Figure 3 of ProtoKV](https://arxiv.org/html/2606.26762v1#S4.F3) that summary-state memory helps a video model answer questions about events that have left its sliding window. I could not reproduce a consistent advantage over sliding window attention (SWA). Two findings stood out. Removing the mass bias restored readable answers in a LLaVA experiment, and the published merge thresholds rarely triggered on the raw vectors I measured.

## Experiment design

I compared the methods on the same questions, with the same video prefix, backbone and visual memory budget in each pair. SWA keeps the most recent visual tokens. ProtoKV spends one quarter of its budget on recent tokens and the rest on reconstructions of earlier ones. I used 4,000 slots for OVO-Bench and 24,000 for RVS.

I ran the original accuracy experiments on NVIDIA A100 GPUs with 40 GB of memory, Ubuntu 22.04, PyTorch 2.6.0 with CUDA 12.4 and Transformers 4.57.3. The [paper](https://arxiv.org/html/2606.26762v1#A3.SS3) specifies an RTX 5090 for timing measurements. I could not confirm that the authors used the same hardware for accuracy evaluation.

## Delayed questions

| Benchmark | Backbone | Delay | Questions | SWA | ProtoKV |
| --- | --- | ---: | ---: | ---: | ---: |
| RVS-Ego | Qwen2.5-VL-7B | 30 min | 189 | 58.7% | 22.8% |
| RVS-Movie | Qwen2.5-VL-7B | 15 min | 142 | 39.4% | 29.6% |
| OVO-Bench | Qwen2.5-VL-7B | 5 min | 82 | 39.0% | 43.9% |
| RVS-Ego | LLaVA-OneVision-7B | 30 min | 36 | 55.6% | 0.0% |
| OVO-Bench | LLaVA-OneVision-7B | 5 min | 59 | 40.7% | 5.1% |

Questions from the same video share context, so I grouped them by video in the paired tests. For Qwen2.5-VL, the evidence was strongest on RVS-Ego (six videos, *p* = 0.032). The RVS-Movie gap (eight videos, *p* = 0.248) and the apparent OVO-Bench gain (*p* = 0.340) were inconclusive. The small number of independent videos limits the precision of these estimates.

## Why the mass bias mattered

Each prototype contributes the same number of reconstructed key–value pairs, even when it represents many more tokens than its neighbours. If a prototype represents $m$ tokens, adding $\log m$ to a score $z$ multiplies its weight before softmax normalisation by $m$.

$$
\exp(z + \log m) = m \exp(z).
$$

[Table 2](https://arxiv.org/html/2606.26762v1#S4.T2) reports 54.3% accuracy with the bias and 51.0% without it at 30 minutes. I observed the opposite direction on my RVS-Ego subset with LLaVA-OneVision. With the bias, all 36 answers showed severe generation anomalies. Disabling it during both video ingestion and answering removed all 36 anomalies. Accuracy rose from 0.0% to 47.2% and the mean negative log-likelihood of the reference answer fell from 12.947 to 0.956. Lower values mean that the model assigned more probability to the correct answer.

Removing either residual statistics or spatial continuity alone left accuracy at 0.0%. Even after removing the bias, the 8.3 percentage point gap to SWA remained uncertain across seven videos (*p* = 0.250). See the [five conditions](../results/ablation.csv).

## How often prototypes merged

I used the L2 distances in [Algorithm 2](https://arxiv.org/html/2606.26762v1#alg2) and the thresholds in [Table 5](https://arxiv.org/html/2606.26762v1#A2.T5). Both conditions must hold.

$$
\lVert K_i - K_j \rVert_2 < 0.20
\quad \text{and} \quad
\lVert V_i - V_j \rVert_2 < 0.25.
$$

Incoming keys had mean norms of 42.70 on OVO-Bench and 43.31 on RVS-Movie. For intuition, if two key centres both had norm 43, their distance would be $86\sin(\theta/2)$. The key threshold alone would require an angle below about 0.27 degrees.

| Merge rule | OVO-Bench, 45 videos | RVS-Movie, 8 videos |
| --- | ---: | ---: |
| Raw L2, leave the freed slot vacant | 1,568 | 6 |
| Unit-normalised L2, refill the freed slot | 889,537 | 2,316,001 |

These counts track merges during streaming. Once two prototypes merge, the original pair disappears, so inspecting the final memory cannot recover the count. The second setting changes both the distance calculation and the reuse of freed slots. The table cannot isolate how much each change contributed.

## Scope and limitations

- **Grading.** For RVS, I scored binary answers by exact match and used a local Qwen2.5-VL-7B judge for open-ended answers. It disagreed with my judgement in 17 of 40 stratified spot checks. The combined scores are sensitive to the grader.
- **Sampling.** The [accuracy file](../results/accuracy.csv) gives question counts for each row. The zero-delay Qwen OVO-Bench row covers 54 questions across nine tasks. The delayed rows use retrospective questions with enough remaining footage. Only eight questions qualified at ten minutes and six at fifteen minutes.
- **Sensitivity.** In a separate 365-question RVS-Ego run at 30 minutes, SWA scored 52.1% and default ProtoKV scored 47.1%. Ten parameter perturbations yielded 47.4–49.9%. This run uses a different sample from the 189-question comparison above.
- **Coverage.** I used four MLVU tasks as an offline check against [Table 3](https://arxiv.org/html/2606.26762v1#S4.T3), with no added delay. I did not evaluate StreamingBench or Video-MME.

The results describe this independent implementation. I could not verify an exact match to the authors’ question IDs, grading procedure or implementation choices. The [experiment guide](experiments.md) describes how to run the comparisons on a locally prepared dataset.
