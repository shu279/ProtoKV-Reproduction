# Running the experiments

Start with the [installation and CPU check](../README.md#demo). Run commands from the repository root with the environment activated. Install `ffmpeg` and `ffprobe` for video decoding and duration checks. The inference examples require CUDA, access to the model weights and substantial GPU memory. I used one A100 40 GB per worker. You can run manifest preparation, plotting, tests and the sensitivity plan on CPU.

The original measurements are in [accuracy.csv](../results/accuracy.csv) and [ablation.csv](../results/ablation.csv). Regenerate the comparison chart with `python scripts/plot_results.py`. This command reads the CSV and requires no inference.

## Data and outputs

Download the benchmarks from the [upstream projects](#upstream-references) and adjust the example paths to your local copies. A manifest lists the videos, questions, timestamps and delays to evaluate. Delays in the commands are in **seconds**. The CSV files report minutes. Save the generated manifests with your results. This repository distributes aggregate scores only, so the questions available locally may differ from the original runs.

The scripts write to local directories. Give each new configuration a separate output directory to avoid mixing checkpoints. In the Qwen commands, `near` means SWA and `protokv` means the full compression method. The [4k](../config/repro-baseline-4k.json) and [24k](../config/repro-baseline-24k.json) configurations use eight pseudo-tokens per prototype. They run maintenance once per step, use the most recently absorbed position and leave a merged slot vacant.

## OVO-Bench with Qwen2.5-VL

Provide the JSON list of annotations and the video directory against which the relative video paths resolve. The first command probes the files. Inspect the reported missing videos before running inference.

```bash
mkdir -p runs/manifests
python scripts/run_ovo.py verify-data \
  --annotations data/ovo/annotations.json --videos-dir data/ovo/videos \
  --cache-durations-out runs/durations.json
python scripts/run_ovo.py build-manifests \
  --annotations data/ovo/annotations.json --videos-dir data/ovo/videos \
  --durations runs/durations.json --output-dir runs/manifests --stage2-max-questions 54
```

The standard evaluation uses the InfiniPot-V profile at 2 fps with a 49,920-token input cap. The delayed evaluation uses retrospective questions and constant 1 fps sampling. The 4,000-slot memory budget applies to both conditions.

```bash
python scripts/run_ovo.py run-arm \
  --manifest runs/manifests/stage2_table1_d0.json --stage stage2_table1_d0 \
  --arm main --profile official_infinipotv --modes near protokv --output-dir runs/ovo
python scripts/run_ovo.py run-arm \
  --manifest runs/manifests/stage3_fig3_delay.json --stage stage3_fig3_delay \
  --arm delay --profile official_delayed_1fps --modes near protokv --output-dir runs/ovo
python scripts/run_ovo.py analyze --output-dir runs/ovo
```

## RVS-Ego and RVS-Movie with Qwen2.5-VL

Prepare the Flash-VStream question files, Ego metadata and JPEG frame directories. The three question types cover whether an event happened, yes/no judgements about order, and open-ended descriptions of event order. Each benchmark uses the same questions at every delay in its sweep.

```bash
python scripts/run_rvs.py build-manifests \
  --rvs-movie-qa data/rvs_movie/test_qa_movienet.json --rvs-movie-frames data/rvs_movie/frames \
  --rvs-ego-qa data/rvs_ego/test_qa_ego4d.json --rvs-ego-json data/rvs_ego/rvs_ego.json \
  --rvs-ego-frames data/rvs_ego/frames --output-dir runs/manifests
```

The [README figure](../README.md#delayed-video-questions) uses fixed frame rates with no input token cap. Both methods have a 24,000-token visual memory budget at query time. The example below evaluates RVS-Movie at 1 fps and includes a separate query-time bias variant. Only SWA and standard ProtoKV appear in the figure.

For RVS-Ego, set `dataset=rvs_ego` and replace the last line of the `stage2-sweep` command with `--fps 0.5 --max-videos 6 --alt-mass-bias`. Passing the last flag without values disables the extra variants. The reported subset used the first six videos in the evaluation manifest. Check the video IDs and question counts if you build a new manifest.

The judge uses a local Qwen model and the Flash-VStream rubric for free-text answers. Inspect the spot checks before interpreting the combined accuracy.

```bash
dataset=rvs_movie
manifest="runs/manifests/${dataset}_3type_official_flash_vstream.json"
out="runs/$dataset"
python scripts/run_rvs.py stage2-sweep --manifest "$manifest" --output "$out" \
  --preprocessing-mode constant_fps_uncapped --max-new-tokens 128 \
  --fps 1 --alt-mass-bias split_log_mass
python scripts/run_rvs.py judge --run-dir "$out" --output-dir "$out/judge" \
  --judge-cache "$out/cache.json"
python scripts/run_rvs.py analyze \
  --dataset-spec "$dataset=$out/judge/judged_records.jsonl:$manifest" --output-dir "$out/summary"
```

## Offline MLVU

Use the task files `1_plotQA.json`, `2_needle.json`, `4_count.json` and `5_order.json` under `data/mlvu/json`. Put the corresponding `plotQA`, `needle`, `count` and `order` video folders under `data/mlvu/video`. This example selects up to six clips per task, with a three-clip limit for Qwen2.5-VL. It adds no extra footage after the video.

```bash
python -m attention_prototype.delayed_query_manifests mlvu \
  --json-dir data/mlvu/json --videos data/mlvu/video \
  --per-task 6 --delays 0 --output runs/manifests/mlvu.json
python scripts/run_mlvu.py preflight --manifest runs/manifests/mlvu.json
python scripts/run_mlvu.py run --manifest runs/manifests/mlvu.json \
  --backbones qwen2_vl_7b --output-dir runs/mlvu
python scripts/run_mlvu.py run --manifest runs/manifests/mlvu.json \
  --backbones qwen25_vl_7b --max-per-task 3 --output-dir runs/mlvu
python scripts/run_mlvu.py analyze --output-dir runs/mlvu
```

## LLaVA-OneVision and ablations

Use the duration cache from the OVO-Bench step. Here the manifest builder filters questions before inference and requires enough footage for the longest delay. The benchmark names refer to the original sample sizes. Check the actual counts from your manifests.

```bash
python -m attention_prototype.delayed_query_manifests ovo \
  --annotations data/ovo/annotations.json --durations runs/durations.json --videos data/ovo/videos \
  --delays 0 60 150 300 --audit-mode strict --output runs/manifests/ovo_delay.json
python -m attention_prototype.delayed_query_manifests rvs-ego \
  --qa data/rvs_ego/test_qa_ego4d.json --rvs-ego-json data/rvs_ego/rvs_ego.json \
  --frames data/rvs_ego/frames --audit-mode strict --delays 0 300 600 1200 1800 \
  --output runs/manifests/ego_delay.json
python scripts/run_llava.py run --benchmark ovo_59q \
  --manifest runs/manifests/ovo_delay.json --output-dir runs/llava
python scripts/run_llava.py run --benchmark rvs_ego_36q \
  --manifest runs/manifests/ego_delay.json --output-dir runs/llava
python scripts/run_llava.py aggregate --output-dir runs/llava \
  --manifests ovo_59q=runs/manifests/ovo_delay.json rvs_ego_36q=runs/manifests/ego_delay.json
```

The RVS-Ego run evaluates five conditions at 0.5 fps. It compares SWA and full ProtoKV with three variants, each of which removes one component. Removing the bias during both ingestion and answering is a separate experiment from changing the bias only at query time.

## Implementation choices and sensitivity

The variant runner uses the filtered OVO manifest above. It tests alternatives for position and time handling, slot reuse, distances, attention sinks and mass weighting. The distance audit can be expensive. Add `--no-l2-audit` to skip it.

```bash
python scripts/run_variants.py eval --dataset-name ovo --manifest runs/manifests/ovo_delay.json \
  --budget-tokens 4000 --align-ovo-prompt --fps 1 --output-dir runs/variants/ovo
python scripts/run_variants.py analyze --run-root runs/variants --ovo-dir runs/variants/ovo
```

The sensitivity sweep uses the three-type RVS manifests. The first command only prints the 31 planned jobs. The remaining commands perform inference, grading and analysis.

```bash
python scripts/run_sensitivity.py plan
python scripts/run_sensitivity.py run \
  --manifest-rvs-ego runs/manifests/rvs_ego_3type_official_flash_vstream.json \
  --manifest-rvs-movie runs/manifests/rvs_movie_3type_official_flash_vstream.json \
  --protocol official_3type --raw-token-cap-mode paper_49920 --max-new-tokens 64 \
  --output-dir runs/sensitivity
python scripts/run_sensitivity.py judge --run-dirs runs/sensitivity \
  --output-cache runs/sensitivity/judge.json
python scripts/run_sensitivity.py analyze --run-dirs runs/sensitivity \
  --judge-cache runs/sensitivity/judge.json --output-dir runs/sensitivity/summary
```

## Upstream references

The [alignment helpers](../src/attention_prototype/paper_eval_alignment.py) record the source files and revisions used to check the evaluation protocols.

- [OVO-Bench](https://github.com/JoeLeelyf/OVO-Bench/tree/c34093f9a072d93f9e1c6b923446dfba71f4528e) provides the OVO tasks, prompt and scoring rules.
- [InfiniPot-V](https://github.com/aiha-lab/InfiniPot-V/tree/81a4dbe2e74660a8148cc2a6cee1148a9a268479) provides reference preprocessing and SWA settings.
- [Flash-VStream](https://github.com/IVGSZ/Flash-VStream/tree/8f6bde2f397f4846505df4d03364d97617fc02ee) provides the RVS evaluation format and grading rubric.
- [MLVU](https://github.com/JUNJIE99/MLVU/tree/bc1a68d1efbcdb949a20a83677e1e8b4ec9f3e79) provides the offline tasks and multiple-choice prompts.

Use the data, model weights and third-party materials under their respective providers’ terms.
