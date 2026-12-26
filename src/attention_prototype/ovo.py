"""OVO-Bench prompts, frame extraction and input hashes."""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

OFFICIAL_REVISION = "c34093f9a072d93f9e1c6b923446dfba71f4528e"
ANNOTATION_URL = (
    "https://raw.githubusercontent.com/JoeLeelyf/OVO-Bench/"
    f"{OFFICIAL_REVISION}/data/ovo_bench_new.json"
)
TASKS = {
    "backward": {"EPM", "ASI", "HLD"},
    "realtime": {"OCR", "ACR", "ATR", "STU", "FPD", "OJR"},
}
# Match constant.py BR_PROMPT_TEMPLATE and utils/OVOBench.py build_prompt.
PROMPT_TEMPLATE = """
Question: {}
Options:
{}

Respond only with the letter corresponding to your chosen option (e.g., A, B, C).
Do not include any additional text or explanation in your response.
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def category_for(task: str) -> str:
    for category, tasks in TASKS.items():
        if task in tasks:
            return category
    raise ValueError(f"Unsupported OVO task: {task}; forward tasks are not implemented")


def render_question(record: dict, *, exact_official_whitespace: bool = False) -> tuple[str, str]:
    category_for(record["task"])
    options = record.get("options")
    answer_index = record.get("gt")
    if not isinstance(options, list) or not 2 <= len(options) <= 26:
        raise ValueError("Expected 2–26 multiple-choice options")
    if any(not isinstance(option, str) or not option.strip() for option in options):
        raise ValueError("Options must be nonempty strings")
    if (not isinstance(answer_index, int) or isinstance(answer_index, bool)
            or not 0 <= answer_index < len(options)):
        raise ValueError("gt must be a zero-based option index")
    question = record.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Expected a nonempty question")
    formatted = "; ".join(f"{chr(65 + i)}. {option}" for i, option in enumerate(options)) + ";"
    template = PROMPT_TEMPLATE
    if exact_official_whitespace:
        template = template.replace("(e.g., A, B, C).\n", "(e.g., A, B, C). \n")
    return template.format(question, formatted), chr(65 + answer_index)


def select_records(
    annotations: list[dict], *, per_category: int = 3,
    min_query_seconds: float = 10.0, max_query_seconds: float = 60.0,
    ids: list[int] | None = None, tasks: list[str] | None = None,
) -> list[dict]:
    """Select by timestamps/IDs only, never by answers or model predictions."""
    if not isinstance(annotations, list):
        raise ValueError("Expected the official flat annotation list")
    seen = set()
    eligible = []
    for record in annotations:
        record_id = record["id"]
        if record_id in seen:
            raise ValueError(f"Duplicate annotation ID: {record_id}")
        seen.add(record_id)
        if record.get("task") not in set.union(*TASKS.values()):
            continue
        query_time = float(record["realtime"])
        if not math.isfinite(query_time) or query_time < 0:
            raise ValueError(f"Invalid question time for {record_id}")
        eligible.append(record)
    if ids is not None and tasks is not None:
        raise ValueError("Choose explicit IDs or task-stratified selection, not both")
    if ids is not None:
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Explicit IDs must be nonempty and unique")
        by_id = {record["id"]: record for record in eligible}
        if any(record_id not in by_id for record_id in ids):
            raise ValueError("Requested IDs are missing or belong to unsupported tasks")
        return [by_id[record_id] for record_id in ids]
    if per_category < 1 or not 0 <= min_query_seconds <= max_query_seconds:
        raise ValueError("Invalid subset size or question-time bounds")
    if tasks is not None:
        if not tasks or len(set(tasks)) != len(tasks):
            raise ValueError("Task list must be nonempty and unique")
        selected = []
        for task in tasks:
            category_for(task)
            candidates = sorted(
                (record for record in eligible if record["task"] == task
                 and min_query_seconds <= float(record["realtime"]) <= max_query_seconds),
                key=lambda record: (float(record["realtime"]), record["id"]),
            )
            if not candidates:
                raise ValueError(f"No eligible records for task {task}")
            selected.append(candidates[0])
        return selected
    selected = []
    for category, tasks in TASKS.items():
        candidates = sorted(
            (record for record in eligible if record["task"] in tasks
             and min_query_seconds <= float(record["realtime"]) <= max_query_seconds),
            key=lambda record: (float(record["realtime"]), record["id"]),
        )
        if len(candidates) < per_category:
            raise ValueError(f"Only {len(candidates)} eligible {category} records")
        selected.extend(candidates[:per_category])
    return selected


def sample_indices(
    timestamps: list[float], query_seconds: float, *, fps: float = 1.0,
    max_frames: int | None = None,
) -> list[int]:
    """Choose the latest decoded frame at or before each target timestamp.

    An optional frame cap spreads targets over the entire observed prefix. The
    question endpoint is always a target, including for nonintegral timestamps.
    Actual presentation timestamps, rather than requested seek times, are used
    to reject future frames.
    """
    if not timestamps or any(not math.isfinite(t) for t in timestamps):
        raise ValueError("Expected finite frame timestamps")
    if any(b < a for a, b in zip(timestamps, timestamps[1:])) or timestamps[0] < 0:
        raise ValueError("Frame timestamps must be nonnegative and monotonic")
    if not math.isfinite(query_seconds) or query_seconds < timestamps[0]:
        raise ValueError("No frame is available before the question")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    if max_frames is not None and (not isinstance(max_frames, int) or max_frames < 2):
        raise ValueError("max_frames must be at least two to preserve both prefix endpoints")
    targets = [i / fps for i in range(math.floor(query_seconds * fps) + 1)]
    if not math.isclose(targets[-1], query_seconds, abs_tol=1e-9):
        targets.append(query_seconds)
    if max_frames is not None and len(targets) > max_frames:
        targets = [query_seconds * i / (max_frames - 1) for i in range(max_frames)]
    indices = sorted({bisect.bisect_right(timestamps, target) - 1 for target in targets})
    indices = [index for index in indices if index >= 0]
    if not indices or any(timestamps[index] > query_seconds for index in indices):
        raise ValueError("Sampling produced no causal frames")
    return indices


def _run_json(command: list[str]) -> dict:
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


@lru_cache(maxsize=1)
def _sync_flags() -> tuple[str, str]:
    # Ubuntu's older ffmpeg supports -vsync, while current versions use
    # -fps_mode. Both passthrough modes preserve the selected frame count.
    result = subprocess.run(["ffmpeg", "-hide_banner", "-h", "full"],
                            check=True, capture_output=True, text=True)
    return ("-fps_mode", "passthrough") if "-fps_mode" in result.stdout else ("-vsync", "0")


def extract_frames(
    video: Path, output_dir: Path, query_seconds: float, *, fps: float = 1.0,
    max_frames: int | None = None, allow_query_after_end: bool = False,
    sampling: str = "timestamp_targets",
) -> tuple[list[Path], list[float], dict]:
    for executable in ("ffmpeg", "ffprobe"):
        if shutil.which(executable) is None:
            raise RuntimeError(f"{executable} is required to prepare OVO videos")
    probe = _run_json([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=start_time,duration,avg_frame_rate:format=duration", "-of", "json", str(video),
    ])
    if len(probe.get("streams", [])) != 1:
        raise ValueError(f"Expected one selected video stream: {video}")
    stream = probe["streams"][0]
    duration_source = "video_stream" if "duration" in stream else "container"
    duration = float(stream.get("duration", probe.get("format", {}).get("duration", "nan")))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid video duration {duration}: {video}")
    if not math.isfinite(query_seconds) or query_seconds < 0:
        raise ValueError("Question time must be finite and nonnegative")
    if not allow_query_after_end and duration + 0.001 < query_seconds:
        raise ValueError(f"Video ends at {duration}s before the {query_seconds}s question: {video}")
    sampling_end = min(query_seconds, duration) if allow_query_after_end else query_seconds
    start_time = float(stream.get("start_time", 0))
    # Probe a short extra interval only to establish frame timestamps. No frame
    # after sampling_end is ever selected or provided to the model. If the
    # annotation is later than the available video, the optional clamp retains
    # the whole available prefix and creates no repeated/padded frames.
    frames = _run_json([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals",
        f"%+{sampling_end + 1.0:.9f}", "-show_frames", "-show_entries",
        "frame=best_effort_timestamp_time", "-of", "json", str(video),
    ])["frames"]
    timestamps = [max(0.0, float(frame["best_effort_timestamp_time"]) - start_time)
                  for frame in frames]
    sampling_metadata = {"sampling": sampling}
    if sampling == "qwen_video":
        # Qwen smart_nframes: choose an even count at the requested fps, then
        # spread indices uniformly across the available prefix. No future
        # frame may enter the eligible prefix, even when decoding extra PTS.
        eligible = bisect.bisect_right(timestamps, sampling_end)
        source_fps = float(Fraction(stream["avg_frame_rate"]))
        if eligible < 1 or not math.isfinite(source_fps) or source_fps <= 0 or fps <= 0:
            raise ValueError("No valid video prefix or frame rate")
        count = int(min(max(eligible / source_fps * fps, 4), max_frames or 768, eligible))
        count = max(1, count // 2 * 2)
        indices = [round(i * (eligible - 1) / (count - 1)) for i in range(count)] if count > 1 else [0]
        sampling_metadata.update(source_fps=source_fps, eligible_source_frames=eligible,
                                 sample_fps=count / eligible * source_fps)
    elif sampling == "timestamp_targets":
        indices = sample_indices(timestamps, sampling_end, fps=fps, max_frames=max_frames)
    else:
        raise ValueError(f"Unknown sampling rule: {sampling}")
    output_dir.mkdir(parents=True, exist_ok=True)
    # Use exact decoded frame indices, not approximate input-side seeking.
    expression = "+".join(f"eq(n\\,{index})" for index in indices)
    with tempfile.TemporaryDirectory(prefix="extract-", dir=output_dir) as temporary:
        temporary = Path(temporary)
        subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(video), "-map", "0:v:0", "-vf", f"select={expression}",
            *_sync_flags(), "-frames:v", str(len(indices)),
            "-start_number", "0", str(temporary / "frame-%06d.png"),
        ], check=True, capture_output=True)
        extracted = [temporary / f"frame-{index:06d}.png" for index in range(len(indices))]
        if any(not path.is_file() for path in extracted):
            raise RuntimeError(f"Frame extraction was incomplete for {video}")
        paths = [output_dir / path.name for path in extracted]
        for source, destination in zip(extracted, paths):
            source.replace(destination)
    return paths, [timestamps[index] for index in indices], {
        **sampling_metadata,
        "duration_seconds": duration, "duration_source": duration_source,
        "stream_start_seconds": start_time, "sampling_end_seconds": sampling_end,
        "question_time_seconds": query_seconds,
        "query_after_video_end_seconds": max(0.0, query_seconds - duration),
        "end_policy": "clamp_to_available_video_end_no_padding" if allow_query_after_end else "reject_question_after_video_end",
        "decoded_frame_indices": indices,
    }
