from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm.auto import tqdm


VIDEO_KEYS = {
    "head_left": "observation.images.head_left",
    "head_right": "observation.images.head_right",
    "wrist_left": "observation.images.wrist_left",
    "wrist_right": "observation.images.wrist_right",
    "tactile_deform": "observation.images.tactile_deform",
    "tactile_raw": "observation.images.tactile_raw",
}

REQUIRED_VIDEO_NAMES = [
    "head_left",
    "head_right",
    "wrist_left",
    "wrist_right",
    "tactile_deform",
    "tactile_raw",
]
FPS_DEFAULT = 30.0

NUMERIC_COLUMNS = [
    "observation.state",
    "action",
    "observation.state.joint_torque",
    "observation.tactile",
    "timestamp",
    "frame_index",
    "episode_index",
    "task_index",
]

ARRAY_EXPORT_MAPPINGS: tuple[tuple[str, str], ...] = (
    ("state_65d.npy", "observation.state"),
    ("action_65d.npy", "action"),
    ("joint_torque_65d.npy", "observation.state.joint_torque"),
    ("tactile_60d.npy", "observation.tactile"),
    ("timestamps.npy", "timestamp"),
    ("frame_index.npy", "frame_index"),
    ("episode_index.npy", "episode_index"),
    ("task_index.npy", "task_index"),
)

FIXED_EPISODE_PROGRESS_STEPS = 4  # read parquet, labels, embeddings, meta
WORKER_PROGRESS_STATE = threading.local()
PROGRESS_FILE_LOCK = threading.Lock()


@dataclass(frozen=True)
class EpisodeRecord:
    source_season: str
    season_root: Path
    lerobot_root: Path
    episode_index: int
    length: int
    data_chunk_index: int
    data_file_index: int
    video_info: dict[str, dict[str, Any]]

    @property
    def episode_uid(self) -> str:
        return f"{self.source_season}__episode_{self.episode_index:06d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert the season-wise Sharpa/LeRobot origami dataset into an episode-centric "
            "processed dataset layout for VLA/checkpoint-planner training."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="Path to SourceDataset, e.g. E:/Robot-Origami-Challenge/SourceDataset",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Output processed dataset root.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=None,
        help="Number of episodes to sample. If omitted, all discovered episodes are exported.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sampling-strategy",
        choices=("uniform_seasons", "random"),
        default="uniform_seasons",
        help=(
            "Sampling used when --num-episodes is set. uniform_seasons samples round-robin "
            "across seasons and randomly within each season, without repeats."
        ),
    )
    parser.add_argument(
        "--selected-head-left-folder",
        type=Path,
        default=None,
        help=(
            "Optional folder containing manually selected head_left MP4s. When provided, "
            "the script matches those filenames to SourceDataset episodes and exports exactly those episodes."
        ),
    )
    parser.add_argument(
        "--split",
        choices=("none", "episode_random"),
        default="none",
        help="Optionally create train/val/test episode-list files.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.0)
    parser.add_argument(
        "--video-codec",
        choices=("copy", "h264"),
        default="copy",
        help=(
            "copy uses ffmpeg stream-copy clipping, which is fast and avoids re-encoding; "
            "h264 re-encodes with libx264 CRF 18 for broad compatibility."
        ),
    )
    parser.add_argument(
        "--copy-videos",
        action="store_true",
        help="Backward-compatible alias for --video-codec copy.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help=(
            "Number of episodes to process in parallel. Use 1 for nested per-video tqdm bars; "
            "use 2-4 for faster export if disk and ffmpeg can keep up. Multi-worker runs show "
            "a shared overall ETA plus one current-episode progress bar per worker."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing episode folders.",
    )
    return parser.parse_args()


def safe_name(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.=-]+", "_", text)
    return text.strip("_")


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def current_worker_id() -> str:
    return f"{os.getpid()}_{threading.get_ident()}"


def write_progress_snapshot(progress_dir: Path, snapshot: dict[str, Any]) -> None:
    progress_dir.mkdir(parents=True, exist_ok=True)
    worker_id = str(snapshot["worker_id"])
    progress_path = progress_dir / f"worker_{worker_id}.json"
    temp_path = progress_dir / f"worker_{worker_id}.tmp"
    with PROGRESS_FILE_LOCK:
        temp_path.write_text(json.dumps(snapshot), encoding="utf-8")
        temp_path.replace(progress_path)


def emit_progress(progress_target: Path | str | None, event: str, **payload: Any) -> None:
    if progress_target is None:
        return
    progress_dir = Path(progress_target)
    worker_id = current_worker_id()
    progress_state = getattr(WORKER_PROGRESS_STATE, "value", None)

    if event == "episode_start":
        progress_state = {
            "worker_id": worker_id,
            "episode_uid": str(payload["episode_uid"]),
            "total": max(1, int(payload.get("total", 1))),
            "completed": 0,
            "stage": str(payload.get("stage", "start")),
            "item": payload.get("item"),
            "status": "active",
        }
    else:
        if progress_state is None:
            progress_state = {
                "worker_id": worker_id,
                "episode_uid": str(payload.get("episode_uid", "?")),
                "total": max(1, int(payload.get("total", 1))),
                "completed": 0,
                "stage": "start",
                "item": None,
                "status": "active",
            }
        progress_state["worker_id"] = worker_id
        progress_state["episode_uid"] = str(payload.get("episode_uid", progress_state["episode_uid"]))
        if event == "episode_step":
            progress_state["completed"] = min(
                int(progress_state["total"]),
                int(progress_state["completed"]) + max(1, int(payload.get("delta", 1))),
            )
            progress_state["stage"] = str(payload.get("stage", progress_state["stage"]))
            progress_state["item"] = payload.get("item")
        elif event == "episode_done":
            progress_state["completed"] = int(progress_state["total"])
            progress_state["stage"] = str(payload.get("status", "done"))
            progress_state["item"] = None
            progress_state["status"] = str(payload.get("status", "done"))
        elif event == "episode_error":
            progress_state["stage"] = str(payload.get("status", "error"))
            progress_state["item"] = None
            progress_state["status"] = str(payload.get("status", "error"))

    WORKER_PROGRESS_STATE.value = progress_state
    write_progress_snapshot(progress_dir, progress_state)


def shorten_progress_label(text: str, max_length: int = 48) -> str:
    if len(text) <= max_length:
        return text
    return f"...{text[-(max_length - 3):]}"


def find_lerobot_v3_seasons(source_root: Path) -> list[Path]:
    return sorted(p for p in source_root.glob("season_*") if (p / "lerobot3.0" / "meta" / "info.json").exists())


def read_episodes_table(lerobot_root: Path) -> pd.DataFrame:
    parquet_files = sorted((lerobot_root / "meta" / "episodes").glob("chunk-*/*.parquet"))
    if parquet_files:
        return pd.concat([pd.read_parquet(path) for path in parquet_files], ignore_index=True)

    jsonl_path = lerobot_root / "meta" / "episodes.jsonl"
    if jsonl_path.exists():
        rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return pd.DataFrame(rows)

    raise FileNotFoundError(f"No episodes parquet/jsonl found under {lerobot_root / 'meta'}")


def get_int(row: pd.Series, *names: str, default: int = 0) -> int:
    for name in names:
        if name in row and not pd.isna(row[name]):
            return int(row[name])
    return default


def get_float(row: pd.Series, name: str, default: float = 0.0) -> float:
    if name in row and not pd.isna(row[name]):
        return float(row[name])
    return default


def discover_episodes(source_root: Path) -> list[EpisodeRecord]:
    records: list[EpisodeRecord] = []
    seasons = find_lerobot_v3_seasons(source_root)
    for season_root in tqdm(seasons, desc="Stage 1/5 discover seasons", unit="season", dynamic_ncols=True):
        source_season = season_root.name
        lerobot_root = season_root / "lerobot3.0"
        episodes = read_episodes_table(lerobot_root)

        for _, row in episodes.iterrows():
            video_info: dict[str, dict[str, Any]] = {}
            for short_name, video_key in VIDEO_KEYS.items():
                prefix = f"videos/{video_key}"
                if f"{prefix}/chunk_index" not in row:
                    continue
                video_info[short_name] = {
                    "video_key": video_key,
                    "chunk_index": get_int(row, f"{prefix}/chunk_index"),
                    "file_index": get_int(row, f"{prefix}/file_index"),
                    "from_timestamp": get_float(row, f"{prefix}/from_timestamp"),
                    "to_timestamp": get_float(row, f"{prefix}/to_timestamp"),
                }

            records.append(
                EpisodeRecord(
                    source_season=source_season,
                    season_root=season_root,
                    lerobot_root=lerobot_root,
                    episode_index=get_int(row, "episode_index"),
                    length=get_int(row, "length", "episode_length", "num_frames"),
                    data_chunk_index=get_int(row, "data/chunk_index", "data/chunk_idx"),
                    data_file_index=get_int(row, "data/file_index", "data/file_idx"),
                    video_info=video_info,
                )
            )
    return records


def select_episodes(
    records: list[EpisodeRecord],
    num_episodes: int | None,
    seed: int,
    sampling_strategy: str,
) -> list[EpisodeRecord]:
    if num_episodes is None or num_episodes >= len(records):
        return sorted(records, key=lambda r: (r.source_season, r.episode_index))

    rng = random.Random(seed)
    if sampling_strategy == "random":
        sampled = rng.sample(records, num_episodes)
        return sorted(sampled, key=lambda r: (r.source_season, r.episode_index))

    by_season: dict[str, list[EpisodeRecord]] = {}
    for record in records:
        by_season.setdefault(record.source_season, []).append(record)

    seasons = sorted(by_season)
    rng.shuffle(seasons)
    for season in seasons:
        rng.shuffle(by_season[season])

    selected: list[EpisodeRecord] = []
    used: set[tuple[str, int]] = set()
    while len(selected) < num_episodes:
        made_progress = False
        for season in seasons:
            while by_season[season]:
                candidate = by_season[season].pop()
                key = (candidate.source_season, candidate.episode_index)
                if key in used:
                    continue
                selected.append(candidate)
                used.add(key)
                made_progress = True
                break
            if len(selected) >= num_episodes:
                break
        if not made_progress:
            break

    return sorted(selected, key=lambda r: (r.source_season, r.episode_index))


def parse_selected_head_left_filename(path: Path) -> tuple[str, int]:
    stem = path.stem
    marker = "__episode_"
    if marker not in stem:
        raise ValueError(f"Cannot parse episode filename: {path.name}")
    season = stem.split(marker, 1)[0]
    rest = stem.split(marker, 1)[1]
    episode_text = rest.split("__", 1)[0]
    return season, int(episode_text)


def select_episodes_from_head_left_folder(records: list[EpisodeRecord], folder: Path) -> list[EpisodeRecord]:
    if not folder.exists():
        raise FileNotFoundError(folder)
    requested_files = sorted(folder.glob("*.mp4"))
    if not requested_files:
        raise FileNotFoundError(f"No .mp4 files found in {folder}")

    by_key = {(record.source_season, record.episode_index): record for record in records}
    selected: list[EpisodeRecord] = []
    missing: list[str] = []
    seen: set[tuple[str, int]] = set()

    for file_path in tqdm(
        requested_files,
        desc="Stage 2/5 match selected head_left videos",
        unit="video",
        dynamic_ncols=True,
    ):
        key = parse_selected_head_left_filename(file_path)
        if key in seen:
            continue
        seen.add(key)
        record = by_key.get(key)
        if record is None:
            missing.append(file_path.name)
            continue
        selected.append(record)

    if missing:
        preview = "\n".join(missing[:10])
        more = "" if len(missing) <= 10 else f"\n... and {len(missing) - 10} more"
        raise ValueError(f"Could not match {len(missing)} selected videos to SourceDataset episodes:\n{preview}{more}")

    return sorted(selected, key=lambda r: (r.source_season, r.episode_index))

def parquet_path_for_episode(record: EpisodeRecord) -> Path:
    return record.lerobot_root / "data" / f"chunk-{record.data_chunk_index:03d}" / f"file-{record.data_file_index:03d}.parquet"


def video_path_for_episode(record: EpisodeRecord, short_name: str) -> Path:
    info = record.video_info[short_name]
    return (
        record.lerobot_root
        / "videos"
        / info["video_key"]
        / f"chunk-{int(info['chunk_index']):03d}"
        / f"file-{int(info['file_index']):03d}.mp4"
    )


def read_episode_numeric(record: EpisodeRecord) -> pd.DataFrame:
    path = parquet_path_for_episode(record)
    if not path.exists():
        raise FileNotFoundError(path)

    available_columns = set(pq.ParquetFile(path).schema_arrow.names)
    columns = [col for col in NUMERIC_COLUMNS if col in available_columns]
    if "episode_index" not in columns:
        raise KeyError(f"'episode_index' column is required in {path}")
    if "frame_index" not in columns:
        raise KeyError(f"'frame_index' column is required in {path}")

    table = pd.read_parquet(path, columns=columns)
    return table[table["episode_index"] == record.episode_index].sort_values("frame_index").reset_index(drop=True)


def save_numpy_array(path: Path, values: Any, dtype: np.dtype | str | None = None) -> None:
    arr = np.asarray(values, dtype=dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)


def count_episode_progress_steps(record: EpisodeRecord, episode_df: pd.DataFrame) -> int:
    available_array_steps = sum(1 for _, column in ARRAY_EXPORT_MAPPINGS if column in episode_df.columns)
    available_video_steps = sum(1 for short_name in REQUIRED_VIDEO_NAMES if short_name in record.video_info)
    return FIXED_EPISODE_PROGRESS_STEPS + available_array_steps + available_video_steps


def estimate_episode_progress_steps(
    record: EpisodeRecord,
    output_root: Path,
    overwrite: bool,
    schema_cache: dict[Path, set[str]],
) -> int:
    episode_dir = output_root / "episodes" / safe_name(record.episode_uid)
    if episode_dir.exists() and not overwrite and (episode_dir / "meta.json").exists():
        return 1

    parquet_path = parquet_path_for_episode(record)
    columns = schema_cache.get(parquet_path)
    if columns is None:
        columns = set(pq.ParquetFile(parquet_path).schema_arrow.names)
        schema_cache[parquet_path] = columns

    available_array_steps = sum(1 for _, column in ARRAY_EXPORT_MAPPINGS if column in columns)
    available_video_steps = sum(1 for short_name in REQUIRED_VIDEO_NAMES if short_name in record.video_info)
    return FIXED_EPISODE_PROGRESS_STEPS + available_array_steps + available_video_steps


def export_numeric_arrays(
    record: EpisodeRecord,
    episode_df: pd.DataFrame,
    arrays_dir: Path,
    show_progress: bool,
    progress_queue: Any | None = None,
) -> dict[str, str]:
    outputs: dict[str, str] = {}
    iterator = tqdm(
        ARRAY_EXPORT_MAPPINGS,
        desc=f"{record.episode_uid} arrays",
        unit="array",
        leave=False,
        position=1,
        dynamic_ncols=True,
        disable=not show_progress,
    )
    for filename, column in iterator:
        if column not in episode_df.columns:
            continue
        out_path = arrays_dir / filename
        if column.startswith("observation.") or column == "action":
            values = np.asarray(episode_df[column].tolist(), dtype=np.float32)
        elif column == "timestamp":
            values = episode_df[column].to_numpy(dtype=np.float32)
        else:
            values = episode_df[column].to_numpy(dtype=np.int64)
        save_numpy_array(out_path, values)
        outputs[filename[:-4]] = str(out_path.relative_to(arrays_dir.parent))
        emit_progress(
            progress_queue,
            "episode_step",
            episode_uid=record.episode_uid,
            stage="arrays",
            item=filename,
            delta=1,
        )
    return outputs


def export_video_clip(source_video: Path, output_video: Path, from_timestamp: float, to_timestamp: float, codec: str) -> None:
    output_video.parent.mkdir(parents=True, exist_ok=True)
    duration = to_timestamp - from_timestamp
    if duration <= 0:
        duration = 0.0

    if codec == "copy":
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{from_timestamp:.6f}",
            "-i",
            str(source_video),
            "-an",
            "-c:v",
            "copy",
        ]
        if duration > 0:
            command.extend(["-t", f"{duration:.6f}"])
        command.append(str(output_video))
    else:
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{from_timestamp:.6f}",
            "-i",
            str(source_video),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]
        if duration > 0:
            command.extend(["-t", f"{duration:.6f}"])
        command.append(str(output_video))
    subprocess.run(command, check=True)


def export_videos(
    record: EpisodeRecord,
    videos_dir: Path,
    args: argparse.Namespace,
    show_progress: bool,
    progress_queue: Any | None = None,
) -> dict[str, str]:
    exported: dict[str, str] = {}
    codec = "copy" if args.copy_videos else args.video_codec
    video_names = list(REQUIRED_VIDEO_NAMES)

    iterator = tqdm(
        video_names,
        desc=f"{record.episode_uid} videos",
        unit="video",
        leave=False,
        position=1,
        dynamic_ncols=True,
        disable=not show_progress,
    )
    for short_name in iterator:
        if short_name not in record.video_info:
            continue
        info = record.video_info[short_name]
        source_video = video_path_for_episode(record, short_name)
        if not source_video.exists():
            raise FileNotFoundError(source_video)
        output_video = videos_dir / f"{short_name}.mp4"
        from_timestamp = float(info["from_timestamp"])
        to_timestamp = float(info["to_timestamp"])
        if to_timestamp <= from_timestamp and record.length > 0:
            to_timestamp = from_timestamp + (record.length / FPS_DEFAULT)
        export_video_clip(
            source_video=source_video,
            output_video=output_video,
            from_timestamp=from_timestamp,
            to_timestamp=to_timestamp,
            codec=codec,
        )
        exported[short_name] = str(output_video.relative_to(videos_dir.parent))
        emit_progress(
            progress_queue,
            "episode_step",
            episode_uid=record.episode_uid,
            stage="videos",
            item=short_name,
            delta=1,
        )
    return exported


def empty_labels(labels_dir: Path) -> dict[str, str]:
    labels_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = labels_dir / "checkpoints.json"
    recovery_path = labels_dir / "recovery_labels.json"
    if not checkpoint_path.exists():
        checkpoint_path.write_text(
            json.dumps({"schema_version": "1.0", "segments": [], "labels": []}, indent=2),
            encoding="utf-8",
        )
    if not recovery_path.exists():
        recovery_path.write_text(
            json.dumps({"schema_version": "1.0", "segments": []}, indent=2),
            encoding="utf-8",
        )
    return {
        "checkpoints": str(checkpoint_path.relative_to(labels_dir.parent)),
        "recovery_labels": str(recovery_path.relative_to(labels_dir.parent)),
    }


def create_embedding_placeholders(embeddings_dir: Path) -> dict[str, str]:
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    readme = embeddings_dir / "README.md"
    if not readme.exists():
        readme.write_text(
            "# Embeddings\n\n"
            "This folder is intentionally left empty by dataset preprocessing.\n"
            "Populate it later with DINO/OOI/wrist embeddings as needed.\n",
            encoding="utf-8",
        )
    return {"folder": str(embeddings_dir.name)}


def write_episode_meta(
    record: EpisodeRecord,
    episode_dir: Path,
    episode_df: pd.DataFrame,
    videos: dict[str, str],
    arrays: dict[str, str],
    labels: dict[str, str],
    embeddings: dict[str, str],
) -> dict[str, Any]:
    meta = {
        "episode_uid": safe_name(record.episode_uid),
        "source_season": record.source_season,
        "source_lerobot_version": "lerobot3.0",
        "source_episode_index": record.episode_index,
        "fps": FPS_DEFAULT,
        "num_frames": int(len(episode_df)),
        "duration_sec": float(len(episode_df) / FPS_DEFAULT),
        "source": {
            "season_root": str(record.season_root),
            "lerobot_root": str(record.lerobot_root),
            "parquet": str(parquet_path_for_episode(record)),
            "video_info": record.video_info,
        },
        "modalities": {
            "videos": videos,
            "arrays": arrays,
            "labels": labels,
            "embeddings": embeddings,
        },
    }
    (episode_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def write_dataset_metadata(output_root: Path, metas: list[dict[str, Any]]) -> None:
    metadata_dir = output_root / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "episode_uid": meta["episode_uid"],
                "source_season": meta["source_season"],
                "source_episode_index": meta["source_episode_index"],
                "num_frames": meta["num_frames"],
                "duration_sec": meta["duration_sec"],
                "episode_dir": str(Path("episodes") / meta["episode_uid"]),
            }
            for meta in metas
        ]
    ).to_parquet(metadata_dir / "episodes.parquet", index=False)

    schema = {
        "videos": {
            "head_left": "480x480 RGB MP4",
            "head_right": "480x480 RGB MP4",
            "wrist_left": "480x480 RGB MP4",
            "wrist_right": "480x480 RGB MP4",
            "tactile_deform": "optional 480x1200 RGB MP4",
            "tactile_raw": "optional 480x1600 RGB MP4",
        },
        "arrays": {
            "state_65d": "float32 [T, 65]",
            "action_65d": "float32 [T, 65]",
            "joint_torque_65d": "float32 [T, 65]",
            "tactile_60d": "float32 [T, 60]",
            "timestamps": "float32 [T]",
            "frame_index": "int64 [T]",
            "episode_index": "int64 [T]",
            "task_index": "int64 [T]",
        },
        "labels": {
            "checkpoints": "JSON temporal checkpoint segments; empty template if unavailable",
            "recovery_labels": "JSON recovery segments; empty template if unavailable",
        },
        "embeddings": "Placeholder folder; populated by later embedding extraction.",
    }
    (metadata_dir / "feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")


def write_splits(output_root: Path, metas: list[dict[str, Any]], args: argparse.Namespace) -> None:
    if args.split == "none":
        return
    rng = random.Random(args.seed)
    episode_uids = [meta["episode_uid"] for meta in metas]
    rng.shuffle(episode_uids)
    n_total = len(episode_uids)
    n_test = int(round(n_total * args.test_ratio))
    n_val = int(round(n_total * args.val_ratio))
    test = episode_uids[:n_test]
    val = episode_uids[n_test : n_test + n_val]
    train = episode_uids[n_test + n_val :]
    metadata_dir = output_root / "metadata"
    (metadata_dir / "train_episodes.json").write_text(json.dumps(train, indent=2), encoding="utf-8")
    (metadata_dir / "val_episodes.json").write_text(json.dumps(val, indent=2), encoding="utf-8")
    (metadata_dir / "test_episodes.json").write_text(json.dumps(test, indent=2), encoding="utf-8")


def process_episode(
    record: EpisodeRecord,
    output_root: Path,
    args: argparse.Namespace,
    progress_queue: Any | None = None,
) -> dict[str, Any]:
    episode_dir = output_root / "episodes" / safe_name(record.episode_uid)
    try:
        if episode_dir.exists() and args.overwrite:
            shutil.rmtree(episode_dir)
        if episode_dir.exists() and (episode_dir / "meta.json").exists():
            emit_progress(
                progress_queue,
                "episode_start",
                episode_uid=record.episode_uid,
                total=1,
                stage="reuse existing meta",
            )
            emit_progress(
                progress_queue,
                "episode_step",
                episode_uid=record.episode_uid,
                stage="reuse existing meta",
                delta=1,
            )
            meta = load_json(episode_dir / "meta.json")
            emit_progress(progress_queue, "episode_done", episode_uid=record.episode_uid, status="cached")
            return meta

        episode_dir.mkdir(parents=True, exist_ok=True)
        episode_df = read_episode_numeric(record)
        emit_progress(
            progress_queue,
            "episode_start",
            episode_uid=record.episode_uid,
            total=count_episode_progress_steps(record, episode_df),
            stage="read parquet",
        )
        emit_progress(
            progress_queue,
            "episode_step",
            episode_uid=record.episode_uid,
            stage="read parquet",
            delta=1,
        )
        if len(episode_df) != record.length:
            tqdm.write(
                f"Warning: {record.episode_uid} metadata length={record.length}, numeric rows={len(episode_df)}"
            )

        show_nested_progress = int(getattr(args, "num_workers", 1)) == 1 and progress_queue is None
        videos = export_videos(
            record,
            episode_dir / "videos",
            args,
            show_progress=show_nested_progress,
            progress_queue=progress_queue,
        )
        arrays = export_numeric_arrays(
            record,
            episode_df,
            episode_dir / "arrays",
            show_progress=show_nested_progress,
            progress_queue=progress_queue,
        )
        labels = empty_labels(episode_dir / "labels")
        emit_progress(progress_queue, "episode_step", episode_uid=record.episode_uid, stage="labels", delta=1)
        embeddings = create_embedding_placeholders(episode_dir / "embeddings")
        emit_progress(progress_queue, "episode_step", episode_uid=record.episode_uid, stage="embeddings", delta=1)
        meta = write_episode_meta(record, episode_dir, episode_df, videos, arrays, labels, embeddings)
        emit_progress(progress_queue, "episode_step", episode_uid=record.episode_uid, stage="meta", delta=1)
        emit_progress(progress_queue, "episode_done", episode_uid=record.episode_uid, status="done")
        return meta
    except Exception as exc:
        emit_progress(
            progress_queue,
            "episode_error",
            episode_uid=record.episode_uid,
            status=exc.__class__.__name__,
        )
        raise


def create_worker_progress_bars(num_workers: int) -> list[tqdm]:
    bars: list[tqdm] = []
    for idx in range(num_workers):
        bar = tqdm(
            total=1,
            desc=f"Worker {idx + 1:02d}",
            unit="step",
            position=idx + 1,
            leave=False,
            dynamic_ncols=True,
        )
        bar.set_postfix_str("idle")
        bar.refresh()
        bars.append(bar)
    return bars


def refresh_worker_progress_from_files(
    progress_dir: Path,
    worker_bars: list[tqdm],
    worker_to_slot: dict[str, int],
    next_slot: int,
    last_snapshots: dict[str, tuple[Any, ...]],
) -> tuple[int, int]:
    if not progress_dir.exists():
        return next_slot, 0

    total_step_delta = 0

    for progress_file in sorted(progress_dir.glob("worker_*.json")):
        try:
            with PROGRESS_FILE_LOCK:
                snapshot = json.loads(progress_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        worker_id = str(snapshot.get("worker_id", snapshot.get("pid", "?")))
        if worker_id not in worker_to_slot:
            if next_slot >= len(worker_bars):
                continue
            worker_to_slot[worker_id] = next_slot
            next_slot += 1
        bar = worker_bars[worker_to_slot[worker_id]]
        episode_uid = str(snapshot.get("episode_uid", "?"))
        short_uid = shorten_progress_label(episode_uid)
        total = max(1, int(snapshot.get("total", 1)))
        completed = max(0, min(total, int(snapshot.get("completed", 0))))
        stage = str(snapshot.get("stage", "step"))
        item = snapshot.get("item")
        status = str(snapshot.get("status", "active"))
        signature = (episode_uid, total, completed, stage, item, status)
        previous = last_snapshots.get(worker_id)
        if previous == signature:
            continue
        last_snapshots[worker_id] = signature

        if previous is None or previous[0] != episode_uid:
            total_step_delta += completed
        else:
            total_step_delta += max(0, completed - int(previous[2]))

        current_episode = getattr(bar, "_episode_uid", None)
        current_total = int(bar.total) if bar.total is not None else 1
        if current_episode != episode_uid or current_total != total or completed < int(bar.n):
            bar.reset(total=total)
            bar.n = completed
        elif completed > int(bar.n):
            bar.update(completed - int(bar.n))

        bar._episode_uid = episode_uid
        if item:
            bar.set_postfix_str(f"{short_uid} | {stage}: {item}")
        else:
            bar.set_postfix_str(f"{short_uid} | {stage}")
        bar.refresh()

    return next_slot, total_step_delta


def process_selected_episodes(selected: list[EpisodeRecord], output_root: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    num_workers = max(1, int(args.num_workers))
    if num_workers == 1:
        metas = []
        iterator = tqdm(
            selected,
            desc="Stage 3/5 process episodes",
            unit="episode",
            position=0,
            dynamic_ncols=True,
        )
        for record in iterator:
            iterator.set_postfix_str(record.episode_uid[-40:])
            metas.append(process_episode(record, output_root, args))
        return metas

    metas: list[dict[str, Any]] = []
    progress_dir = output_root / ".stage3_progress"
    schema_cache: dict[Path, set[str]] = {}
    total_progress_steps = sum(
        estimate_episode_progress_steps(record, output_root, args.overwrite, schema_cache) for record in selected
    )
    shutil.rmtree(progress_dir, ignore_errors=True)
    progress_dir.mkdir(parents=True, exist_ok=True)
    try:
        with ThreadPoolExecutor(
            max_workers=num_workers,
        ) as executor:
            futures = {
                executor.submit(process_episode, record, output_root, args, progress_dir): record for record in selected
            }
            pending = set(futures)
            with tqdm(
                total=max(1, total_progress_steps),
                desc=f"Stage 3/5 process episodes ({num_workers} workers)",
                unit="step",
                position=0,
                dynamic_ncols=True,
            ) as progress:
                worker_bars = create_worker_progress_bars(num_workers)
                worker_to_slot: dict[str, int] = {}
                last_snapshots: dict[str, tuple[Any, ...]] = {}
                next_slot = 0
                completed_episodes = 0
                progress.set_postfix_str(f"episodes {completed_episodes}/{len(selected)}")
                try:
                    while pending:
                        next_slot, step_delta = refresh_worker_progress_from_files(
                            progress_dir,
                            worker_bars,
                            worker_to_slot,
                            next_slot,
                            last_snapshots,
                        )
                        if step_delta:
                            progress.update(step_delta)
                        done, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                        if not done:
                            continue
                        next_slot, step_delta = refresh_worker_progress_from_files(
                            progress_dir,
                            worker_bars,
                            worker_to_slot,
                            next_slot,
                            last_snapshots,
                        )
                        if step_delta:
                            progress.update(step_delta)
                        for future in done:
                            record = futures[future]
                            try:
                                metas.append(future.result())
                            except Exception as exc:
                                tqdm.write(f"Failed episode: {record.episode_uid}")
                                next_slot, step_delta = refresh_worker_progress_from_files(
                                    progress_dir,
                                    worker_bars,
                                    worker_to_slot,
                                    next_slot,
                                    last_snapshots,
                                )
                                if step_delta:
                                    progress.update(step_delta)
                                raise exc
                            completed_episodes += 1
                            progress.set_postfix_str(
                                f"episodes {completed_episodes}/{len(selected)} | "
                                f"{shorten_progress_label(record.episode_uid, max_length=40)}"
                            )
                    next_slot, step_delta = refresh_worker_progress_from_files(
                        progress_dir,
                        worker_bars,
                        worker_to_slot,
                        next_slot,
                        last_snapshots,
                    )
                    if step_delta:
                        progress.update(step_delta)
                finally:
                    for bar in worker_bars:
                        bar.close()
    finally:
        shutil.rmtree(progress_dir, ignore_errors=True)
    return sorted(metas, key=lambda meta: meta["episode_uid"])


def main() -> int:
    args = parse_args()
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    if not source_root.exists():
        raise FileNotFoundError(source_root)
    output_root.mkdir(parents=True, exist_ok=True)

    records = discover_episodes(source_root)
    tqdm.write("Stage 2/5 select episodes")
    if args.selected_head_left_folder is not None:
        selected = select_episodes_from_head_left_folder(records, args.selected_head_left_folder.resolve())
    else:
        selected = select_episodes(records, args.num_episodes, args.seed, args.sampling_strategy)
    selection_mode = "manual head_left folder" if args.selected_head_left_folder is not None else "sample/all"
    print(f"Discovered episodes: {len(records)}")
    print(f"Selected episodes  : {len(selected)}")
    print(f"Selection mode     : {selection_mode}")
    print(f"Sampling strategy  : {args.sampling_strategy}")
    print(f"Video codec        : {'copy' if args.copy_videos else args.video_codec}")
    print(f"Workers            : {max(1, int(args.num_workers))}")
    print(f"Output root        : {output_root}")

    metas = process_selected_episodes(selected, output_root, args)

    tqdm.write("Stage 4/5 write metadata")
    write_dataset_metadata(output_root, metas)
    write_splits(output_root, metas, args)
    tqdm.write("Stage 5/5 done")
    print(f"Done. Processed dataset written to: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
