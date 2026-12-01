"""Small, dependency-light helpers shared by inventory and split audits."""

from __future__ import annotations

import csv
import hashlib
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
FRAME_RE = re.compile(r"^(?P<prefix>.+)_(?P<frame>\d+)$")


def load_config(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # PyYAML is intentionally the only config parser dependency.
        raise RuntimeError("PyYAML es necesario para leer config.yaml; no se instala automáticamente.") from exc
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Configuración YAML no válida: {path}")
    return config


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_files(root: Path) -> list[Path]:
    """Find images below a configured source; prefer its canonical images/ tree."""
    if not root.is_dir():
        return []
    image_root = root / "images"
    search_root = image_root if image_root.is_dir() else root
    return sorted(
        path for path in search_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def paired_label_path(image_path: Path, source_root: Path) -> Path | None:
    """Resolve YOLO labels/<same relative path>.txt for structured image trees."""
    try:
        relative = image_path.relative_to(source_root)
    except ValueError:
        return None
    parts = relative.parts
    image_indices = [i for i, part in enumerate(parts[:-1]) if part.lower() == "images"]
    if not image_indices:
        return None
    index = image_indices[-1]
    label_relative = Path(*parts[index + 1:]).with_suffix(".txt")
    return source_root.joinpath(*parts[:index], "labels", label_relative)


def label_status(expected: bool, label_path: Path | None) -> str:
    if not expected:
        return "not_expected"
    if label_path is None:
        return "no_label_tree"
    return "available" if label_path.is_file() else "missing"


def build_video_index(manifest_paths: Iterable[Path]) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Index only explicit image/video_id pairs; never derive IDs from filenames."""
    by_name: dict[str, set[str]] = defaultdict(set)
    by_path: dict[str, set[str]] = defaultdict(set)
    for manifest in manifest_paths:
        for row in read_csv(manifest):
            image_name = (row.get("image") or row.get("imagen") or "").strip()
            video_id = (row.get("video_id") or "").strip()
            if not image_name or not video_id:
                continue
            by_name[Path(image_name).name].add(video_id)
            source_image = (row.get("source_image") or row.get("ruta") or "").strip()
            if source_image:
                by_path[str(Path(source_image).resolve(strict=False))].add(video_id)
    return by_name, by_path


def resolve_video(
    image_path: Path,
    by_name: dict[str, set[str]],
    by_path: dict[str, set[str]],
) -> tuple[str, str]:
    explicit = by_path.get(str(image_path.resolve(strict=False)))
    source = "explicit_path_manifest"
    if not explicit:
        explicit = by_name.get(image_path.name)
        source = "explicit_filename_manifest"
    if explicit and len(explicit) == 1:
        return next(iter(explicit)), source
    if explicit and len(explicit) > 1:
        return "", "ambiguous_manifest_mapping"
    return "", "not_determined"


def duplicate_groups(rows: Iterable[dict[str, Any]], key: str) -> list[list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        value = str(row.get(key, ""))
        if value:
            grouped[value].append(row)
    return [group for group in grouped.values() if len(group) > 1]


def shared_splits_by_video(rows: Iterable[dict[str, Any]]) -> dict[str, set[str]]:
    grouped: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        video_id = str(row.get("video_id", "")).strip()
        split = str(row.get("split", "")).strip()
        if video_id and split:
            grouped[video_id].add(split)
    return {video: splits for video, splits in grouped.items() if len(splits) > 1}


def frame_number(filename: str) -> int | None:
    match = FRAME_RE.match(Path(filename).stem)
    return int(match.group("frame")) if match else None


def propose_video_roles(video_ids: Iterable[str], seed: int) -> dict[str, str]:
    """Deterministic 80/20 train/development proposal; never assigns a final test."""
    videos = sorted(set(str(value) for value in video_ids if str(value)))
    if len(videos) < 2:
        return {video: "unassigned_insufficient_videos" for video in videos}
    random.Random(seed).shuffle(videos)
    train_count = max(1, min(len(videos) - 1, round(len(videos) * 0.80)))
    roles = {video: "train_candidate" for video in videos[:train_count]}
    roles.update({video: "development_candidate" for video in videos[train_count:]})
    return roles
