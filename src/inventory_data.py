"""Create a SHA-256 inventory of configured image sources without copying data."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from src.audit_utils import (
    build_video_index,
    image_files,
    label_status,
    paired_label_path,
    read_csv,
    resolve_video,
    sha256_file,
    load_config,
)


FIELDS = [
    "source_set", "source_role", "source_root", "image_path", "image_name",
    "extension", "size_bytes", "sha256", "duplicate_group", "video_id",
    "video_id_source", "frame_index", "label_path", "label_status",
    "existing_split", "split_source", "historical_pilot_related",
]


def make_inventory(config: dict) -> list[dict[str, str]]:
    audit = config.get("audit", {})
    split_manifest = Path(audit["student_split_manifest"])
    mapping_manifests = [Path(p) for p in audit.get("video_mapping_manifests", [])]
    by_name, by_path = build_video_index([split_manifest, *mapping_manifests])

    split_by_name: dict[str, set[str]] = defaultdict(set)
    split_by_path: dict[str, set[str]] = defaultdict(set)
    for row in read_csv(split_manifest):
        name = (row.get("image") or "").strip()
        split = (row.get("split") or "").strip()
        source_image = (row.get("source_image") or "").strip()
        if name and split:
            split_by_name[Path(name).name].add(split)
        if source_image and split:
            split_by_path[str(Path(source_image).resolve(strict=False))].add(split)

    sources = audit.get("inventory_sources", [])
    inventory: list[dict[str, str]] = []
    hash_cache: dict[tuple[int, int, int, int], str] = {}
    for source in sources:
        name = source["name"]
        root = Path(source["root"])
        expected = source.get("label_policy", "expected") == "expected"
        if not root.is_dir():
            print(f"AVISO: fuente configurada pero inaccesible: {name}: {root}")
            continue
        for image in image_files(root):
            stat = image.stat()
            cache_key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            digest = hash_cache.get(cache_key)
            if digest is None:
                digest = sha256_file(image)
                hash_cache[cache_key] = digest
            label = paired_label_path(image, root)
            video_id, video_source = resolve_video(image, by_name, by_path)
            split_values = split_by_path.get(str(image.resolve(strict=False))) or split_by_name.get(image.name, set())
            split_source = "student_split_manifest" if split_values else ""
            parts = image.relative_to(root).parts
            image_marker = next((i for i, part in enumerate(parts[:-1]) if part.lower() == "images"), None)
            if not split_values and image_marker is not None and image_marker + 1 < len(parts):
                layout_split = parts[image_marker + 1].lower()
                if layout_split in {"train", "val", "validation", "dev", "test"}:
                    split_values = {"val" if layout_split == "validation" else layout_split}
                    split_source = "directory_layout"
            frame = ""
            if video_id:
                suffix = image.stem.rsplit("_", 1)
                if len(suffix) == 2 and suffix[1].isdigit():
                    frame = suffix[1]
            inventory.append({
                "source_set": name,
                "source_role": source.get("role", "unspecified"),
                "source_root": str(root),
                "image_path": str(image.resolve(strict=False)),
                "image_name": image.name,
                "extension": image.suffix.lower(),
                "size_bytes": str(stat.st_size),
                "sha256": digest,
                "duplicate_group": "",
                "video_id": video_id,
                "video_id_source": video_source,
                "frame_index": frame,
                "label_path": str(label.resolve(strict=False)) if label else "",
                "label_status": label_status(expected, label),
                "existing_split": ";".join(sorted(split_values)),
                "split_source": split_source,
                "historical_pilot_related": "true" if "pilot" in source.get("role", "") else "false",
            })

    counts = Counter(row["sha256"] for row in inventory)
    pilot_hashes = {
        row["sha256"] for row in inventory
        if "pilot" in row["source_role"]
    }
    for row in inventory:
        if counts[row["sha256"]] > 1:
            row["duplicate_group"] = row["sha256"]
        if row["sha256"] in pilot_hashes:
            row["historical_pilot_related"] = "true"

    unknown_videos = sum(not row["video_id"] for row in inventory)
    print(f"Imágenes inventariadas (ocurrencias): {len(inventory)}")
    print(f"Imágenes únicas por SHA-256: {len(counts)}")
    print(f"Grupos duplicados exactos: {sum(n > 1 for n in counts.values())}")
    print(f"Copias redundantes adicionales: {sum(n - 1 for n in counts.values() if n > 1)}")
    print(f"Etiquetas disponibles: {sum(row['label_status'] == 'available' for row in inventory)}")
    print(f"Sin video_id determinable: {unknown_videos} (se deja vacío; no se infiere del nombre)")
    if unknown_videos:
        print("AVISO: para estas imágenes no existe una relación explícita imagen-video en los manifiestos revisados.")
    return inventory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, default=Path("manifests/dataset_inventory.csv"))
    args = parser.parse_args()
    config = load_config(args.config)
    rows = make_inventory(config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Inventario guardado en {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
