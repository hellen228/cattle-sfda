"""Audit exact duplicates, labels, and known split/video leakage."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from src.audit_utils import (
    duplicate_groups,
    frame_number,
    load_config,
    read_csv,
    shared_splits_by_video,
)

AUDIT_FIELDS = ["severity", "finding", "scope", "key", "count", "details", "paths"]


def audit_inventory(inventory: list[dict[str, str]], config: dict) -> tuple[list[dict[str, str]], str]:
    findings: list[dict[str, str]] = []

    def add(severity: str, finding: str, scope: str, key: str, count: int, details: str, paths: str = "") -> None:
        findings.append({
            "severity": severity, "finding": finding, "scope": scope, "key": key,
            "count": str(count), "details": details, "paths": paths,
        })

    images = [row for row in inventory if row.get("sha256")]
    exact_groups = duplicate_groups(images, "sha256")
    duplicate_extra_occurrences = 0
    for group in exact_groups:
        duplicate_extra_occurrences += len(group) - 1
        sets = sorted({row["source_set"] for row in group})
        paths = sorted({row["image_path"] for row in group})
        add(
            "warning", "exact_image_duplicate", "image_content", group[0]["sha256"], len(group),
            f"source_sets={';'.join(sets)}; duplicate_occurrences={len(group) - 1}",
            " | ".join(paths),
        )

    # Label files expected by a source but absent, aggregated per source set.
    by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in inventory:
        by_source[row["source_set"]].append(row)
    missing_label_occurrences = 0
    orphan_label_count = 0
    expected_label_paths: set[str] = set()
    for row in inventory:
        if row.get("label_path"):
            expected_label_paths.add(str(Path(row["label_path"]).resolve(strict=False)))
    for source_set, rows in sorted(by_source.items()):
        missing = [row for row in rows if row.get("label_status") == "missing"]
        missing_label_occurrences += len(missing)
        if missing:
            add("warning", "missing_expected_label", source_set, source_set, len(missing),
                "La política de la fuente espera etiquetas YOLO; se muestran hasta 10 ejemplos.",
                " | ".join(row["image_path"] for row in missing[:10]))

    for source in config.get("audit", {}).get("inventory_sources", []):
        root = Path(source["root"])
        if not root.is_dir() or source.get("label_policy") != "expected":
            continue
        label_files = [p for p in root.rglob("labels") if p.is_dir()]
        orphans = []
        for label_dir in label_files:
            for label in label_dir.rglob("*.txt"):
                if str(label.resolve(strict=False)) not in expected_label_paths:
                    orphans.append(label)
        if orphans:
            orphan_label_count += len(orphans)
            add("warning", "orphan_label_without_inventory_image", source["name"], source["name"], len(orphans),
                "Archivos .txt bajo labels/ que no corresponden a una imagen emparejada del inventario.",
                " | ".join(str(path) for path in orphans[:10]))

    audit = config.get("audit", {})
    split_manifest_path = Path(audit["student_split_manifest"])
    manifest = read_csv(split_manifest_path)
    manifest_records: list[dict[str, str]] = []
    for row in manifest:
        image_path = (row.get("source_image") or "").strip()
        if not image_path:
            image_path = row.get("image", "")
        manifest_records.append({
            "image": row.get("image", ""),
            "video_id": row.get("video_id", ""),
            "split": row.get("split", ""),
            "source_image": image_path,
            "source_label": row.get("source_label", ""),
        })

    split_path_to_hash: dict[str, str] = {}
    for row in inventory:
        split_path_to_hash[row["image_path"]] = row["sha256"]
    missing_manifest_images = []
    missing_manifest_labels = []
    enriched_manifest = []
    for row in manifest_records:
        path = str(Path(row["source_image"]).resolve(strict=False)) if row["source_image"] else ""
        digest = split_path_to_hash.get(path, "")
        if not Path(path).is_file():
            missing_manifest_images.append(path or row["image"])
        label_path = row["source_label"]
        if label_path and not Path(label_path).is_file():
            missing_manifest_labels.append(label_path)
        enriched_manifest.append({**row, "sha256": digest})
    if missing_manifest_images:
        add("error", "manifest_image_missing", "student_split_manifest", str(split_manifest_path),
            len(missing_manifest_images), "source_image no existe o no está accesible.",
            " | ".join(missing_manifest_images[:10]))
    if missing_manifest_labels:
        add("warning", "manifest_label_missing", "student_split_manifest", str(split_manifest_path),
            len(missing_manifest_labels), "source_label declarado en el manifiesto no existe.",
            " | ".join(missing_manifest_labels[:10]))

    # Check leakage within each configured source independently. Different legacy
    # versions can legitimately have different train/val assignments.
    content_splits: dict[str, dict[str, dict[str, list[dict[str, str]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    splits_by_hash_and_source: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for row in images:
        split_values = [value for value in row.get("existing_split", "").split(";") if value]
        for split in split_values:
            content_splits[row["source_set"]][row["sha256"]][split].append(row)
            splits_by_hash_and_source[row["sha256"]][row["source_set"]].add(split)
    known_split_crossings = 0
    for source_set, groups in content_splits.items():
        for digest, split_rows in groups.items():
            if len(split_rows) <= 1:
                continue
            known_split_crossings += 1
            paths = sorted({r["image_path"] for rows in split_rows.values() for r in rows})
            add("error", "exact_hash_crosses_splits_within_source", source_set, digest,
                sum(len(rows) for rows in split_rows.values()),
                f"splits={';'.join(sorted(split_rows))}; source_set={source_set}",
                " | ".join(paths[:15]))
    split_assignment_disagreements = 0
    for digest, source_splits in splits_by_hash_and_source.items():
        if len(source_splits) < 2 or len(set.union(*source_splits.values())) < 2:
            continue
        # Do not count a finding as leakage: this is a disagreement between
        # alternative dataset versions, not a train/val crossing within one run.
        if any(len(splits) > 1 for splits in source_splits.values()):
            continue
        split_assignment_disagreements += 1
        rows = [r for r in images if r["sha256"] == digest]
        assignments = "; ".join(
            f"{source}={','.join(sorted(splits))}" for source, splits in sorted(source_splits.items())
        )
        add("warning", "split_assignment_differs_between_dataset_versions", "alternative_dataset_versions",
            digest, len(rows), assignments,
            " | ".join(sorted({r["image_path"] for r in rows})[:15]))

    video_shared = shared_splits_by_video(enriched_manifest)
    video_counts_by_split: dict[str, set[str]] = defaultdict(set)
    for row in enriched_manifest:
        if row["video_id"] and row["split"]:
            video_counts_by_split[row["split"]].add(row["video_id"])
    for video_id, splits in sorted(video_shared.items()):
        rows = [r for r in enriched_manifest if r["video_id"] == video_id]
        adjacent_cross_split = 0
        numbered = [(frame_number(r["image"]), r["split"]) for r in rows]
        for frame, split in numbered:
            if frame is None:
                continue
            if any(other_frame == frame + 1 and other_split != split for other_frame, other_split in numbered):
                adjacent_cross_split += 1
        note = (f"splits={';'.join(sorted(splits))}; same-video frames occur across splits; "
                f"adjacent_frame_boundary_candidates={adjacent_cross_split}. "
                "This indicates possible temporal correlation, not visual-similarity proof.")
        add("error", "video_shared_across_splits", "student_split_manifest", video_id, len(rows), note,
            " | ".join(sorted({r["image"] for r in rows})[:12]))

    hashes_by_split: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for row in enriched_manifest:
        if row["sha256"] and row["split"]:
            hashes_by_split[row["sha256"]][row["split"]].append(row["image"])
    cross_split_exact = 0
    for digest, split_images in hashes_by_split.items():
        if len(split_images) > 1:
            cross_split_exact += 1
            add("error", "exact_duplicate_across_splits", "student_split_manifest", digest,
                sum(map(len, split_images.values())),
                "El mismo contenido SHA-256 aparece en más de un split: " + ";".join(sorted(split_images)),
                " | ".join(name for names in split_images.values() for name in names))

    pilot_hashes = {
        row["sha256"] for row in images
        if row.get("historical_pilot_related", "").lower() == "true"
    }
    training_hashes = {row["sha256"] for row in enriched_manifest if row["split"] in {"train", "val"} and row["sha256"]}
    pilot_overlap = pilot_hashes & training_hashes
    for digest in sorted(pilot_overlap):
        pilot_paths = [r["image_path"] for r in images if r["sha256"] == digest and r.get("historical_pilot_related") == "true"]
        train_paths = [r["source_image"] for r in enriched_manifest if r["sha256"] == digest]
        add("error", "historical_pilot_exact_overlap_with_student_split", "pilot_vs_student", digest,
            len(set(pilot_paths + train_paths)), "Contenido exacto del material histórico piloto también figura en el split Student.",
            " | ".join(sorted(set(pilot_paths + train_paths))))

    unknown_video = sum(not row.get("video_id") for row in images)
    video_ids = {row["video_id"] for row in images if row.get("video_id")}
    unique_unknown_hashes = {row["sha256"] for row in images if not row.get("video_id")}
    pilot_selection = Path(audit.get("pilot_development", {}).get("selection_manifest", ""))
    pilot_video_provenance = "not established"
    if pilot_selection.is_file():
        header = read_csv(pilot_selection)
        if header and "video_id" in header[0]:
            pilot_video_provenance = "explicit video_id column present"
    add("info", "pilot_video_provenance", "historical_pilot", str(pilot_selection), 0,
        f"Pilot video provenance: {pilot_video_provenance}; 'camara' is not treated as video_id.")

    # Labels unavailable in raw unlabeled domains are expected by policy, not reported as errors.
    label_counts = Counter(row.get("label_status", "") for row in inventory)
    counts = Counter(row.get("sha256", "") for row in images)
    duplicate_combinations: Counter[str] = Counter()
    duplicate_extras_by_combination: Counter[str] = Counter()
    for group in exact_groups:
        combination = ";".join(sorted({row["source_set"] for row in group}))
        duplicate_combinations[combination] += 1
        duplicate_extras_by_combination[combination] += len(group) - 1
    summary_lines = [
        "# Resumen de auditoría de datos y divisiones",
        "",
        "La auditoría es de solo lectura sobre el proyecto original; los informes se escriben en cattle-sfda.",
        "",
        "## Inventario",
        f"- Ocurrencias de imágenes: **{len(images)}**.",
        f"- Imágenes únicas por SHA-256: **{len(counts)}**.",
        f"- Grupos con duplicados exactos: **{len(exact_groups)}**; copias redundantes adicionales: **{duplicate_extra_occurrences}**.",
        f"- Etiquetas emparejadas: **{label_counts['available']}**; ausentes cuando se esperaban: **{missing_label_occurrences}**; no esperadas por política: **{label_counts['not_expected']}**.",
        f"- Video identificable por manifiesto explícito: **{len(video_ids)} IDs distintos**; hashes únicos sin procedencia de video: **{len(unique_unknown_hashes)}** ({unknown_video} ocurrencias).",
        f"- Archivos de etiqueta huérfanos: **{orphan_label_count}**.",
        "",
        "## Divisiones históricas y riesgos",
        f"- Manifiesto Student revisado: `{split_manifest_path}` ({len(manifest_records)} filas).",
        f"- Videos por split histórico: {', '.join(f'{name}={len(ids)}' for name, ids in sorted(video_counts_by_split.items()))}.",
        f"- Videos compartidos entre train/val/test: **{len(video_shared)}**.",
        f"- Grupos SHA-256 exactos que cruzan splits: **{cross_split_exact}**.",
        f"- Fugas por hash dentro de una misma fuente/split conocido (incluida estructura train/val de Dataset A): **{known_split_crossings}**.",
        f"- Asignaciones train/val diferentes entre versiones alternativas del mismo contenido: **{split_assignment_disagreements}** (advertencia si se mezclan versiones, no fuga interna por sí sola).",
        f"- Imágenes históricas de piloto con hash exacto en el split Student: **{len(pilot_overlap)}**.",
        f"- Rutas de imagen/etiqueta ausentes referenciadas por el manifiesto: **{len(missing_manifest_images)} / {len(missing_manifest_labels)}**.",
        "- El cruce de video significa posible dependencia temporal; los IDs solo se aceptan cuando aparecen en manifiestos explícitos.",
        "- El piloto histórico no contiene columna explícita `video_id`; su columna `camara` no se interpreta como video.",
        "- El test piloto y el conjunto diagnóstico se consideran desarrollo/diagnóstico y no pueden presentarse como test final independiente.",
        "",
        "## Patrones de duplicados exactos por conjuntos",
    ]
    if duplicate_combinations:
        for combination, groups in sorted(duplicate_combinations.items(), key=lambda item: (-item[1], item[0])):
            summary_lines.append(
                f"- {groups} grupos; {duplicate_extras_by_combination[combination]} copias extras: `{combination}`."
            )
    else:
        summary_lines.append("- No se detectaron duplicados exactos.")
    summary_lines += ["", "## Otros hallazgos"]
    other_findings = [f for f in findings if f["finding"] != "exact_image_duplicate"]
    if other_findings:
        grouped_findings: dict[str, list[dict[str, str]]] = defaultdict(list)
        for finding in other_findings:
            grouped_findings[finding["finding"]].append(finding)
        for finding_name, group in sorted(grouped_findings.items()):
            examples = " | ".join(item["details"] for item in group[:2])
            summary_lines.append(
                f"- **{group[0]['severity']} — {finding_name}**: {len(group)} hallazgo(s). Ejemplo(s): {examples}"
            )
    else:
        summary_lines.append("- Ninguno adicional.")
    summary_lines += [
        "",
        "No se calcula similitud visual perceptual. Los hashes SHA-256 detectan igualdad exacta; nombres/frame consecutivo solo señalan posible correlación temporal.",
        "",
    ]
    return findings, "\n".join(summary_lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--inventory", type=Path, default=Path("manifests/dataset_inventory.csv"))
    parser.add_argument("--output", type=Path, default=Path("manifests/split_audit.csv"))
    parser.add_argument("--summary", type=Path, default=Path("manifests/split_audit_summary.md"))
    args = parser.parse_args()
    if not args.inventory.is_file():
        raise SystemExit(f"No existe {args.inventory}; ejecute primero python -m src.inventory_data")
    config = load_config(args.config)
    with args.inventory.open(newline="", encoding="utf-8") as stream:
        inventory = list(csv.DictReader(stream))
    findings, summary = audit_inventory(inventory, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=AUDIT_FIELDS)
        writer.writeheader()
        writer.writerows(findings)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nAuditoría CSV: {args.output} ({args.output.stat().st_size} bytes)")
    print(f"Resumen: {args.summary} ({args.summary.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
