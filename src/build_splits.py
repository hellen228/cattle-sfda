"""Build a provisional video-level proposal, never definitive split files."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from src.audit_utils import load_config, propose_video_roles, read_csv

FIELDS = [
    "video_id", "image_count", "legacy_train_images", "legacy_val_images",
    "proposal_role", "legacy_student_exposure", "exact_pilot_hash_overlap",
    "final_test_eligible", "status",
]


def make_proposal(inventory: list[dict[str, str]], config: dict) -> tuple[list[dict[str, str]], str]:
    audit_config = config.get("audit", {})
    split_manifest_path = Path(audit_config["student_split_manifest"])
    legacy_manifest = read_csv(split_manifest_path)
    legacy_video_ids = {row.get("video_id", "").strip() for row in legacy_manifest if row.get("video_id", "").strip()}

    pilot_hashes = {
        row.get("sha256", "") for row in inventory
        if row.get("historical_pilot_related", "").lower() == "true" and row.get("sha256")
    }
    raw_rows = [row for row in inventory if row.get("source_set") == "dataset_b_raw"]
    by_video: dict[str, list[dict[str, str]]] = defaultdict(list)
    unknown = 0
    for row in raw_rows:
        video_id = row.get("video_id", "").strip()
        if video_id:
            by_video[video_id].append(row)
        else:
            unknown += 1

    overlap_videos = {
        video for video, rows in by_video.items()
        if any(row.get("sha256", "") in pilot_hashes for row in rows)
    }
    assignable = sorted(set(by_video) - overlap_videos)
    roles = propose_video_roles(assignable, int(config["project"].get("seed", 42)))
    proposal = []
    for video_id in sorted(by_video):
        rows = by_video[video_id]
        history = Counter()
        for row in rows:
            history.update(part for part in row.get("existing_split", "").split(";") if part)
        exact_overlap = video_id in overlap_videos
        role = "excluded_exact_pilot_overlap" if exact_overlap else roles.get(video_id, "unassigned_insufficient_videos")
        legacy_exposure = video_id in legacy_video_ids
        proposal.append({
            "video_id": video_id,
            "image_count": str(len(rows)),
            "legacy_train_images": str(history["train"]),
            "legacy_val_images": str(history["val"]),
            "proposal_role": role,
            "legacy_student_exposure": "yes" if legacy_exposure else "no_or_not_in_manifest",
            "exact_pilot_hash_overlap": "yes" if exact_overlap else "no",
            "final_test_eligible": "no",
            "status": "proposal_only_retrain_before_use; final_test_requires_new_unseen_video",
        })

    counts = Counter(row["proposal_role"] for row in proposal)
    if len(assignable) >= 2:
        sufficiency = f"{len(assignable)} IDs de video explícitos permiten una propuesta train/dev por grupos."
    else:
        sufficiency = f"Solo {len(assignable)} IDs de video asignables; insuficientes para separar train/dev por video."
    summary = [
        "# Propuesta preliminar de divisiones por video",
        "",
        "**No es una división definitiva.** Este informe no crea `splits/train.csv`, `val.csv`, `dev.csv` ni `test.csv`.",
        "",
        f"- Dataset B contiene {len(raw_rows)} ocurrencias de imagen inventariadas; {len(by_video)} IDs de video fueron ligados mediante manifiestos explícitos.",
        f"- {unknown} imágenes de Dataset B no tienen procedencia de video determinable y no se asignan.",
        f"- {sufficiency}",
        f"- Propuesta reproducible con seed={config['project'].get('seed', 42)}: aproximadamente 80% de los IDs asignables a train candidate y 20% a development candidate.",
        f"- Conteos de roles: {dict(sorted(counts.items()))}.",
        f"- IDs de video presentes en el manifiesto histórico Student: {len(legacy_video_ids)}; esos datos ya participaron en los Students previos.",
        "- En consecuencia, Dataset B no es una fuente de test final independiente para comparar los Students históricos. Cualquier nuevo split train/dev requiere volver a entrenar los baselines sin los grupos reservados.",
        "- No se asigna ningún video actual a test final. Se requieren videos nuevos no usados en entrenamiento, validación, pseudoetiquetado ni evaluación piloto, con anotación manual independiente.",
        "- El piloto (30 imágenes), el conjunto diagnóstico piloto 2 y su pool relacionado se reservan para desarrollo/diagnóstico; no son test final.",
        "- La selección piloto usa una columna `camara`, no `video_id`; no se interpreta como ID de video. Su independencia temporal respecto a otros datos no puede verificarse sin metadatos originales.",
        "- `exact_pilot_hash_overlap` solo detecta igualdad SHA-256. No se calcula similitud perceptual ni se infieren videos por prefijos del nombre.",
        "",
        "## Criterio antes de aprobar splits",
        "1. Auditar los videos y procedencia de todas las imágenes candidatas.",
        "2. Recopilar/seleccionar videos objetivo aún no expuestos a los modelos, separados por video.",
        "3. Mantener el piloto anterior como desarrollo; reservar nuevos videos anotados para el test final.",
        "4. Fijar la lista por video y el manifiesto antes de entrenar o generar pseudoetiquetas.",
        "",
    ]
    return proposal, "\n".join(summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--inventory", type=Path, default=Path("manifests/dataset_inventory.csv"))
    parser.add_argument("--output", type=Path, default=Path("manifests/split_proposal.csv"))
    parser.add_argument("--summary", type=Path, default=Path("manifests/split_proposal_summary.md"))
    args = parser.parse_args()
    if not args.inventory.is_file():
        raise SystemExit(f"No existe {args.inventory}; ejecute primero python -m src.inventory_data")
    config = load_config(args.config)
    with args.inventory.open(newline="", encoding="utf-8") as stream:
        inventory = list(csv.DictReader(stream))
    rows, summary = make_proposal(inventory, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nPropuesta (no definitiva): {args.output} ({args.output.stat().st_size} bytes)")
    print(f"Resumen: {args.summary} ({args.summary.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
