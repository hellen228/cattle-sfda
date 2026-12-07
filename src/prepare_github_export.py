"""Copy only an explicit, sanitized cattle-sfda allow-list outside a parent repo.

No Git commands are executed. Writing requires the explicit ``--copy`` flag.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = (
    ".gitignore", "README.md", "requirements.txt",
    "src/__init__.py", "src/audit_utils.py", "src/build_splits.py", "src/generate_pseudolabels.py",
    "src/inventory_data.py", "src/prepare_generation_runtime.py", "src/prepare_github_export.py",
    "src/prepare_training_bundle.py", "src/prepare_training_runtime.py", "src/run_phase5_experiment.py",
    "src/validate_pseudolabels.py", "src/audit_splits.py",
    "src/moral/__init__.py", "src/moral/dataset.py", "src/moral/loss.py", "src/moral/morphology.py",
    "src/moral/reliability.py", "src/moral/trainer.py",
    "tests/test_moral_dataset.py", "tests/test_moral_loss.py", "tests/test_moral_reliability.py",
    "tests/test_moral_trainer_safety.py", "tests/test_morphology.py",
    "tests/test_prepare_training_bundle.py", "tests/test_prepare_training_runtime.py",
    "configs/phase5/common.yaml", "configs/phase5/E1.yaml", "configs/phase5/E3.yaml", "configs/phase5/E4.yaml",
    "configs/datasets/dataset_b_phase5_moral.yaml",
    "docs/remote_training_guide.md", "docs/experimental_protocol.md",
    "docs/moral_implementation_design.md", "docs/github_allowlist.md",
)
PRIVATE_ROOTS = ("/home/hellen/Documentos", "C:\\Users\\")


def _git_root(path: Path) -> Path | None:
    current = path.resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _portable_text(text: str) -> str:
    for private in PRIVATE_ROOTS:
        text = text.replace(private, "<LOCAL_WORKSPACE>")
    return text


def _portable_config(rel: str, destination: Path) -> None:
    source = PROJECT_ROOT / rel
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    if rel.endswith("common.yaml"):
        config["initialization"]["checkpoint"] = "models/teacher.pt (replaced by extracted bundle path)"
        config["output_root"] = "results/phase5_runs"
    elif rel.endswith(("E1.yaml", "E3.yaml", "E4.yaml")):
        config["initialization"] = "models/teacher.pt (replaced by extracted bundle path)"
        config["data"] = "configs/datasets/dataset_b_phase5_moral.yaml (runtime override)"
    elif rel.endswith("dataset_b_phase5_moral.yaml"):
        config["path"] = "data/images (runtime override)"
        config["train"] = "results/phase5_runtime/phase5_train_images.txt"
        config["val"] = "results/phase5_runtime/phase5_train_images.txt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")


def export_directory(destination: Path, *, copy: bool = False) -> dict:
    destination = destination.expanduser().absolute()
    if destination.exists():
        raise FileExistsError(f"No se sobrescribe export existente: {destination}")
    git_root = _git_root(PROJECT_ROOT)
    if git_root and (destination == git_root or git_root in destination.parents):
        raise ValueError(f"El destino debe estar fuera del repositorio padre {git_root}.")
    missing = [rel for rel in ALLOWLIST if not (PROJECT_ROOT / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"Archivos autorizados ausentes: {missing}")
    if not copy:
        return {"status": "ready", "destination": str(destination), "git_parent": str(git_root) if git_root else None,
                "files": len(ALLOWLIST), "would_copy": True, "initialized_git": False}
    destination.mkdir(parents=True)
    for rel in ALLOWLIST:
        source, target = PROJECT_ROOT / rel, destination / rel
        if rel.startswith("configs/"):
            _portable_config(rel, target)
        elif source.suffix.lower() in {".md", ".txt", ".py", ".gitignore"} or source.name == "requirements.txt":
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(_portable_text(source.read_text(encoding="utf-8")), encoding="utf-8")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    report = {"status": "copied", "destination": str(destination), "files": len(ALLOWLIST),
              "initialized_git": False, "git_operations": False}
    (destination / "EXPORT_ALLOWLIST.json").write_text(json.dumps({"files": list(ALLOWLIST)}, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Validar allow-list y destino; no copia.")
    mode.add_argument("--copy", action="store_true", help="Copiar los archivos allow-listed.")
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export_directory(args.destination, copy=args.copy), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
