# Guía de ejecución manual — generación MORAL v0 y smoke E1

> Corrección posterior: el launcher actual envuelve el núcleo MORAL con
> `MoralTrainingOnlyTrainer` para evitar construir un loader val real cuando
> `val=False`. No basta con anular validate/final_eval en el arranque de8.4.163.
> El núcleo y pérdida MORAL se mantienen intactos; ver b1_r2_experiments.md.

> **Referencia histórica para la computadora de investigación.** No ejecutar sus
> comandos de generación en el checkout GPU: `config.yaml`, manifiestos y datos
> no se distribuyen con el código. Para B1-r2/E5/E6/E7 seguir
> [b1_r2_experiments.md](b1_r2_experiments.md). Las rutas de ejemplo deben
> sustituirse por las de la investigadora, nunca copiarse a la GPU remota.

**Los nuevos comandos completos de la sección 9 no se han ejecutado.** La generación completa y los próximos entrenamientos quedan bajo control manual del usuario. No instalar dependencias ni borrar resultados para reintentarlos.

> **Actualización de flujo de entrenamiento:** para los experimentos completos usa la sección 9 y `src.run_phase5_experiment`; los comandos antiguos de smoke de la sección 5 quedan como registro y no se deben reutilizar. El trainer local ya omite la validación forzada de Ultralytics cuando `val=false`.

## 1. Comprobaciones previas

La fuente auditada contiene 461 imágenes Dataset B: 369 `legacy_train` y 92 `legacy_val`. `manifests/phase5_train.csv` es el allow-list exacto de train; el manifiesto excluye los pilotos por hash y el generador contrasta de nuevo inventario, ruta, split, video y SHA-256 antes de inferir.

Modelos fijados por SHA-256:

- Teacher `runs/YOLO_Teacher_DatasetA_v2/weights/best.pt`: `8b23f0f677f9eea3421e4f1c25ccf9732e49b1cf91424c1bec8cefae5efb74b2`.
- Clasificador morfológico `DatasetA_morphological_model/morphological_model.joblib`: `6fade0de49454c5b9671819025d54e54188a3e34ec8f79c0e5a9b65401d0e179`.
- Metadatos morfológicos: `047b66058bfc64a57cf2ea02bd32e77800bb4fb2171b568389102900b9c2e73c`.

El comando local confirma CPU y versiones; el remoto confirma CUDA. Ambos preparan exactamente 369 entradas. La ruta de salida `results/pseudolabels_moral_v0_full` debe **no existir** antes de empezar; no renombrar ni borrar una salida anterior sin revisarla.

El generador carga ambos modelos, escribe `images.csv`, `pseudo_labels_audit.csv`, `summary.json` y un `.txt` por imagen. Cero detecciones se representa con un `.txt` vacío y una fila `no_detections`. La morfología solo puntúa: `morphology_threshold_applied=false`; no hay filtrado duro. El generador aborta si el allow-list no coincide íntegramente con las imágenes aprobadas o una exclusión omite alguna.

## 2. Generación completa en laptop CPU

Desde la raíz de este repositorio:

```bash
cd /ruta/al/checkout-de-investigacion
set -euo pipefail

test ! -e results/pseudolabels_moral_v0_full || {
  echo "ABORTAR: la salida ya existe; no se sobrescribirá." >&2
  exit 1
}

YOLO_CONFIG_DIR="$PWD/results/ultralytics_config" \
MPLCONFIGDIR="$PWD/results/matplotlib_config" \
PYTHONDONTWRITEBYTECODE=1 .venv-cpu/bin/python - <<'PY'
from pathlib import Path
import torch, ultralytics
from src.audit_utils import load_config, read_csv, sha256_file
from src.generate_pseudolabels import _load_approved_training_images
from src.moral.morphology import load_morphology_model

assert ultralytics.__version__ == "8.4.163", ultralytics.__version__
assert torch.version.cuda is None and not torch.cuda.is_available(), "Este es el comando CPU"
config = load_config(Path("config.yaml"))
models = config["models"]
expected = {
    "teacher_best": "8b23f0f677f9eea3421e4f1c25ccf9732e49b1cf91424c1bec8cefae5efb74b2",
    "morphological": "6fade0de49454c5b9671819025d54e54188a3e34ec8f79c0e5a9b65401d0e179",
    "morphological_metadata": "047b66058bfc64a57cf2ea02bd32e77800bb4fb2171b568389102900b9c2e73c",
}
for key, digest in expected.items():
    path = Path(models[key]).resolve(strict=True)
    assert sha256_file(path) == digest, f"Hash de {key} inesperado: {path}"
inventory = read_csv(Path("manifests/dataset_inventory.csv"))
approved = _load_approved_training_images(
    Path("manifests/phase5_train.csv"),
    Path(config["data"]["dataset_b"]["root"]),
    inventory,
)
assert len(approved) == 369
morph_model, class_mapping, _ = load_morphology_model(
    Path(models["morphological"]), Path(models["morphological_metadata"]), config["project"]["classes"]
)
assert class_mapping == {0: 1, 1: 0}, class_mapping
del morph_model
print(f"Preflight OK: Ultralytics {ultralytics.__version__}; CPU; {len(approved)} train images; Teacher/morphology hashes and mapping correct.")
PY

YOLO_CONFIG_DIR="$PWD/results/ultralytics_config" \
MPLCONFIGDIR="$PWD/results/matplotlib_config" \
PYTHONDONTWRITEBYTECODE=1 .venv-cpu/bin/python -m src.generate_pseudolabels \
  --config config.yaml \
  --train-manifest manifests/phase5_train.csv \
  --output-dir results/pseudolabels_moral_v0_full \
  --device cpu
```

No `--limit` significa toda la allow-list verificada de 369 imágenes, no un escaneo libre del Dataset B. La ejecución CPU puede tardar considerablemente; no interrumpirla para reintentar sobre la misma carpeta.

## 3. Generación completa en servidor remoto CUDA

Primero configura rutas **reales de ese servidor**. No se presupone que las rutas absolutas de la laptop existan allí. `PROJECT_ROOT` es el checkout de este repositorio con código y manifiestos; los otros paths son montajes preexistentes, no copias hechas por el comando.

```bash
set -euo pipefail
export PROJECT_ROOT="/ruta/remota/al/cattle-sfda"
export DATASET_B_ROOT="/montaje/solo-lectura/DatasetB"
export TEACHER_PT="/montaje/modelos/YOLO_Teacher_DatasetA_v2/weights/best.pt"
export MORPHOLOGY_MODEL="/montaje/modelos/DatasetA_morphological_model/morphological_model.joblib"
export MORPHOLOGY_METADATA="/montaje/modelos/DatasetA_morphological_model/morphological_model_parameters.json"

: "${PROJECT_ROOT:?Define PROJECT_ROOT}"
: "${DATASET_B_ROOT:?Define DATASET_B_ROOT}"
: "${TEACHER_PT:?Define TEACHER_PT}"
: "${MORPHOLOGY_MODEL:?Define MORPHOLOGY_MODEL}"
: "${MORPHOLOGY_METADATA:?Define MORPHOLOGY_METADATA}"
cd "$PROJECT_ROOT"
test -f config.yaml
test -f manifests/dataset_inventory.csv
test -f manifests/phase5_train.csv
test -f "$TEACHER_PT"
test -f "$MORPHOLOGY_MODEL"
test -f "$MORPHOLOGY_METADATA"
test ! -e results/pseudolabels_moral_v0_full || {
  echo "ABORTAR: la salida ya existe; no se sobrescribirá." >&2
  exit 1
}

python - <<'PY'
import torch, ultralytics, joblib, sklearn, yaml
assert ultralytics.__version__ == "8.4.163", ultralytics.__version__
assert torch.cuda.is_available(), "CUDA no está disponible; no iniciar inferencia GPU"
assert torch.version.cuda is not None
print("GPU:", torch.cuda.get_device_name(0))
print("CUDA runtime:", torch.version.cuda, "Ultralytics:", ultralytics.__version__)
print("Preflight imports OK; no se instala nada.")
PY

# Solo escribe runtime config/manifiestos con rutas remotas y un informe preflight.
# No copia ni transforma imágenes o checkpoints. Se rehúsa a sobrescribirlos.
python -m src.prepare_generation_runtime \
  --project-root "$PROJECT_ROOT" \
  --dataset-b-root "$DATASET_B_ROOT" \
  --teacher "$TEACHER_PT" \
  --morphology-model "$MORPHOLOGY_MODEL" \
  --morphology-metadata "$MORPHOLOGY_METADATA"

YOLO_CONFIG_DIR="$PROJECT_ROOT/results/ultralytics_config" \
MPLCONFIGDIR="$PROJECT_ROOT/results/matplotlib_config" \
python -m src.generate_pseudolabels \
  --config "$PROJECT_ROOT/phase5_generation.runtime.yaml" \
  --train-manifest "$PROJECT_ROOT/results/phase5_runtime/phase5_train.csv" \
  --output-dir "$PROJECT_ROOT/results/pseudolabels_moral_v0_full" \
  --device 0
```

El preflight remoto comprueba que el mount contiene exactamente los nombres y hashes del inventario (461 imágenes), verifica los tres hashes de modelo y remapea solo rutas de metadatos. Crea `phase5_generation.runtime.yaml` y manifests bajo `results/phase5_runtime/`; si esos runtime artifacts ya existen, el preparador se detiene sin sobrescribirlos. El resultado de generación sigue acotado a 369 `legacy_train`; los 92 `legacy_val` y los pilotos no entran.

## 4. Validación posterior independiente

Ejecutar solo después de que el comando de generación termine con código 0. En laptop:

```bash
cd /ruta/al/checkout-de-investigacion
set -euo pipefail
YOLO_CONFIG_DIR="$PWD/results/ultralytics_config" \
MPLCONFIGDIR="$PWD/results/matplotlib_config" \
PYTHONDONTWRITEBYTECODE=1 .venv-cpu/bin/python -m src.validate_pseudolabels \
  --config config.yaml \
  --output-dir results/pseudolabels_moral_v0_full \
  --train-manifest manifests/phase5_train.csv
```

En servidor, usar la configuración y manifiesto de rutas remotas:

```bash
cd "$PROJECT_ROOT"
YOLO_CONFIG_DIR="$PROJECT_ROOT/results/ultralytics_config" \
MPLCONFIGDIR="$PROJECT_ROOT/results/matplotlib_config" \
python -m src.validate_pseudolabels \
  --config "$PROJECT_ROOT/phase5_generation.runtime.yaml" \
  --output-dir "$PROJECT_ROOT/results/pseudolabels_moral_v0_full" \
  --train-manifest "$PROJECT_ROOT/results/phase5_runtime/phase5_train.csv"
```

La validación debe informar `valid: true`, 369 imágenes exactas y allow-list sin faltantes/extra/hash mismatch. Incluye: imágenes sin detecciones, conteos de instancias por clase, cantidad de imágenes con `lying_down`, distribuciones min/p25/mediana/media/p75/max de confianza y plausibilidad morfológica, hashes/rutas de origen, consistencia CSV↔`.txt`, `morphology_threshold_applied=false`, exclusión de splits reservados y un ejercicio de `MoralYOLODataset` que instancia las 369 filas y formatea/collate muestras reales. `validation.json` se crea una sola vez; el comando se rehúsa a sobrescribirlo.

La ausencia de `splits/test.csv` se reporta como warning. La comprobación exacta contra el allow-list sigue siendo obligatoria; no afirma que exista un test final independiente.

## 5. Smoke E1 de una época — registro histórico

El smoke E1 de una época se completó previamente. Ultralytics generó una validación final aun con `val=false`; esa salida no se debe usar como evaluación. El run quedó fuera de este checkout, en `<LOCAL_WORKSPACE>/runs/detect/results/phase5_smoke/E1_uniform_one_epoch/`. No se mueve ni elimina sin autorización. Los experimentos futuros deben lanzarse únicamente con la sección 9 y el trainer actualizado.

## 6. Revisión de configs E1/E3/E4

`configs/phase5/E1.yaml`, `E3.yaml` y `E4.yaml` mantienen el mismo Teacher inicial (hash fijado), manifiesto train, CSV enriquecido, alpha/beta, resolución, presupuesto, seed, política de aumentos, salida común y `val=false`; cambian el identificador/nombre de corrida y **solo `weight_mode`** como tratamiento (`uniform`, `confidence`, `combined`). Cada nombre genera una subcarpeta separada bajo `results/phase5_runs` en el entrenamiento completo.

El output de pseudoetiquetas ya está validado. E1/E3/E4 están preparados para ejecución manual y el launcher vuelve a validar sus prerequisitos antes de cada run. E2 tiene otra fuente de targets filtrados y no pertenece a este control de pesos.

## 7. Errores frecuentes y respuesta

- **“CUDA no está disponible”**: no cambies al comando GPU ni instales paquetes; revisa driver, runtime y entorno existente. Usa la ruta CPU si corresponde.
- **Hash de Teacher/morfología incorrecto**: aborta. No sustituyas artefactos sin actualizar y auditar explícitamente la configuración/protocolo.
- **Faltan/sobran imágenes o mismatch SHA en mount remoto**: el root remoto no representa el inventario aprobado; no generes pseudoetiquetas.
- **Conflicto de video/split, piloto o exclusión**: no fuerces el run ni cambies splits en el CSV. Reaudita primero.
- **Salida existente / `validation.json` existente / runtime files existentes**: conserva resultados; elige una corrida nueva con un protocolo revisado o inspección manual. No borrar ni sobrescribir.
- **No existe `splits/test.csv`**: esperado y reportado, pero confirma que el allow-list aún coincide exactamente con legacy train. El test final sigue pendiente.
- **Fallos de clases o metadata morfológica**: no entrenes con columnas ausentes; comparte error y resumen para revisión.

## 8. Criterios de éxito y archivos para revisión

Generación correcta: proceso termina con código 0, summary marca `images_processed=369`, no se aplica tau morfológico, y están los dos CSV más 369 `.txt` (incluidos vacíos para detecciones cero). La cantidad de detecciones e imágenes sin detecciones es resultado de la inferencia; no se predice ni se fija aquí.

Validación correcta: un `validation*.json` tiene `valid=true`, 369 imágenes, allow-list exacta, `MoralYOLODataset` compatible, IDs únicos, CSV↔labels consistente y hashes fuente intactos. En este workspace el informe correcto es `results/pseudolabels_moral_v0_full/validation_retry.json`; `validation.json` contiene el primer intento fallido y se conserva sin sobrescribir.

Cuando ejecutes generación, envíame para revisar:

1. `results/pseudolabels_moral_v0_full/summary.json`
2. `results/pseudolabels_moral_v0_full/validation.json`
3. `results/pseudolabels_moral_v0_full/images.csv`
4. `results/pseudolabels_moral_v0_full/pseudo_labels_audit.csv`
5. `results/phase5_runtime/preflight.json` si fue ejecución remota.
6. Salida de consola/código de salida, especialmente warnings de exclusiones.

Para revisar el smoke histórico, sus `args.yaml`, logs y checkpoints están bajo `<LOCAL_WORKSPACE>/runs/detect/results/phase5_smoke/E1_uniform_one_epoch/`.

## 9. Experimentos completos E1, E3 y E4 (ejecución manual)

El launcher siempre toma rutas desde la raíz de este checkout y fija `project` a la ruta absoluta `.../cattle-sfda/results/phase5_runs`. Las salidas previstas son:

- `results/phase5_runs/E1_student_uniform/`
- `results/phase5_runs/E3_student_confidence/`
- `results/phase5_runs/E4_student_combined/`

Antes de cada corrida ejecuta el preflight correspondiente. No inicia entrenamiento y se detiene si encuentra resultados de esa corrida. Para este entorno CPU se usa `.venv-cpu/bin/python` y `--device cpu`; en una instalación CUDA ya existente sustituye el intérprete por su Python y usa `--device 0`. No instala paquetes.

### 9.1 Preflight de entorno y datos

```bash
cd /ruta/al/checkout-de-investigacion
set -euo pipefail
export YOLO_CONFIG_DIR="$PWD/results/ultralytics_config"
export MPLCONFIGDIR="$PWD/results/matplotlib_config"
export PYTHONDONTWRITEBYTECODE=1

.venv-cpu/bin/python -m src.run_phase5_experiment --experiment E1 --device cpu --check
.venv-cpu/bin/python -m src.run_phase5_experiment --experiment E3 --device cpu --check
.venv-cpu/bin/python -m src.run_phase5_experiment --experiment E4 --device cpu --check
```

El preflight confirma Ultralytics 8.4.163, Teacher aprobado por SHA-256, CUDA según el dispositivo elegido, 369 rutas/hashes idénticos al manifiesto train, 6.878 IDs de detección únicos (6.842 `stand`, 36 `lying_down`), informe de validación MORAL válido, ausencia de balance de clases y rutas de salida dentro de `results/` que aún no existan. Si un preflight falla, no ejecutes `--run`.

### 9.2 Ejecutar E1

```bash
cd /ruta/al/checkout-de-investigacion
set -euo pipefail
export YOLO_CONFIG_DIR="$PWD/results/ultralytics_config"
export MPLCONFIGDIR="$PWD/results/matplotlib_config"
export PYTHONDONTWRITEBYTECODE=1
.venv-cpu/bin/python -m src.run_phase5_experiment --experiment E1 --device cpu --run
```

### 9.3 Ejecutar E3

```bash
cd /ruta/al/checkout-de-investigacion
set -euo pipefail
export YOLO_CONFIG_DIR="$PWD/results/ultralytics_config"
export MPLCONFIGDIR="$PWD/results/matplotlib_config"
export PYTHONDONTWRITEBYTECODE=1
.venv-cpu/bin/python -m src.run_phase5_experiment --experiment E3 --device cpu --run
```

### 9.4 Ejecutar E4

```bash
cd /ruta/al/checkout-de-investigacion
set -euo pipefail
export YOLO_CONFIG_DIR="$PWD/results/ultralytics_config"
export MPLCONFIGDIR="$PWD/results/matplotlib_config"
export PYTHONDONTWRITEBYTECODE=1
.venv-cpu/bin/python -m src.run_phase5_experiment --experiment E4 --device cpu --run
```

En los tres bloques, cambiar `cpu` por `0` solo si el Python existente dispone de CUDA y el preflight con `--device 0 --check` pasa. Las corridas son independientes: ejecuta y verifica una antes de iniciar la siguiente.

### 9.5 Verificar finalización y ubicar archivos

Después de cada corrida:

```bash
cd /ruta/al/checkout-de-investigacion
set -euo pipefail
export YOLO_CONFIG_DIR="$PWD/results/ultralytics_config"
export MPLCONFIGDIR="$PWD/results/matplotlib_config"
export PYTHONDONTWRITEBYTECODE=1
.venv-cpu/bin/python -m src.run_phase5_experiment --experiment E1 --verify-complete
```

Para E3/E4 sustituye `E1` por el identificador correspondiente. La verificación comprueba marcador de éxito, 150 épocas registradas, `val=false`, `patience=0` y checkpoints no vacíos. Cada directorio de corrida contiene `args.yaml`, `results.csv`, gráficos/logs, `weights/best.pt`, `weights/last.pt` y `phase5_run.json`. No uses métricas de validación pseudoetiquetada para elegir checkpoints; con validación desactivada `best.pt` es el checkpoint del presupuesto fijo, no el mejor según una métrica independiente.

### 9.6 Seguridad de validación futura y cache

Ultralytics 8.4.163 llama `validate()` en la última época aunque `val=false` y llama además `final_eval()` incondicionalmente tras el bucle. `MoralDetectionTrainer` anula ambos caminos cuando `val=false`, devuelve fitness nulo y omite `final_eval`; `patience=0` desactiva early stopping. Por tanto la partición `legacy_val` no se carga durante estos experimentos. El trainer también rechaza construir datasets `val` si no se opta explícitamente por anotaciones reales verificadas.

Una futura evaluación real requiere una configuración de datos separada con `val` apuntando a un `.txt` explícito y un manifiesto CSV con columnas `source_image,annotation_path,annotation_kind,image_sha256,annotation_sha256`; cada fila debe usar `annotation_kind=real_verified` o `human_verified`, rutas correspondientes al mapeo YOLO y hashes actuales. Solo entonces se puede activar explícitamente `moral_real_validation=True` y pasar `moral_validation_manifest`. Su cache de etiquetas se escribe bajo `results/ultralytics_cache/`, no al lado de las imágenes ni dentro de `AAgainPFC`. El YAML actual de Fase 5 mantiene `val=false` y no habilita esa ruta.

`cache=False` en el trainer de entrenamiento evita el cache de imágenes, pero en el Ultralytics stock no desactiva el cache de escaneo de etiquetas. Con la validación desactivada, MORAL no construye el dataset val ni crea cache alguno. Si se habilita una futura validación real, `ProjectCacheYOLODataset` confina el cache de etiquetas al proyecto.
