# B1-r2 congelado: E5, E6 y E7 (preparados, no ejecutados)

> **Windows/PowerShell:** seguir [windows_training_b1_r2.md](windows_training_b1_r2.md).
> No pegar `export`, asignaciones Bash ni `<<'PY'` en PowerShell. El módulo
> `src.run_gpu_smoke` ofrece ahora un smoke portable explícito de una época,
> con inicio protegido para multiprocessing en Windows; no se ejecutó aquí.

> **Compatibilidad de inicialización:** `src.training_lifecycle.MoralTrainingOnlyTrainer`
> es ahora la entrada usada por el launcher y el smoke. Hereda el trainer/modelo/
> pérdida MORAL sin cambios. Para `val=False` sustituye solo el loader de
> validación creado incondicionalmente por Ultralytics por metadatos vacíos y un
> validator que no puede ejecutarse. No abre imágenes/labels de reserva.

## Identidad y estado

- **B0**: DatasetB original; E1/E3/E4, 369 imágenes y 6842/36 pseudoetiquetas.
- **B1-r1**: primera revisión de NewDatasetB, solo registro diagnóstico en
  `results/phase7_dataset_b1/`. Fue reemplazada: sus predicciones, informes y
  hashes siguen disponibles, pero no su conjunto raw completo. No es plenamente
  reproducible con las imágenes disponibles y nunca se debe unir su CSV con el
  NewDatasetB actual.
- **B1-r2**: NewDatasetB actual y `results/phase7_dataset_b1_revision2/`.
  Congelado en `results/phase8_b1_r2_freeze/`: **369 train, 6753 stand,
  302 lying_down, 7055 targets**. Las 92 imágenes de reserva quedan fuera.
- ID: `B1-r2-2136abd86e499e828fa190c4bf5e7d0e54cb652200a782fee6aceb2ac0388852`.
  `configs/datasets/b1_r2_version.json` guarda el digest de artefactos y el
  digest semántico portable (imágenes/targets). Cambiar imágenes, scores, cajas,
  clases o IDs invalida los checks; no regenerar el lock para ocultarlo.
- No se copian imágenes al freeze: se congelan sus hashes y se comprueba el
  contenido de NewDatasetB cada vez. Conservar la carpeta actual sin reemplazos.

El enriquecimiento fue **selección humana informada por clase**, no selección
completamente automática. Hay 102 sustituciones respecto a B0 (98 train, 4
reserva). Su video/cámara individual y origen no están acreditados. No asumir
que son nuevos frames reales: confirmar si son capturas, ediciones o imágenes
sintéticas y documentar la consecuencia metodológica. Cambió también la
resolución. No declarar independencia por video ni causalidad por la postura.

## Calidad pendiente, sin corregir targets

`results/phase8_b1_r2_freeze/quality_review/` contiene:

- 19 hojas con las 302 predicciones lying_down, bbox, confianza y compatibilidad.
- `lying_detection_review.csv`: correcta / incorrecta / dudosa, persona y notas.
- `omission_review.csv`: 369 imágenes, para registrar vacas echadas omitidas
  (también imágenes sin ningún pseudo lying); enlaza los pares completos ya
  disponibles cuando existen. Revisar la imagen completa, no solo recortes.
- `provenance_review.csv`: 102 sustituciones; registrar evidencia/origen o
  mantener desconocido. Las observaciones no se incorporan como supervisión.
- `agent_visual_flags.csv`: alertas de inspección visual, no revisión humana
  certificada. Algunas cajas lying cubren el timestamp: 302 NO son 302 ejemplos
  correctos certificados.

No convertir revisiones humanas en correcciones de labels de entrenamiento.
Resolver/documentar las alertas y la aceptación del conjunto antes de autorizar
E5. El estado `ready` de bundle/runtime significa integridad técnica, no calidad
certificada ni autorización de entrenamiento.

## Configuraciones y controles

`configs/phase8/E5.yaml`, `E6.yaml`, `E7.yaml`: uniform/confidence/combined.
Comparten Teacher original (SHA-256
`8b23f0f677f9eea3421e4f1c25ccf9732e49b1cf91424c1bec8cefae5efb74b2`),
YOLOv8s, 150 épocas, 640, semilla42, optimizer auto, aumentos y receta de
aprendizaje de `configs/phase5/common.yaml`, sin validación ni early stopping.
MORAL/pérdida no cambian. Solo modo de peso/identificadores difieren entre los
tres nuevos runs. Se mantienen pisos .05 y exponentes1, sin balance de clases.

Todos los comandos siguientes son **para ejecución posterior autorizada**.
Ahora solo se ejecutaron checks/freeze y pruebas; no ZIP, Git ni entrenamientos.
Usar el Python del entorno ya aprobado, sin instalar dependencias. En Linux:

```bash
export PYTHONDONTWRITEBYTECODE=1
export YOLO_CONFIG_DIR="$PWD/results/ultralytics_config"
export MPLCONFIGDIR="$PWD/results/matplotlib_config"
```

### 1. Bundle: comprobar y crear después (no creado)

Los comandos de construcción se ejecutan en el checkout de investigación que
contiene `config.yaml`, el freeze y acceso a las imágenes. El checkout GitHub
sanitizado NO incluye esos datos: en el equipo remoto se verifica el bundle ya
extraído y se prepara su runtime, sin volver a generar pseudoetiquetas.

Solo contiene 369 imágenes train, Teacher, labels/CSV/summary/validación,
manifiesto train y versión. No incluye reserva, pilotos, B1-r1, modelo
morfológico (scores ya calculados), Students, revisión manual ni entornos.

```bash
python -m src.prepare_training_bundle --check --project-root . --dataset-version B1-r2 --experiment-group E5-E6-E7 --output cattle-sfda-training-bundle-b1-r2.zip
```

**Solo cuando se autorice crear el ZIP:**

```bash
python -m src.prepare_training_bundle --create --project-root . --dataset-version B1-r2 --experiment-group E5-E6-E7 --output cattle-sfda-training-bundle-b1-r2.zip
```

No confundir el SHA del Teacher, el ID del dataset y el futuro SHA del ZIP.
Calcular este último después de crearlo; todavía no existe.

### 2. Actualizar el código sin operaciones Git automáticas

Preparar un export sanitizado fuera del repositorio (destino nuevo):

```bash
python -m src.prepare_github_export --check --dataset-version B1-r2 --experiment-group E5-E6-E7 --destination "$HOME/cattle-sfda-export-b1-r2"
python -m src.prepare_github_export --copy --dataset-version B1-r2 --experiment-group E5-E6-E7 --destination "$HOME/cattle-sfda-export-b1-r2"
```

Revisar `EXPORT_ALLOWLIST.json`. Transferir solo ese código/configuración al
checkout del colaborador; el ZIP de datos se transfiere privadamente aparte.
No copiar results, datasets, checkpoints, entornos ni el repositorio padre a
GitHub. El exportador no ejecuta Git. Para actualizar un checkout local existente
sin Git y conservando respaldos de los archivos que cambian:

```bash
EXPORT="$HOME/cattle-sfda-export-b1-r2"
CHECKOUT=/ruta/al/checkout-del-colaborador
rsync -av --backup --suffix=.before-b1-r2 "$EXPORT/" "$CHECKOUT/"
```

Sustituir CHECKOUT por la ruta real. Estas copias y cualquier publicación
requieren autorización; no se ejecutaron. El export conserva compatibilidad B0.

### 3. Extraer a una carpeta nueva y verificar en GPU

Extraer el ZIP en `../phase8-training-bundle-b1-r2` sin sobrescribir nada.
Desde la raíz del checkout actualizado:

```bash
python -m src.prepare_training_bundle --verify-extracted --dataset-version B1-r2 --experiment-group E5-E6-E7 --bundle-root ../phase8-training-bundle-b1-r2
```

**Batch aún no aprobado.** El 16 de la config es una propuesta, no evidencia.
Los ejemplos usan 8 como propuesta conservadora, NO como valor histórico
confirmado ni como garantía de VRAM. Elegir/aprobar BATCH en el equipo GPU y usar
el mismo para E5/E6/E7 antes de bloquear el runtime.

```bash
BATCH=8
python -m src.prepare_training_runtime --project-root . --dataset-version B1-r2 --experiment-group E5-E6-E7 --bundle-root ../phase8-training-bundle-b1-r2 --runtime-dir results/phase8_runtime_b1_r2 --batch-size "$BATCH" --check-only
python -m src.prepare_training_runtime --project-root . --dataset-version B1-r2 --experiment-group E5-E6-E7 --bundle-root ../phase8-training-bundle-b1-r2 --runtime-dir results/phase8_runtime_b1_r2 --batch-size "$BATCH"
python -m src.run_phase5_experiment --dataset-version B1-r2 --experiment-group E5-E6-E7 --experiment E5 --runtime-dir results/phase8_runtime_b1_r2 --batch-size "$BATCH" --device 0 --check
python -m src.run_phase5_experiment --dataset-version B1-r2 --experiment-group E5-E6-E7 --experiment E6 --runtime-dir results/phase8_runtime_b1_r2 --batch-size "$BATCH" --device 0 --check
python -m src.run_phase5_experiment --dataset-version B1-r2 --experiment-group E5-E6-E7 --experiment E7 --runtime-dir results/phase8_runtime_b1_r2 --batch-size "$BATCH" --device 0 --check
python -m src.run_phase5_experiment --dataset-version B1-r2 --experiment-group E5-E6-E7 --experiment E5 --runtime-dir results/phase8_runtime_b1_r2 --batch-size "$BATCH" --device 0 --audit-batch
```

No sobrescribir un runtime/lock existente. El formato interno conserva los
nombres `configs/phase5` y `phase5_train.csv` por compatibilidad; el lock registra
explícitamente B1-r2 y E5/E6/E7. Los outputs oficiales son `results/phase8_runs/`.

## Batch efectivo: procedimiento y límites

1. Recuperar consola GPU anterior, OOM/reintentos, dataloader, acumulación y batch
   de checkpoints. Actualmente YAML/marcadores=16, checkpoints=8: **sin resolver**.
   Ultralytics8.4.163 puede dividir batch por2 tras OOM en la primera época;
   es una explicación posible, no una prueba de que ocurrió en B0.
2. Antes de E5: registrar GPU/VRAM/driver (`nvidia-smi`), versiones y batch
   aprobado. `--audit-batch` comprueba CUDA y tamaños del loader sin crear
   modelo/optimizador ni hacer inferencia o entrenamiento. Guarda
   `batch_preflight.json`. **No demuestra** que forward/backward quepan en VRAM.
3. Una prueba GPU forward/backward independiente, si se decide necesaria, requiere
   autorización adicional. No usar E5 --run como smoke: inicia 150 épocas.
   No se implementa ni se ejecuta un flag de smoke ficticio.
4. En el entrenamiento autorizado, el launcher registra args.batch,
   trainer.batch_size, loader.batch_size y tamaño/device del tensor real mediante
   callbacks/hook externo; `batch_evidence.json` incluye el último batch parcial,
   acumulación observada y nbs (no confundir microbatch con acumulación).
5. Si Ultralytics reduce el batch, el guard aborta antes del siguiente forward;
   conserva evidencia/parciales. No reanuda ni ajusta automáticamente. Si cambia
   el batch elegido, acordar un nuevo runtime común antes de iniciar la serie;
   no cambiarlo entre E5/E6/E7 ni sobre un lock iniciado.
6. Al verificar cada run se contrastan evidencia GPU por época, args.yaml,
   marcador y train_args de last/best. Si no se confirma el batch anterior,
   B0/B1-r2 conserva una limitación de comparabilidad; no afirmar que solo cambian
   los datos. E4 además quedó en95 épocas.

## Smoke GPU aislado (una época, únicamente con autorización específica)

### Interfaz portable recomendada (Linux y Windows)

Con el runtime preparado, batch aprobado y auditoría prospectiva ya realizada:

```bash
python -m src.run_gpu_smoke --runtime-dir results/phase8_runtime_b1_r2 --batch-size 8 --device 0 --name b1_r2_combined_batch8_1epoch --check
# Solo con autorización del smoke; fija una época, no150:
python -m src.run_gpu_smoke --runtime-dir results/phase8_runtime_b1_r2 --batch-size 8 --device 0 --name b1_r2_combined_batch8_1epoch --run
```

El8 es un candidato, no una garantía. `--check` nunca entrena. No existe un flag
`--smoke` en el launcher oficial. La receta inline de abajo se conserva como
referencia Linux; en Windows usar el módulo, no stdin/here-document, para evitar
que los procesos de carga de datos intenten repetir el código de inicio.

No se ejecutó esta prueba durante la integración. No existe `--smoke` en el
launcher: la receta siguiente invoca directamente el mismo trainer/modelo MORAL
con E7 combined, pero **epochs=1** y salida independiente. No invoca E7 --run,
no marca el lock oficial como iniciado, no edita sus configs ni modifica la pérdida.

Primero aprobar el batch común, verificar bundle/runtime, completar la auditoría
prospectiva de batch y registrar GPU/driver (`nvidia-smi`) y versiones. En Linux,
con el entorno GPU activo, configurar BATCH y un nombre nuevo. Si ya existe la
salida, elegir otro nombre explícitamente: nunca borrarla ni sobrescribirla.
El valor8 es solo ejemplo, no evidencia del batch histórico ni garantía de VRAM.

```bash
export BATCH=8
export SMOKE_NAME=b1_r2_combined_batch8_1epoch
python -u - <<'PY'
import json, os, time
from pathlib import Path
import torch
from ultralytics import YOLO
from src.run_phase5_experiment import validate_experiment, _load_experiment
from src.training_lifecycle import MoralTrainingOnlyTrainer
from src.moral.loss import MoralV8DetectionLoss
from src.batch_safety import attach_batch_guard

runtime = Path('results/phase8_runtime_b1_r2').resolve()
batch = int(os.environ['BATCH'])
name = os.environ['SMOKE_NAME']
if not name or Path(name).name != name or name in {'.', '..'}:
    raise ValueError('SMOKE_NAME debe ser un nombre simple nuevo')
root = Path('results/phase8_smoke').resolve()
output = root / name
if output.exists():
    raise FileExistsError(output)
check = validate_experiment('E7', '0', runtime, batch, 'B1-r2', 'E5-E6-E7')
experiment, common, _ = _load_experiment('E7', runtime, 'B1-r2')
prospective = json.loads((runtime/'batch_preflight.json').read_text())
assert prospective['batch_size'] == batch
assert prospective['dataset_version_id'] == check['version_id']
state = {'initial': None, 'finite_batches': 0, 'criterion': None}
started = time.monotonic()

def before(trainer):
    assert trainer.device.type == 'cuda' and trainer.args.epochs == 1
    assert trainer.args.val is False and trainer.args.patience == 0
    state['initial'] = {n: p.detach().cpu().clone()
                        for n, p in trainer.model.named_parameters() if p.requires_grad}
    torch.cuda.reset_peak_memory_stats(trainer.device)

def after_batch(trainer):
    assert isinstance(trainer.model.criterion, MoralV8DetectionLoss)
    assert torch.isfinite(trainer.loss).all()
    parts = trainer.loss_items.values() if isinstance(trainer.loss_items, dict) else trainer.loss_items
    assert all(torch.isfinite(value).all() for value in parts)
    state['criterion'] = type(trainer.model.criterion).__name__
    state['finite_batches'] += 1

def finish(trainer):
    changed = sum(not torch.equal(p.detach().cpu(), state['initial'][n])
                  for n, p in trainer.model.named_parameters() if n in state['initial'])
    assert changed > 0 and state['finite_batches'] > 0
    report = {'kind': 'diagnostic_smoke_NOT_official', 'epochs': 1,
              'experiment_recipe': 'E7 combined', 'dataset_version_id': check['version_id'],
              'batch': batch, 'criterion': state['criterion'], 'finite_batches': state['finite_batches'],
              'changed_parameter_tensors': changed, 'elapsed_seconds': time.monotonic()-started,
              'gpu': torch.cuda.get_device_name(trainer.device),
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(trainer.device),
              'peak_reserved_bytes': torch.cuda.max_memory_reserved(trainer.device),
              'validation': False, 'early_stopping': False}
    (Path(trainer.save_dir)/'smoke_report.json').write_text(json.dumps(report, indent=2)+'\n')

model = YOLO(check['teacher'], task='detect')
attach_batch_guard(model, batch, check['version_id'])
model.add_callback('on_train_start', before)
model.add_callback('on_train_batch_end', after_batch)
model.add_callback('on_train_end', finish)
model.train(trainer=MoralTrainingOnlyTrainer,
    data=experiment['data'], moral_images_csv=experiment['enriched_pseudolabel_images_csv'],
    moral_metadata_csv=experiment['enriched_pseudolabel_audit_csv'],
    moral_weight_mode='combined', moral_alpha=1., moral_beta=1., moral_w_min=common['moral']['w_min'],
    epochs=1, imgsz=common['image_size'], batch=batch, workers=common['workers'],
    seed=common['seed'], deterministic=common['deterministic'], pretrained=common['pretrained'],
    optimizer=common['optimizer'], cls_pw=0., val=False, patience=0,
    save=True, save_period=-1, resume=False, exist_ok=False, device='0', project=str(root), name=name,
    **common['optimizer_hyperparameters'],
    **{k: v for k, v in common['loss'].items() if k != 'cls_pw'}, **common['augmentations'])
assert (output/'weights/last.pt').is_file()
assert (output/'results.csv').is_file()
assert (output/'batch_evidence.json').is_file()
assert (output/'smoke_report.json').is_file()
print('Smoke terminado; revisar evidencia, pérdidas, checkpoint, GPU y logs antes de autorizar E5.')
PY
```

La receta se revisa estáticamente; la ejecución CUDA real sigue pendiente. Un
fallo de criterio, pérdida no finita, OOM o cambio de batch exige detenerse y
conservar toda salida parcial. El guard aborta antes de continuar con un batch
reducido; no significa que impida el primer intento interno de reducción de
Ultralytics. No quitar el guard ni modificar site-packages para continuar.
Solicitar aprobación antes de probar otro batch y preparar luego un runtime
oficial nuevo común si corresponde. El smoke nunca es resultado E5/E6/E7.

## Parche temporal de `val=False` y conservación de MORAL

El propósito del parche anterior era impedir validación automática pese a
`val=False`, incluida la evaluación final forzada por Ultralytics. No hay un
diff del parche temporal archivado en este checkout, por lo que no se certifica
su contenido exacto. La solución comprobable actual está en
`MoralDetectionTrainer.validate()` (retorna `({}, None)`) y `final_eval()`
(omite evaluación con val desactivada). No aplicar otro monkeypatch ni editar
Ultralytics instalado.

La pérdida sigue activa por `MoralDetectionTrainer.get_model()` →
`MoralDetectionModel.init_criterion()` → `MoralV8DetectionLoss`; el launcher
pasa explícitamente el trainer MORAL y los CSV/pesos por instancia. No sustituir
el trainer por `DetectionTrainer` estándar ni reemplazar `init_criterion()`
para silenciar validación. Los archivos `src/moral/` se preservaron idénticos.
Los tests de seguridad y el callback del smoke comprueban esta separación.

### Inicialización del loader con `val=False` (corrección posterior)

Se reportó en Windows un smoke que falló antes del primer forward: el motor
8.4.163 construye siempre `test_loader` en `_build_train_pipeline`, aunque
`val=False`. Los overrides `validate()` y `final_eval()` no cubrían ese arranque.
No fue una comprobación de VRAM ni un resultado oficial; conservar ese intento.

El adaptador externo `MoralTrainingOnlyTrainer` intercepta únicamente el loader
val desactivado y el validator. Devuelve dataset/labels vacíos, cero workers y
rechaza iteración, lectura de muestras o ejecución del validator. No devuelve
None ni reutiliza train como supuesta validación: el motor requiere metadatos
como `test_loader.dataset` para logging/max_det/cleanup. El pipeline upstream
de train, optimizador, scheduler, acumulación y escalado de decay se conserva.
`get_model`, criterio, dataset train, `validate` y `final_eval` se heredan sin
modificar `src/moral/` ni el paquete instalado. El campo trainer de las configs
identifica el núcleo MORAL; el preflight registra además el adaptador efectivo.

La regresión ejecuta la ruta real de construcción del pipeline con fixtures y
sin forward/backward; no equivale a haber validado CUDA real. Actualizar código,
repetir tests y comprobar un nombre smoke nuevo. No tocar el lock oficial ni
borrar salidas fallidas. Otro smoke requiere autorización específica adicional.

### 4. E5: ejecución futura, solo después de revisión y autorización

```bash
python -m src.run_phase5_experiment --dataset-version B1-r2 --experiment-group E5-E6-E7 --experiment E5 --runtime-dir results/phase8_runtime_b1_r2 --batch-size "$BATCH" --device 0 --run
python -m src.run_phase5_experiment --dataset-version B1-r2 --experiment-group E5-E6-E7 --experiment E5 --runtime-dir results/phase8_runtime_b1_r2 --batch-size "$BATCH" --verify-complete
```

Después, y solo si pasa la verificación, invocar E6 y luego E7 con los mismos
flags/batch. Nunca ejecutar en paralelo, borrar, sobrescribir ni reanudar
automáticamente. `last.pt` es el checkpoint principal; `best.pt` no es selección
por GT independiente.

## Recuperación privada de resultados

Para cada run de `results/phase8_runs/`, conservar `weights/last.pt` (principal),
`weights/best.pt` si existe, `args.yaml`, `results.csv`, `phase5_run.json`,
`batch_evidence.json`, consola/logs y gráficos disponibles. Adjuntar del runtime
`preflight.json`, `batch_preflight.json`, `experiment_lock.json` y configs;
registrar ID del dataset, GPU/driver, versiones, tiempos, batch, épocas y hashes
SHA-256 de checkpoints. Incluir el smoke como diagnóstico separado, no como run
oficial. No inventar archivos faltantes ni descartar salidas parciales.

Ejemplo de hashes en Linux, después de que existan los checkpoints:

```bash
sha256sum results/phase8_runs/E5_b1_r2_student_uniform/weights/last.pt
sha256sum results/phase8_runs/E6_b1_r2_student_confidence/weights/last.pt
sha256sum results/phase8_runs/E7_b1_r2_student_combined/weights/last.pt
```

Transferir privadamente las carpetas de resultados. Crear ZIP de resultados
solo con autorización, excluyendo imágenes, bundle, entornos y caches.
**No usar Git/GitHub para checkpoints o resultados.**

### Evaluación exploratoria posterior

No se ejecutó evaluación nueva. Tras obtener last.pt de E5/E6/E7:

```bash
python -m src.evaluate_preliminary --dataset-version B1-r2 --experiment-group E5-E6-E7 --output results/phase8_preliminary_b1_r2 --runs-root results/phase8_runs
```

Usa el mismo piloto de desarrollo retrospectivo30/537/462/75, CPU, imgsz640,
conf mínimaAP .001, NMS .70, max_det300, punto operativo conf.25/IoU.50,
AP Ultralytics8.4.163 y agregación micro para P/R/F1. Sin postfiltro morfológico.
No altera resultados E0/E1/E3/E4. No es test independiente, no se certifica
independencia por video ni generalización. La procedencia/revisión humana del
piloto no está documentada independientemente; los valores no prueban causalidad.
