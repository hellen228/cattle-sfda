# AGENTS.md — Entrenamiento remoto de MORAL-YOLO

## Alcance de este checkout privado

Este repositorio conserva su historial Git. La incorporación B1-r2 se realiza
solo desde `EXPORT_ALLOWLIST.json`: código, configuración, tests y documentación.
No copiar datasets, checkpoints, ZIP, entornos, secretos ni resultados de los
directorios de investigación. No ejecutar commit/push ni entrenamientos sin
autorización nueva. Se permiten comprobaciones Git de solo lectura.

Tras el merge, el usuario autorizó corregir la portabilidad y retirar del índice
Git `config.yaml` y `manifests/` conservándolos en disco. La limpieza queda
preparada para un commit correctivo manual: no ejecutar commit/push ni reescribir
historial. No volver a añadir esos archivos ignorados. Las guías/scripts/tests
históricos revisados permanecen en la allow-list; no ejecutarlos en remoto sin
los datos externos necesarios. El entrenamiento remoto usa solo el bundle/runtime.

El flujo activo es E5/E6/E7; las secciones originales E1/E3/E4 que siguen son
referencia B0 y no deben eliminarse ni cambiar sus conteos.

## Extensión B1-r2 / E5–E6–E7

- Leer `docs/b1_r2_experiments.md` además de los documentos históricos.
- B0 es DatasetB original; B1-r1 es solo diagnóstico y no tiene ya su conjunto
  raw completo. Nunca unir sus labels/manifiestos con NewDatasetB actual.
- B1-r2 es NewDatasetB y `results/phase7_dataset_b1_revision2/`; freeze aprobado
  en `results/phase8_b1_r2_freeze/`, 369 train, 6753 stand + 302 lying=7055.
  Mantener los conteos B0 de las secciones históricas, sin reemplazarlos globalmente.
- E5/E6/E7 usan uniform/confidence/combined, mismos Teacher, MORAL, 150 épocas,
  imgsz640, semilla42, receta/aumentos/optimizador comunes y val=false/patience0.
- La selección fue humana informada por clase, NO completamente automática.
  Procedencia de las sustituciones pendiente: no asumir frames reales ni
  independencia por video. Hay alertas de pseudo lying sobre timestamps;
  revisar las302 y registrar omisiones sin corregir directamente targets.
- La congelación/preparación se hizo en la computadora de investigación. Este
  checkout recibe el código sanitizado, no los artefactos locales de results.
  La integración actual permite copiar/editar los archivos autorizados y probar
  infraestructura; NO ejecutar entrenamiento (ni smoke), instalación, commit ni push.
- Seleccionar explícitamente dataset/grupo en los comandos nuevos; nunca usar
  diagnóstico461 como train. Bundle nuevo separado, no crearlo hasta autorización.
- Batch anterior: YAML/marcadores16 frente a checkpoints8, efectivo no confirmado.
  No resolver por suposición. Registrar GPU, loader y tensor real con el guard
  externo y checkpoint train_args. Si reduce batch tras OOM, detenerse sin
  reanudar ni cambiar el lock. Mismo batch efectivo para E5/E6/E7.
- No modificar `src/moral/`, AAgainPFC, NewDatasetB ni resultados previos.
  Preparar comandos solamente y detenerse antes de entrenar.

### Bundle y runtime B1-r2

El bundle nuevo es **`cattle-sfda-training-bundle-b1-r2.zip`**, transferido
privadamente fuera de Git. Su SHA-256 debe calcularse después de crearlo: el
SHA del ZIP B0 documentado más abajo NO corresponde al bundle B1-r2. El Teacher
inicial sigue siendo el original, SHA-256
`8b23f0f677f9eea3421e4f1c25ccf9732e49b1cf91424c1bec8cefae5efb74b2`.
El identificador del dataset está en `configs/datasets/b1_r2_version.json`.

Extraer a una carpeta nueva, nunca sobre B0. Con el entorno GPU ya aprobado:

```bash
python -m src.prepare_training_bundle --verify-extracted --dataset-version B1-r2 --experiment-group E5-E6-E7 --bundle-root ../phase8-training-bundle-b1-r2
```

Elegir/aprobar un único batch antes de E5; **8 y 16 son propuestas, no batch
efectivo confirmado**. Usar siempre `--batch-size` explícito con el valor aprobado
al preparar `results/phase8_runtime_b1_r2` y al comprobar/ejecutar E5, E6 y E7.
Los comandos completos están en `docs/b1_r2_experiments.md`. No sobrescribir
runtimes, locks, smoke ni runs existentes.

### Batch efectivo y prueba GPU breve

En Windows usar `docs/windows_training_b1_r2.md` y el módulo
`python -m src.run_gpu_smoke` (una época explícita, con `--check`/`--run`).
No pegar here-documents Bash en PowerShell ni lanzar entrenamiento a nivel
superior de un script importado por workers. El módulo protege su inicio y usa
`multiprocessing.freeze_support()`. Python3.11/RTX2080Ti fueron declarados, pero
el driver y las wheels GPU compatibles aún deben comprobarse; preferir la
referencia3.12 en un entorno aislado sin reemplazar Python3.11. No instalar ni
entrenar automáticamente. Las instrucciones de smoke son preparación, no permiso.

1. Registrar GPU/VRAM/driver, versiones y batch propuesto. Ejecutar los tres
   `--check` y el `--audit-batch` de E5 sobre el runtime nuevo. Este último no
   hace forward/backward y NO demuestra que el entrenamiento quepa en VRAM.
2. Con autorización específica, seguir la receta Python de **una época E7
   combined** en `docs/b1_r2_experiments.md`, sección «Smoke GPU aislado».
   Usa el trainer y pérdida MORAL existentes, guarda en `results/phase8_smoke/`,
   no modifica el lock oficial ni los 150 epochs de E5/E6/E7. No hay flag
   `--smoke`: no inventarlo ni usar E5 `--run` como prueba breve.
3. Comprobar criterio `MoralV8DetectionLoss`, tensores CUDA, pérdidas finitas,
   actualización de parámetros, checkpoint/logs, VRAM máxima y ausencia de
   validación automática. Si falla, conservar salidas y detenerse.
4. Comparar `args.batch`, `trainer.batch_size`, `train_loader.batch_size` y el
   tamaño real de `batch['img']` en `batch_evidence.json`. El último batch parcial
   es esperado; la acumulación/nbs no equivale al microbatch físico.
5. Ultralytics puede reducir batch automáticamente tras OOM. El guard externo
   detecta el cambio y aborta antes del siguiente forward; **no continuar con
   batch reducido**, no desactivar el guard ni parchear Ultralytics. Si se
   necesita bajar batch, pedir aprobación y crear un nuevo runtime común antes
   de iniciar la serie; no reanudar/reiniciar automáticamente ni editar locks.
6. Historial B0: args.yaml/marcadores dicen16 y checkpoint train_args dice8;
   no se conoce el efectivo. La reducción OOM es solo una explicación posible.
   No afirmar que B0/B1-r2 difieren únicamente en sus datos. E4 además es parcial95.

### `val=False`, parche histórico y pérdida personalizada

La solución local actual ya implementa `MoralDetectionTrainer.validate()`
retornando `({}, None)` y `final_eval()` sin evaluación cuando `val=False`,
incluida la validación final forzada por Ultralytics. Esto cubre el propósito
del parche temporal anterior; no aplicar un segundo monkeypatch ni editar
site-packages. No se conserva aquí un diff verificable de ese parche temporal:
no inventar su contenido o atribuirle cambios de la pérdida.

**No sustituir el trainer por el estándar para eludir validación.** La cadena
efectiva usa `YOLO.train(trainer=MoralTrainingOnlyTrainer)` →
`MoralDetectionTrainer.get_model()` heredado →
`MoralDetectionModel.init_criterion()` → `MoralV8DetectionLoss`. `get_model()`
debe construir `MoralDetectionModel`; conservar `moral_images_csv`,
`moral_metadata_csv`, modo, alpha/beta y w_min. La validación desactivada no
desactiva la pérdida MORAL de entrenamiento. Ejecutar los tests de seguridad
antes de entrenar; la receta smoke verifica también el criterio real.

El usuario autorizó la capa externa `src/training_lifecycle.py` y tests para la
construcción incondicional de `test_loader` en Ultralytics8.4.163. Con val=False
solo se suministran metadatos vacíos: no dataset real, no workers val, no
iteración ni ejecución del validator. Mantener intacto `src/moral/` y el pipeline
upstream de optimizador/scheduler/acumulación. No aplicar monkeypatch al paquete.
Actualizar código y repetir tests antes de proponer un smoke con nombre nuevo;
la autorización de este arreglo NO autoriza reintentar smoke ni entrenamientos.
Conservar el smoke fallido y logs, no marcar experimentos oficiales como iniciados.

### Recuperar E5/E6/E7

Ejecutar secuencialmente y usar `--verify-complete` después de cada run. Recuperar
las carpetas separadas de `results/phase8_runs/`: `weights/last.pt` (principal),
`best.pt` si existe, `args.yaml`, `results.csv`, `phase5_run.json`,
`batch_evidence.json`, logs y gráficos existentes. Incluir también preflight,
`batch_preflight.json`, lock/configs del runtime, versión del dataset, hashes
SHA-256 de checkpoints, GPU/driver, versiones, épocas, tiempos e incidencias.
No inventar archivos que no se generaron. Preservar salidas parciales ante fallo.
Transferir resultados privadamente; si se autoriza un ZIP de resultados, excluir
imágenes, bundle, entornos y cachés. No incluir resultados/checkpoints en Git.

## Objetivo y permisos

Ayuda al colaborador a ejecutar E1, E3 y E4 en su computadora con GPU. El código ya está implementado. Lee `README.md`, `docs/remote_training_guide.md`, `docs/experimental_protocol.md` y el launcher antes de actuar. Si esta guía y el código difieren, informa la discrepancia y no inventes flags.

Puedes inspeccionar archivos, ejecutar comprobaciones y preparar el entorno. Pide autorización antes de instalar dependencias, modificar código/configuraciones, ejecutar cualquier entrenamiento (incluido smoke), borrar archivos o publicar resultados. No regeneres pseudoetiquetas, no descargues datasets adicionales, no clones AAgainPFC ni modifiques Ultralytics instalado. No subas datos ni checkpoints a GitHub. No ejecutes los tres entrenamientos en paralelo.

## 1. Datos y diseño experimental

- YOLOv8s, adaptación source-free para posturas bovinas. Teacher inicial idéntico para todos los runs.
- E1: peso uniforme 1; E3: confianza del Teacher; E4: confianza × compatibilidad morfológica. E3/E4 tienen peso mínimo 0.05; exponentes actuales 1.
- 369 imágenes `legacy_train`, 6878 pseudoetiquetas: 6842 stand (0), 36 lying_down (1). No son ground truth.
- Semilla 42, imgsz 640, batch previsto 16, presupuesto configurado previamente de 150 épocas (confirmar en configs). Mantener iguales datos, inicialización, augmentations, optimizador, presupuesto y batch. Solo cambia el modo de ponderación y los identificadores de ejecución. No activar balance de clases ni validación con pseudoetiquetas.
- Validación desactivada y patience=0. Usar `last.pt` como checkpoint principal; `best.pt` no representa selección con anotaciones reales. No interpretar las pérdidas ponderadas como métricas comparables de detección.

## 2. Inspeccionar equipo antes de instalar

Determina sistema operativo, arquitectura, Python disponible, RAM, espacio libre, GPU, VRAM y driver. Ejecuta `nvidia-smi` si es NVIDIA; en Windows también puedes usar `Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion`. Comprueba `python --version` (o `py -0p` en Windows). En Linux usa `uname -m`, `free -h` y `df -h .`; en PowerShell `Get-PSDrive -PSProvider FileSystem`.

No asumas que cualquier GPU soporta CUDA. Si es AMD/Intel o CUDA no está disponible, detente y presenta opciones; no sustituyas silenciosamente GPU por CPU. La versión CUDA que muestra nvidia-smi no equivale a un toolkit instalado. No instales un toolkit CUDA completo por defecto.

## 3. Preparar entorno aislado

Inspecciona `requirements.txt` y las restricciones del código. El entorno de referencia fue Python 3.12.3, torch 2.14.0+cpu, torchvision 0.29.0+cpu y Ultralytics 8.4.163. Selecciona una pareja torch/torchvision GPU compatible con el driver y arquitectura usando las instrucciones oficiales de PyTorch (https://pytorch.org/get-started/locally/). Prioriza las versiones de referencia si hay builds compatibles; si no, documenta la desviación y pide aprobación. No instales a ciegas una build CPU desde requirements ni permitas que una instalación posterior reemplace la build GPU.

Crear entorno, previa autorización:

```powershell
# Windows PowerShell, desde el repo
py -3.12 -m venv .venv-gpu
.\.venv-gpu\Scripts\Activate.ps1
```

```bash
# Linux, desde el repo
python3.12 -m venv .venv-gpu
source .venv-gpu/bin/activate
```

Si la activación falla, usa directamente el ejecutable Python del entorno. No cambies políticas globales del sistema. Instala las dependencias aprobadas y comprueba:

```bash
python -m pip check
python -c "import torch, torchvision, ultralytics; print(torch.__version__, torchvision.__version__, ultralytics.__version__); print('CUDA:',torch.version.cuda,torch.cuda.is_available()); assert torch.cuda.is_available(); assert ultralytics.__version__=='8.4.163'; print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_properties(0).total_memory); print(torch.ones(1,device='cuda'))"
```

Registra `python -m pip freeze`, versiones y salida de nvidia-smi. Ejecuta las pruebas disponibles según la documentación del repo antes de entrenar. No ignores errores.

## 4. Extraer y verificar bundle

El colaborador recibirá el ZIP por separado. Mantén esta estructura (el ZIP no tiene carpeta raíz interna):

```text
Investigacion/
  cattle-sfda/                 # repo clonado
  phase5-training-bundle/      # extraer contenido aquí
    integrity_manifest.json
    images/
    models/teacher.pt
    manifests/phase5_train.csv
    pseudolabels/
```

SHA-256 del ZIP entregado: `00d16a7ae3225d491162143d0b9d2c4f7786e3aa55fb818a7119fbd0570b9240`.

PowerShell: `Get-FileHash <ruta-del-zip> -Algorithm SHA256`. Linux: `sha256sum <ruta-del-zip>`. Extrae a una carpeta nueva, sin sobrescribir archivos existentes. Desde la raíz del repo, con el entorno activo:

```bash
python -m src.prepare_training_bundle --verify-extracted --bundle-root ../phase5-training-bundle
```

El ZIP original fue comprobado: 744 archivos con hashes coincidentes, más el manifiesto de integridad. Teacher SHA-256: `8b23f0f677f9eea3421e4f1c25ccf9732e49b1cf91424c1bec8cefae5efb74b2`. Detente si hay discrepancias, archivos faltantes o conteos diferentes. No edites el bundle para forzar una validación exitosa.

## 5. Preparar runtime y preflights

Desde la raíz del repo. Configura las rutas de Ultralytics y Matplotlib dentro del proyecto si la guía lo requiere. En PowerShell:

```powershell
$env:YOLO_CONFIG_DIR = Join-Path $PWD 'results/ultralytics_config'
$env:MPLCONFIGDIR = Join-Path $PWD 'results/matplotlib_config'
$env:PYTHONDONTWRITEBYTECODE = '1'
```

En Linux:

```bash
export YOLO_CONFIG_DIR="$PWD/results/ultralytics_config"
export MPLCONFIGDIR="$PWD/results/matplotlib_config"
export PYTHONDONTWRITEBYTECODE=1
```

Los comandos siguientes son de una línea y sirven en ambas terminales. El punto representa la raíz actual del repo. El batch 16 es provisional hasta comprobar VRAM.

```bash
python -m src.prepare_training_runtime --project-root . --bundle-root ../phase5-training-bundle --batch-size 16
python -m src.run_phase5_experiment --experiment E1 --runtime-dir results/phase5_runtime --batch-size 16 --device 0 --check
python -m src.run_phase5_experiment --experiment E3 --runtime-dir results/phase5_runtime --batch-size 16 --device 0 --check
python -m src.run_phase5_experiment --experiment E4 --runtime-dir results/phase5_runtime --batch-size 16 --device 0 --check
```

Confirma que las tres comprobaciones pasan, que las rutas son locales, que no se requiere AAgainPFC y que los resultados se escribirán dentro del repo. Registra el commit (`git rev-parse HEAD`) y el presupuesto efectivo.

## 6. Smoke GPU antes de runs completos

Prepara una prueba de una época con E4 (combined) en una carpeta/runtime independiente de los experimentos oficiales. Inspecciona el launcher y la guía para determinar cómo hacerlo; no existe un flag de smoke confirmado en esta guía. Si falta soporte, propone el cambio mínimo y solicita aprobación antes de implementarlo. No uses el comando oficial --run como smoke: podría iniciar 150 épocas.

Con autorización, ejecuta el smoke. Comprueba forward/backward, actualización de parámetros, pérdidas finitas, ausencia de OOM, checkpoint y logs, uso real de GPU, VRAM máxima aproximada y duración de época. Verifica que no se realiza validación automática. Estima tiempo total para los tres runs a partir del tiempo medido, sin prometer una duración exacta.

Si batch 16 no cabe, propone un batch menor y repite la prueba con autorización. Fija el mismo batch y presupuesto para E1/E3/E4 antes de iniciar E1; prepara un runtime oficial consistente mediante los mecanismos documentados. No sobrescribas un runtime bloqueado ni cambies batch a mitad de la serie. El smoke no se considera un resultado oficial.

## 7. Entrenamientos oficiales

Solicita aprobación del presupuesto definitivo y del batch. Ejecutar secuencialmente, verificando cada run antes de continuar. Los ejemplos usan batch 16: sustituir todas las apariciones por el valor aprobado si es diferente. Si cambia el presupuesto, usar únicamente el mecanismo soportado por el código, documentando el cambio idéntico para los tres.

```bash
python -m src.run_phase5_experiment --experiment E1 --runtime-dir results/phase5_runtime --batch-size 16 --device 0 --run
python -m src.run_phase5_experiment --experiment E1 --runtime-dir results/phase5_runtime --batch-size 16 --verify-complete
```

```bash
python -m src.run_phase5_experiment --experiment E3 --runtime-dir results/phase5_runtime --batch-size 16 --device 0 --run
python -m src.run_phase5_experiment --experiment E3 --runtime-dir results/phase5_runtime --batch-size 16 --verify-complete
```

```bash
python -m src.run_phase5_experiment --experiment E4 --runtime-dir results/phase5_runtime --batch-size 16 --device 0 --run
python -m src.run_phase5_experiment --experiment E4 --runtime-dir results/phase5_runtime --batch-size 16 --verify-complete
```

Si falla un comando, detente. Conserva logs y checkpoints parciales. No borres ni sobrescribas runs; no reinicies ni reanudes automáticamente. Informa el error exacto y propone una recuperación compatible con el protocolo. No ajustes hiperparámetros para favorecer una variante.

## 8. Entrega de resultados

Localiza las carpetas separadas bajo `results/phase5_runs/`. Para cada experimento entrega `weights/last.pt`, `weights/best.pt` si existe, `args.yaml`, `results.csv`, logs, gráficos disponibles, marcador de finalización e informe de verificación. Incluye configuración efectiva, hashes SHA-256 de checkpoints, commit, versiones, GPU/driver, tiempo, batch, épocas completadas, semilla y cualquier incidencia. No inventes nombres de archivos faltantes: inspecciona las salidas reales.

Prepara un ZIP separado de resultados (con autorización), sin incluir imágenes, bundle, entornos virtuales ni caches. Transfiérelo privadamente a la investigadora. No evalúes sobre las pseudoetiquetas ni afirmes que MORAL mejora el rendimiento: la evaluación con anotaciones reales se realizará aparte.

## 9. Primer informe que debes entregar

Antes de cualquier entrenamiento oficial, comunica: equipo y VRAM, entorno seleccionado, resultado de CUDA, integridad del bundle, resultado de pruebas/preflights, propuesta de smoke, batch y presupuesto, espacio disponible y bloqueos. Espera aprobación para entrenar. Al finalizar, comunica el estado de E1/E3/E4 y la ubicación de todos los entregables.
