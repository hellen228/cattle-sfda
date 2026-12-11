# Windows / PowerShell — B1-r2, E5/E6/E7

Instrucciones para ejecución manual posterior. No se ejecutó entrenamiento ni
se validó aún un equipo Windows/CUDA real. No pegar bloques Bash (`export`,
`BATCH=8`, `<<'PY'`, `rsync`) en PowerShell. El smoke ahora tiene un módulo
Python portable con guard de inicio para los workers de Windows.

## 1. Equipo y entorno: detenerse si faltan datos

La RTX2080Ti es compatible con CUDA y normalmente tiene11GB; comprobar VRAM y
driver reales. La versión CUDA que muestra nvidia-smi no es un toolkit instalado.
Python3.11 fue declarado por el colaborador; la referencia fue3.12.3. Se
recomienda Python3.12 en paralelo, sin desinstalar3.11. Usar3.11 requiere comprobar
builds GPU/dependencias y registrar/aprobar la desviación; no asumir compatibilidad
de cualquier wheel. No instalar dependencias hasta revisar el driver y aprobar
la pareja torch/torchvision. Ultralytics debe ser8.4.163.

Desde PowerShell (no modifica el entorno):

```powershell
nvidia-smi
if ($LASTEXITCODE -ne 0) { throw 'No se pudo consultar la GPU NVIDIA.' }
py -0p
Get-PSDrive -PSProvider FileSystem
```

Seleccionar wheels CUDA con las instrucciones oficiales de PyTorch y el driver:
https://pytorch.org/get-started/locally/ . No instalar un toolkit completo ni una
build CPU por defecto. Esta guía no inventa un comando pip sin conocer el driver.

Cuando se autorice crear el entorno, desde el repo, si Python3.12 está instalado:

```powershell
py -3.12 -m venv .venv-gpu
if ($LASTEXITCODE -ne 0) { throw 'No se creó el entorno; revisar Python disponible.' }
```

Instalar solo las dependencias aprobadas; no se ejecuta ninguna instalación aquí.
No es necesario activar el entorno ni cambiar ExecutionPolicy: usar su Python
directamente. No reutilizar el entorno virtual de Linux.

## 2. Abrir el checkout actualizado y comprobar el entorno

Ejemplo de estructura (sustituir C:\Investigacion por la carpeta real):

```text
C:\Investigacion\
  cattle-sfda\
  cattle-sfda-training-bundle-b1-r2.zip
  phase8-training-bundle-b1-r2\   # se crea al extraer a carpeta nueva
```

```powershell
Set-Location 'C:\Investigacion\cattle-sfda'
$ErrorActionPreference = 'Stop'
$Python = (Resolve-Path '.\.venv-gpu\Scripts\python.exe').Path

# PowerShell 5.1 no convierte siempre un exit != 0 de Python en excepción.
# Usar este helper y no continuar tras un error de un comando nativo.
function Invoke-PythonChecked {
    & $Python @args
    if ($LASTEXITCODE -ne 0) { throw "Python falló (exit $LASTEXITCODE). Detenerse y conservar salidas." }
}

$env:PYTHONDONTWRITEBYTECODE = '1'
$env:YOLO_CONFIG_DIR = Join-Path $PWD.Path 'results\ultralytics_config'
$env:MPLCONFIGDIR = Join-Path $PWD.Path 'results\matplotlib_config'
New-Item -ItemType Directory -Force -Path $env:YOLO_CONFIG_DIR | Out-Null
New-Item -ItemType Directory -Force -Path $env:MPLCONFIGDIR | Out-Null

Invoke-PythonChecked -m pip check
Invoke-PythonChecked -c "import sys, torch, torchvision, ultralytics; print(sys.version); print(torch.__version__, torchvision.__version__, ultralytics.__version__); print('CUDA:', torch.version.cuda, torch.cuda.is_available()); assert torch.cuda.is_available(); assert ultralytics.__version__ == '8.4.163'; print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_properties(0).total_memory); print(torch.ones(1, device='cuda'))"
Invoke-PythonChecked -m unittest discover -s tests -v
```

Las pruebas usan fixtures sintéticos, no entrenan modelos. La creación de un
tensor CUDA no demuestra que el batch del modelo quepa en VRAM. Guardar versiones,
salida de nvidia-smi y `pip freeze` en los logs locales, nunca como datos en Git.

## 3. Bundle: hash y extracción sin sobrescribir

El colaborador recibe el ZIP por separado, no desde GitHub. No usar el hash del
ZIP B0 ni el hash del Teacher como si fueran el SHA-256 del ZIP B1-r2. Pedir el
hash del ZIP B1-r2 realmente entregado a la investigadora y comprobarlo:

```powershell
$Parent = Split-Path $PWD.Path -Parent
$Zip = Join-Path $Parent 'cattle-sfda-training-bundle-b1-r2.zip'
$Bundle = Join-Path $Parent 'phase8-training-bundle-b1-r2'
$ExpectedZipSha256 = Read-Host 'Pega el SHA-256 del ZIP B1-r2 comunicado por la investigadora'
if ($ExpectedZipSha256 -notmatch '^[0-9a-fA-F]{64}$') { throw 'SHA-256 esperado inválido; no extraer.' }
$ActualZipSha256 = (Get-FileHash -LiteralPath $Zip -Algorithm SHA256).Hash
if ($ActualZipSha256 -ne $ExpectedZipSha256) { throw 'El hash del ZIP no coincide; detenerse.' }
if (Test-Path -LiteralPath $Bundle) { throw 'El destino ya existe; no sobrescribir ni borrar.' }
Expand-Archive -LiteralPath $Zip -DestinationPath $Bundle
Invoke-PythonChecked -m src.prepare_training_bundle --verify-extracted --dataset-version B1-r2 --experiment-group E5-E6-E7 --bundle-root $Bundle
```

## 4. Runtime nativo de Windows y preflights (sin entrenamiento)

No copiar el runtime Linux: contiene rutas locales. El bundle es portable; el
runtime se genera en el equipo Windows. Los nombres internos phase5 se conservan
por compatibilidad, pero el lock identifica B1-r2/E5/E6/E7.

**Batch8 es solo un candidato**. Acordar/aprobar el valor antes de preparar el
runtime, usar el mismo para los tres experimentos y no cambiarlo a mitad de serie.

```powershell
$Batch = 8
$Runtime = 'results/phase8_runtime_b1_r2'
Invoke-PythonChecked -m src.prepare_training_runtime --project-root . --dataset-version B1-r2 --experiment-group E5-E6-E7 --bundle-root $Bundle --runtime-dir $Runtime --batch-size $Batch --check-only
Invoke-PythonChecked -m src.prepare_training_runtime --project-root . --dataset-version B1-r2 --experiment-group E5-E6-E7 --bundle-root $Bundle --runtime-dir $Runtime --batch-size $Batch
foreach ($Experiment in @('E5', 'E6', 'E7')) {
    Invoke-PythonChecked -m src.run_phase5_experiment --dataset-version B1-r2 --experiment-group E5-E6-E7 --experiment $Experiment --runtime-dir $Runtime --batch-size $Batch --device 0 --check
}
Invoke-PythonChecked -m src.run_phase5_experiment --dataset-version B1-r2 --experiment-group E5-E6-E7 --experiment E5 --runtime-dir $Runtime --batch-size $Batch --device 0 --audit-batch
```

Si ya hay runtime o batch_preflight, el programa no sobrescribe. No borrar salidas
para forzar un reintento; inspeccionar y acordar otra carpeta si corresponde.
La auditoría de batch solo inspecciona loader/CUDA; no hace forward/backward.

## 5. Smoke portable: una época, NO un experimento oficial

### Si falló el intento anterior durante la creación del loader val

Ultralytics8.4.163 intenta construir ese loader incluso con val=False. La entrada
del smoke/launcher usa ahora `MoralTrainingOnlyTrainer`, un adaptador externo que
no lee imágenes de validación: solo ofrece metadatos vacíos y bloquea iteración
y evaluación. Se conservan la pérdida y todo el núcleo `src/moral/` sin cambios.

Conservar `results/phase8_smoke/b1_r2_combined_batch8_1epoch/` y su log. No borrar,
sobrescribir ni reanudarlo. Después de actualizar el código, repetir primero los
tests. Para el próximo **check**, usar otro nombre, por ejemplo:

```powershell
$SmokeName = "b1_r2_combined_batch${Batch}_1epoch_retry1"
Invoke-PythonChecked -m src.run_gpu_smoke --runtime-dir $Runtime --batch-size $Batch --device 0 --name $SmokeName --check
```

Ese check no entrena. Un nuevo `--run` sigue requiriendo autorización específica;
batch8 no está validado en VRAM por el fallo anterior. No recrear ni modificar
el runtime/lock oficial si sus datos/configs no cambiaron.

Para un primer smoke, `src.run_gpu_smoke` sustituye el here-document Bash. Es un módulo con
`if __name__ == '__main__'` y `multiprocessing.freeze_support()`; no ejecuta
entrenamiento al importarse en un worker Windows. Mantiene el trainer y criterio
MORAL, E7 combined, los aumentos y el batch acordado, pero fija **una época**.
No cambia los150 epochs ni marca el lock oficial como iniciado.

```powershell
$SmokeName = "b1_r2_combined_batch${Batch}_1epoch"
Invoke-PythonChecked -m src.run_gpu_smoke --runtime-dir $Runtime --batch-size $Batch --device 0 --name $SmokeName --check
```

Ese `--check` no entrena. **Solo después de autorización específica del smoke**:

```powershell
Invoke-PythonChecked -m src.run_gpu_smoke --runtime-dir $Runtime --batch-size $Batch --device 0 --name $SmokeName --run
```

Inspeccionar `results/phase8_smoke/<nombre>/smoke_report.json`,
`batch_evidence.json`, `results.csv`, `weights/last.pt` y consola. El smoke
comprueba criterio MORAL, pérdidas finitas, actualización de parámetros, tensores
CUDA y registra memoria máxima/tiempo. No certifica calidad de pseudoetiquetas.

Si falla, conservar todo y detenerse. No utilizar E5 `--run` como smoke: son150
épocas. El guard aborta ante reducción automática de batch tras OOM; no continuar
con batch reducido ni modificar Ultralytics/MORAL para ignorarlo. Si se necesita
otro batch, pedir aprobación y preparar un runtime común nuevo antes de E5.

## 6. E5 y siguientes: solo con autorización de entrenamiento completo

Revisar previamente la calidad/procedencia de las sustituciones: hay alertas de
pseudo lying sobre timestamps. No convertir la revisión humana en corrección
directa de targets. Sin independencia por video verificada, mantener la limitación.

```powershell
Invoke-PythonChecked -m src.run_phase5_experiment --dataset-version B1-r2 --experiment-group E5-E6-E7 --experiment E5 --runtime-dir $Runtime --batch-size $Batch --device 0 --run
Invoke-PythonChecked -m src.run_phase5_experiment --dataset-version B1-r2 --experiment-group E5-E6-E7 --experiment E5 --runtime-dir $Runtime --batch-size $Batch --verify-complete
```

Continuar con E6 y después E7 solo si cada run pasa su verificación. No ejecutar
los tres en paralelo ni reiniciar/reanudar automáticamente. La validación
automática y early stopping permanecen desactivados; la pérdida MORAL no cambia.

## 7. Batch histórico y entrega

B0 tiene batch16 en args.yaml/marcadores y batch8 en checkpoints: efectivo
anterior no confirmado. No adoptar8 ni16 como certeza; no afirmar comparabilidad
perfecta B0/B1-r2. La evidencia nueva registra args/trainer/loader, tensor real,
nbs y acumulación. El último batch parcial no es una reducción automática.

Después de E5, por ejemplo:

```powershell
$Run = 'results/phase8_runs/E5_b1_r2_student_uniform'
$Evidence = Get-Content (Join-Path $Run 'batch_evidence.json') -Raw | ConvertFrom-Json
$Evidence | Select-Object status, expected_batch, configured_args_batch, trainer_batch_size, loader_batch_size, devices, nominal_nbs, accumulate_observed
Get-FileHash (Join-Path $Run 'weights/last.pt') -Algorithm SHA256
```

Recuperar privadamente last.pt, best.pt si existe, args.yaml, results.csv,
phase5_run.json, batch_evidence.json, logs/plots y la evidencia/configs/lock del
runtime; incluir GPU/driver, versiones, tiempo, épocas, batch e incidencias.
No subir checkpoints, datos, ZIP, entornos ni resultados a GitHub. La prueba en
Windows real, la VRAM efectiva y el driver siguen pendientes de confirmación.
