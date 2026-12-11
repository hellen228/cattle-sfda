# Entrenamiento remoto E1/E3/E4

> La compatibilidad de arranque con `val=False` se implementa fuera de MORAL en
> `src/training_lifecycle.py`, usado por ambos launchers. Evita cargar validación
> durante la inicialización sin modificar pérdida, datos train u optimizador.

> **PowerShell B1-r2:** usar [windows_training_b1_r2.md](windows_training_b1_r2.md),
> con variables `$env:`, `$Batch`, Python directo del venv y comandos comprobados
> por exit code. El smoke portable es `python -m src.run_gpu_smoke`, no `<<'PY'`.

> **B1-r2 / E5–E6–E7:** seguir [b1_r2_experiments.md](b1_r2_experiments.md).
> Las herramientas admiten `--dataset-version B1-r2 --experiment-group E5-E6-E7`.
> B0 sigue siendo el default compatible; no sustituir sus conteos por los nuevos.
> Bundle nuevo `cattle-sfda-training-bundle-b1-r2.zip`, todavía NO creado;
> runtime y runs nuevos, con batch aprobado común y evidencia GPU real.
> No usar B1-r1 para entrenamiento: solo se conserva como registro diagnóstico.
>
> El protocolo nuevo incluye una receta de smoke GPU de una época en salida
> aislada, guard/evidencia del batch efectivo y recuperación privada de resultados.
> El parche histórico de `val=False` queda cubierto por los overrides locales de
> `validate()`/`final_eval()`: no reemplazar el trainer ni la pérdida MORAL y no
> parchear Ultralytics instalado. Ver también `AGENTS.md`.

Flujo portable para clonar solo `cattle-sfda` y transferir un ZIP de los datos y
modelos estrictamente necesarios. El ZIP contiene los 369 ejemplos `legacy_train`,
no `legacy_val`; no genera pseudoetiquetas. La compatibilidad de rutas Windows
está implementada con `pathlib` y CSV/YAML runtime, pero la ejecución real en
Windows/GPU aún requiere validación en la computadora destino.

## 1. Contenido y espacio

El paquete contiene 369 imágenes, Teacher aprobado, `images.csv`,
`pseudo_labels_audit.csv`, 369 `.txt` YOLO, `summary.json`, `validation_retry.json`,
`phase5_train.csv` portable y `integrity_manifest.json`. No se empaquetan las 92
imágenes `legacy_val`, modelo morfológico, Dataset A, modelos Student, ni datos
históricos filtrados. El CSV preserva todos los campos de identidad, clase,
geometría, confianza y plausibilidad; solo remapea rutas. El score morfológico ya
está precalculado.

La auditoría previa midió **213.931.140 bytes (~204,02 MiB) sin transformar**.
El ZIP portable reduce referencias absolutas largas en los CSV y el tamaño bruto
medido para ese contenido transformado es **213.102.664 bytes (~203,23 MiB)**,
antes del manifiesto y cabeceras ZIP. JPEG/Teacher ya están comprimidos; la cifra
final suele estar cerca de ese valor. El comando `--check` vuelve a calcular
espacio estimado y disco libre antes de permitir escritura.

## 2. Crear el bundle en la laptop original

Ejecutar desde el checkout original que todavía tiene `config.yaml`, los
manifiestos aprobados y acceso de solo lectura a AAgainPFC. El modo `--check` no
escribe artefactos:

### Linux

```bash
cd /ruta/local/cattle-sfda
python3 -m src.prepare_training_bundle --check \
  --project-root "$PWD" \
  --output "$PWD/cattle-sfda-training-bundle.zip"
```

Después de revisar los hashes, conteos, espacio libre y estimación, el comando
explícito que crea el ZIP (no ejecutado por esta implementación) es:

```bash
python3 -m src.prepare_training_bundle --create \
  --project-root "$PWD" \
  --output "$PWD/cattle-sfda-training-bundle.zip"
```

### Windows PowerShell

```powershell
Set-Location C:\ruta\local\cattle-sfda
python -m src.prepare_training_bundle --check `
  --project-root (Get-Location).Path `
  --output (Join-Path (Get-Location) 'cattle-sfda-training-bundle.zip')
```

Crear, solo cuando se decida hacerlo:

```powershell
python -m src.prepare_training_bundle --create `
  --project-root (Get-Location).Path `
  --output (Join-Path (Get-Location) 'cattle-sfda-training-bundle.zip')
```

El escritor transmite archivos desde sus fuentes al ZIP sin staging completo.
No sobrescribe el ZIP si ya existe. El preflight requiere 369 hashes de imagen
coincidentes, 6.878 detecciones, conteos de clase aprobados, etiquetas YOLO
coincidentes fila a fila, Teacher SHA-256 aprobado, informe válido y ausencia de
cruce SHA-256 con el manifiesto de desarrollo/test.

## 3. Export de GitHub aislado del repositorio padre

El checkout de investigación puede estar dentro de un repositorio padre; no
copiarlo completo ni reemplazar el `.git` del checkout remoto. La allow-list está
en `docs/github_allowlist.md` y en `src/prepare_github_export.py`. El exportador
no copia `.git`, rutas privadas, datasets, resultados, manifiestos históricos,
entornos, bundles ni `config.yaml`; sanitiza YAML/documentación local.

Usar un destino nuevo para el export, fuera del repositorio de origen y distinto
del checkout privado existente. Revisar primero sin copia:

```bash
python3 -m src.prepare_github_export --check \
  --destination "$HOME/cattle-sfda-export-b0"
```

Copiar únicamente al autorizarlo:

```bash
python3 -m src.prepare_github_export --copy \
  --destination "$HOME/cattle-sfda-export-b0"
```

Estos comandos no ejecutan Git. No hacer `git init`, `git add`, commit ni push
hasta inspeccionar `EXPORT_ALLOWLIST.json` y todos los archivos exportados.

## 4. Clonar y extraer en destino

Solo se clona el repositorio privado ya publicado; el bundle se transfiere por
separado.

### Linux

```bash
git clone <URL_PRIVADA_CATTLE_SFDA> cattle-sfda
cd cattle-sfda
mkdir -p ../phase5-training-bundle
unzip /ruta/transferida/cattle-sfda-training-bundle.zip -d ../phase5-training-bundle
python3 -m src.prepare_training_bundle --verify-extracted \
  --bundle-root ../phase5-training-bundle
```

### Windows PowerShell

```powershell
git clone <URL_PRIVADA_CATTLE_SFDA> cattle-sfda
Set-Location cattle-sfda
Expand-Archive -LiteralPath C:\ruta\transferida\cattle-sfda-training-bundle.zip `
  -DestinationPath ..\phase5-training-bundle
python -m src.prepare_training_bundle --verify-extracted `
  --bundle-root ..\phase5-training-bundle
```

El verificador exige exactamente los miembros del manifiesto, detecta archivos
ausentes, extra, alterados y symlinks, y vuelve a verificar SHA-256 del Teacher.
Ante error, detenerse; no editar datos, regenerar pseudoetiquetas ni cambiar
hashes.

## 5. Inspección de la GPU y entorno (sin instalar aún)

La elección de wheels de PyTorch/torchvision queda **pendiente** hasta recibir
sistema operativo/arquitectura, GPU, VRAM y controladores. `nvidia-smi` informa
la capacidad CUDA del driver, no necesariamente un toolkit instalado.

Windows PowerShell:

```powershell
Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, OSArchitecture
Get-CimInstance Win32_Processor | Select-Object Name
nvidia-smi
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
py -0p
nvcc --version   # solo si está instalado
```

Linux:

```bash
uname -a
cat /etc/os-release
lscpu
nvidia-smi
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
python3 --version
command -v python3
nvcc --version  # solo si está instalado
```

Después de decidir e instalar explícitamente la build compatible, confirmar:

```bash
python -c "import sys,torch,ultralytics; print(sys.version); print(torch.__version__,torch.version.cuda,torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no CUDA'); print('ultralytics',ultralytics.__version__)"
```

Debe verse la GPU esperada, `torch.cuda.is_available() == True` y Ultralytics
`8.4.163`. No instalar desde `requirements.txt` a ciegas: su pin de torch no
selecciona una wheel CUDA para el equipo destino. No se instalan dependencias en
esta etapa de preparación.

## 6. Preparar el runtime portable

Elegir el batch **antes de E1**; el default conserva el protocolo batch 16. Si la
VRAM requiere otro batch, indicar ese mismo valor al preparar el runtime para
los tres experimentos. El lock compartido fija los experimentos y el launcher
rechaza una discrepancia entre CLI, common config y lock.

Linux:

```bash
python3 -m src.prepare_training_runtime \
  --project-root "$PWD" \
  --bundle-root ../phase5-training-bundle \
  --batch-size 16
```

Windows PowerShell:

```powershell
python -m src.prepare_training_runtime `
  --project-root (Get-Location).Path `
  --bundle-root ..\phase5-training-bundle `
  --batch-size 16
```

Para una verificación sin escritura se puede añadir `--check-only`. El modo
normal genera `results/phase5_runtime/`: CSV/manifiesto/lista de imágenes,
configs E1/E3/E4 y dataset YAML con rutas locales, lock común del batch y
`preflight.json`. Los originales del ZIP y del repositorio no se editan. Las
imágenes y el Teacher se usan directamente desde el bundle verificado. Comprueba
además que `MoralYOLODataset` carga los 369 ejemplos y puede obtener una muestra.
Si la carpeta runtime ya existe, no sobrescribe: conservarla o elegir otra con
`--runtime-dir <ruta-nueva>`.

## 7. Preflights, entrenamiento y verificación

Ejecutar desde la raíz del checkout y no iniciar runs si falla cualquier
preflight. Linux/macOS:

```bash
python3 -m src.run_phase5_experiment --experiment E1 --runtime-dir results/phase5_runtime --batch-size 16 --device 0 --check
python3 -m src.run_phase5_experiment --experiment E3 --runtime-dir results/phase5_runtime --batch-size 16 --device 0 --check
python3 -m src.run_phase5_experiment --experiment E4 --runtime-dir results/phase5_runtime --batch-size 16 --device 0 --check
```

Windows PowerShell, mismos argumentos:

```powershell
python -m src.run_phase5_experiment --experiment E1 --runtime-dir results/phase5_runtime --batch-size 16 --device 0 --check
python -m src.run_phase5_experiment --experiment E3 --runtime-dir results/phase5_runtime --batch-size 16 --device 0 --check
python -m src.run_phase5_experiment --experiment E4 --runtime-dir results/phase5_runtime --batch-size 16 --device 0 --check
```

Sustituir `16` por el batch fijado por `prepare_training_runtime.py`; no cambiarlo
entre experimentos. Si se solicita otro, el launcher aborta. El check confirma
Teacher y hashes, allow-list, conteos/clases, informe de validación, versión
Ultralytics, GPU y configs compartidas.

Entrenar manualmente de uno en uno y verificar cada run antes del siguiente:

```text
python -m src.run_phase5_experiment --experiment E1 --runtime-dir results/phase5_runtime --batch-size 16 --device 0 --run
python -m src.run_phase5_experiment --experiment E1 --runtime-dir results/phase5_runtime --batch-size 16 --verify-complete
python -m src.run_phase5_experiment --experiment E3 --runtime-dir results/phase5_runtime --batch-size 16 --device 0 --run
python -m src.run_phase5_experiment --experiment E3 --runtime-dir results/phase5_runtime --batch-size 16 --verify-complete
python -m src.run_phase5_experiment --experiment E4 --runtime-dir results/phase5_runtime --batch-size 16 --device 0 --run
python -m src.run_phase5_experiment --experiment E4 --runtime-dir results/phase5_runtime --batch-size 16 --verify-complete
```

Si se decide usar otra GPU no-CUDA, no entrenar; cambiar `--device` solo con una
decisión explícita. Condiciones restantes: seed 42 determinista, YOLOv8s, 640 px,
150 épocas, optimizer `auto`, las mismas augmentations, `val=false`, `patience=0`
y `cls_pw=0`. No alterar el algoritmo MORAL. El lock marca el experimento como
iniciado antes del run e impide tratar un cambio posterior de batch como el
mismo conjunto de experimentos.

Con validación desactivada, **`last.pt` es el checkpoint principal**. El
verificador comprueba batch de `args.yaml`, batch del registro, epochs y
checkpoints no vacíos. `best.pt` no es selección por validación independiente.

## 8. Recuperar resultados

Transferir `results/phase5_runs/E1_student_uniform/`,
`E3_student_confidence/` y `E4_student_combined/`. Conservar `weights/last.pt`,
`phase5_run.json`, `args.yaml`, `results.csv`, logs/plots, `preflight.json`,
`experiment_lock.json` y el manifiesto SHA-256 del bundle. Calcular SHA-256 de los
checkpoints transferidos. La evaluación/análisis se realiza después en la laptop.

## 9. Estado de compatibilidad

- Pruebas automatizadas disponibles para Linux con fixtures pequeños; no clonan
  el conjunto real.
- Se usa `pathlib`, rutas de Windows nativas al preparar el runtime y rutas
  relativas/absolutas cargadas mediante YAML portable. La ejecución CUDA y el
  flujo de descompresión aún no se han probado en Windows real.
- El constructor del ZIP requiere los manifiestos y fuentes originales de la
  laptop; no es necesario en destino ni depende de AAgainPFC después de extraer.
- No se ha creado el ZIP, preparado el directorio de exportación, instalado GPU
  torch ni ejecutado ningún entrenamiento en esta implementación.
