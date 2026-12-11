# cattle-sfda

## Entrenar en otra computadora

**Windows/PowerShell:** [guía B1-r2 para Windows](docs/windows_training_b1_r2.md).

Este checkout contiene código y configuración portable, no datos ni checkpoints.
Para E5/E6/E7 se necesita **GPU NVIDIA compatible con CUDA**, entorno GPU aprobado
y el bundle privado `cattle-sfda-training-bundle-b1-r2.zip`. No se sustituye GPU
por CPU silenciosamente. Una computadora sin GPU compatible requiere acordar
otra opción antes de entrenar.

Seguir [docs/b1_r2_experiments.md](docs/b1_r2_experiments.md): verificar el bundle,
preparar un runtime B1-r2 con rutas locales, comprobar los tres experimentos,
auditar el batch, realizar el smoke solo con autorización y ejecutar los runs
secuencialmente. **No editar las configs para copiar las rutas de la investigadora.**
El runtime usa directamente el bundle y no requiere AAgainPFC, `config.yaml`
ni los manifiestos de investigación.

`config.yaml` y `manifests/` se conservan solo como archivos locales ignorados
cuando existen. No deben añadirse a Git. Las guías históricas y herramientas de
análisis se preservan como referencia; sus pasos de generación/evaluación local
requieren datos externos y no forman parte del entrenamiento remoto.

> **Estado actual:** MORAL v0 está implementado en `src/moral/`, con pérdida
> personalizada y sin balance de clases. El texto de planificación que sigue
> se conserva como contexto histórico. Para B1-r2/E5/E6/E7 seguir `AGENTS.md` y
> [docs/b1_r2_experiments.md](docs/b1_r2_experiments.md); B0/E1/E3/E4 mantiene
> sus configuraciones originales. No sustituir el trainer MORAL ni aplicar
> parches a Ultralytics para `val=False`.

Código de investigación para adaptación de dominio de detectores YOLOv8 en la
identificación de posturas bovinas con supervisión limitada. Las clases son
`stand` y `lying_down`.

## Problema

Un detector entrenado en un dominio fuente puede degradarse al cambiar de
cámaras, iluminación, perspectiva, distribución de animales y características
visuales. En los experimentos anteriores, el filtrado binario de
pseudoetiquetas redujo algunas detecciones incorrectas, pero también pudo
eliminar ejemplos útiles; los Students existentes no superaron al Teacher en
el piloto. Ese piloto se considera desarrollo, no test final independiente.

## Contribución propuesta: MORAL-YOLO

MORAL (Morphology-aware Reliability Learning for YOLO) propone modificar el
aprendizaje del Student mediante pesos por instancia derivados de la confianza
del Teacher, la puntuación morfológica y la clase. La formulación inicial es
`q_i = c_i^alpha * m_i^beta`, combinada con un factor moderado de balance entre
clases y aplicada a pérdidas de objetivos positivos (clasificación, caja y DFL).

Los parámetros de `config.yaml` están marcados como **provisionales**. La
puntuación morfológica expresa plausibilidad de clase, no probabilidad de que
la detección sea correcta. La implementación debe preservar la correspondencia
entre pseudoetiquetas y predicciones positivas del assigner; ponderar solo la
pérdida agregada del batch no satisface el método. Aún no se implementa esa
pérdida en este repositorio.

## Estructura

- `config.yaml`: rutas verificadas, clases, semillas y parámetros iniciales.
- `requirements.txt`: dependencias previstas; no se instalaron al crear el repo.
- `src/`: código del pipeline (por ahora solo el paquete base).
- `tests/`: pruebas futuras.
- `manifests/`, `splits/`: inventarios y divisiones reproducibles.
- `results/`: resultados locales; ignorados por Git salvo archivos de control.

## Relación con el proyecto original

Los datos, anotaciones, modelos, auditorías y resultados originales permanecen
en `<LOCAL_WORKSPACE>/AAgainPFC`; el checkout de investigación los referencia en
`config.yaml`, no los copia ni modifica. Las rutas configuradas son las rutas
locales verificadas el 2026-11-22 y deben actualizarse de forma explícita en
una máquina remota. No se crean enlaces simbólicos.

El entorno previo registró Python 3.12.3, PyTorch 2.14.0+cu130, torchvision
0.29.0+cu130 y Ultralytics 8.4.163. El archivo de lock histórico y los metadatos
están conservados en el proyecto original (`requirements-legacy-lock.txt` y
`environment-legacy.txt`). `requirements.txt` es una base inicial, no garantiza
por sí sola compatibilidad de CUDA: instalar PyTorch/torchvision según la imagen,
los drivers y las instrucciones del proveedor de GPU.

## Flujo experimental previsto

- **E0 — Teacher:** detector entrenado en Dataset A; referencia sin adaptación.
- **E1 — Student sin filtro:** entrenamiento convencional con el split/pseudoetiquetas sin filtro.
- **E2 — Student con filtro binario:** baseline histórico filtrado morfológicamente.
- **E3 — Ponderación por confianza:** control que pondera por confianza del Teacher.
- **E4 — MORAL-YOLO:** confianza, plausibilidad morfológica y balance de clases integrados en la pérdida.

Evaluar con un protocolo común (precision, recall, F1, AP50 y métricas por
clase), confianza baja apropiada para AP y un test final independiente separado
por video. El piloto histórico se reserva para desarrollo. No ajustar umbrales,
modelo morfológico ni hiperparámetros usando el test final. Registrar semillas,
versiones, manifiestos y configuraciones; repetir semillas cuando los recursos
lo permitan y no atribuir significancia estadística a una sola corrida.

## GPU remota (flujo previsto)

1. Clonar/obtener el código en el workspace de la plataforma remota.
2. Proporcionar los datos y checkpoints existentes como almacenamiento montado
   de solo lectura o mediante el almacenamiento autorizado; no copiarlos al
   disco local de desarrollo.
3. Actualizar las rutas de `config.yaml` para ese entorno.
4. Crear un entorno Python 3.12.3 y elegir primero la build de PyTorch/torchvision
   compatible con la GPU y sus drivers; instalar después las dependencias del
   proyecto.
5. Validar rutas y divisiones, ejecutar pruebas ligeras y un smoke test antes
   de cualquier entrenamiento. Guardar checkpoints y resultados en el
   almacenamiento persistente remoto.

No se ejecutaron entrenamientos ni se instalaron dependencias al crear esta
estructura inicial de investigación. Ese checkout estaba dentro de un repositorio
padre. Este checkout privado tiene su propio historial y `.git`, que nunca se
reemplaza al integrar un export.

## Auditoría de datos (Fase 2)

Con Python estándar y PyYAML ya disponible, desde la raíz del proyecto:

```bash
python3 -m unittest discover -s tests -v
python3 -m src.inventory_data
python3 -m src.audit_splits
python3 -m src.build_splits
```

Los informes se guardan en `manifests/`. SHA-256 detecta copias byte a byte;
no se calcula similitud visual. Los `video_id` solo se asignan desde
manifiestos explícitos, nunca por conjetura a partir del nombre. La propuesta
de `build_splits` es orientativa y no genera archivos finales en `splits/`;
reserva el test final para videos nuevos, manualmente anotados y no expuestos
a los modelos ni a los pilotos históricos.

## Pseudoetiquetado reproducible

`src/moral/morphology.py` calcula las características legadas (`height`,
`area`, `aspect_ratio`) y valida el encoding del clasificador (lying_down=0,
stand=1) frente a YOLO (stand=0, lying_down=1). La puntuación es la probabilidad
del clasificador para la postura predicha según la geometría; no es una
probabilidad de corrección de la detección.

`src/generate_pseudolabels.py` guarda una fila por detección en
`pseudo_labels_audit.csv`, un `images.csv` por imagen y archivos `.txt` con
filas YOLO normalizadas. Un `.txt` vacío y el estado `no_detections` representan
explícitamente una imagen sin detecciones tras confianza/NMS. No copia imágenes
y no aplica `morphology_tau`; `image_manifest.csv` vincula cada etiqueta con su
ruta de imagen original. Las detecciones registran source hashes, confianza,
IoU NMS y split histórico. Antes de entrenar habrá que conectar este mapeo de
rutas/etiquetas a la configuración del dataloader YOLO sin duplicar los datos.

El generador excluye rutas/hashes del material piloto inventariado y filas
`test` de `splits/test.csv` (o manifiestos pasados por CLI). Si se reserva un
test final, actualizar el manifiesto de exclusión antes de ejecutarlo.

### Smoke test local en CPU (requiere autorización previa)

El CLI limita a cinco imágenes cuando se usa `--device cpu` y rechaza salidas
fuera de un subdirectorio de `results/`. Flujo previsto, después de autorizar
la instalación y ajustar las rutas de los artefactos:

```bash
python3.12 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
  torch==2.14.0 torchvision==0.29.0
python -m pip install --no-cache-dir -r requirements.txt
python -c "import torch; assert torch.version.cuda is None; print(torch.__version__, torch.cuda.is_available())"
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
python -m src.generate_pseudolabels --config config.yaml --device cpu --limit 5 \
  --output-dir results/pseudolabels_cpu_smoke
python -m src.validate_pseudolabels --config config.yaml \
  --output-dir results/pseudolabels_cpu_smoke
```

La construcción CPU remota/local debe confirmarse disponible para estas
versiones en el índice PyTorch antes de ejecutar el plan. El test no copia
imágenes ni pesos; el validador vuelve a calcular SHA-256 de las imágenes
procesadas y verifica CSV, cajas, probabilidades, etiquetas y exclusiones.
