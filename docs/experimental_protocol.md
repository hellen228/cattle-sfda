# Protocolo experimental MORAL — Fase 5.0

> **Actualización B1-r2:** esta sección histórica describe B0/E1/E3/E4 y no se
> reemplazan sus conteos. El protocolo nuevo está en
> [b1_r2_experiments.md](b1_r2_experiments.md): B0 → B1-r1 (diagnóstico, raw
> completo ya no disponible) → B1-r2 (369 train, 6753/302 targets). E5/E6/E7
> reutilizan MORAL sin cambios, con selección humana informada por clase,
> procedencia de sustituciones no confirmada y batch histórico sin resolver.
> Nuevos entrenamientos solo después de revisión y autorización. Las frases
> «no ejecutado» de abajo describen el estado de redacción de la fase histórica,
> no el estado actual de los resultados B0 conservados.

**Estado:** preparación reproducible; no se han generado pseudoetiquetas completas ni se ha iniciado entrenamiento.  
**Auditoría de origen:** `manifests/dataset_inventory.csv`, `manifests/split_audit.csv` y `manifests/split_proposal.csv`.  
**Raíz original de datos:** `<LOCAL_WORKSPACE>/AAgainPFC` (solo lectura en el checkout de investigación; no necesaria en GPU con bundle).

## 1. Manifiestos preparados

- `manifests/phase5_train.csv`: **369 imágenes** Dataset B en `legacy_train`, de **75 IDs de video explícitos**. Incluye ruta y SHA-256 de la imagen, ID de video, fuente de split, exposición Student histórica y referencias a los snapshots de pseudoetiquetas históricos sin confundirlos con GT.
- `manifests/phase5_train_images.txt`: las mismas 369 rutas, formato de lista de imágenes Ultralytics.
- `manifests/phase5_development.csv`: **197 filas**, separadas mediante `development_group` y `annotation_kind`:
  - `dataset_b_legacy_val_pseudolabels`: **92 imágenes**, 19 videos; las etiquetas son pseudoetiquetas filtradas históricas, no GT.
  - `dataset_a_source_val`: **50 imágenes** con 413 anotaciones YOLO disponibles (244 `stand`, 169 `lying_down`). Se usaron para validación/selección del checkpoint Teacher, por lo que no son una evaluación fuente inédita.
  - `pilot_30_historical`: **30 imágenes**, 537 anotaciones usadas como GT en evaluaciones históricas (462/75 por clase). Procedencia manual no documentada independientemente.
  - `pilot2_25_historical`: **25 imágenes**, 215 anotaciones usadas como GT en diagnóstico histórico (112/103 por clase). Procedencia manual no documentada independientemente.
- `manifests/phase5_legacy_val_images.txt`: rutas de las 92 imágenes `legacy_val`; no convertir sus pseudoetiquetas en GT.
- `manifests/phase5_class_distribution.json`: conteos por grupo, tipo de anotación y clase. Los paths de labels y las fuentes están explícitos en el manifiesto de desarrollo.

Los manifiestos se construyeron haciendo join por imagen/vídeo explícitos contra el inventario, verificando hashes y exigiendo que los 461 registros originales se asignen exactamente a 369 train + 92 val. No se copiaron imágenes ni se modificó el árbol original.

## 2. Política de entrenamiento, desarrollo y evaluación

### Entrenamiento

- Dataset B raw, solo las 369 filas `legacy_train` de `phase5_train.csv`.
- Los targets E1/E3/E4 se generarán posteriormente con el Teacher configurado, únicamente sobre esa allow-list. La salida nueva contendrá la auditoría enriquecida; su `split` será heredado del manifiesto auditado.
- Ninguna fila `legacy_val`, anotación de Dataset A ni imagen de piloto entra en el entrenamiento de Student.
- E2 usa el snapshot histórico `DatasetB_Student_Split/con_filtro`, que contiene pseudoetiquetas filtradas; no se mezcla con etiquetas reales.

### Desarrollo

- El manifiesto mantiene los cuatro grupos separados: 92 `legacy_val` pseudoetiquetadas, 50 Dataset A source-val con anotaciones disponibles, y 55 imágenes de los dos pilotos con etiquetas empleadas históricamente como GT.
- `legacy_val` sirve solo para diagnóstico de consistencia contra pseudoetiquetas, nunca como precisión/recall contra GT.
- Las imágenes de piloto sirven como desarrollo exploratorio/histórico, con su exposición declarada; no son una validación independiente y no deben usarse para afirmar generalización final.
- Dataset A source-val puede medir conservación de rendimiento en dominio fuente, pero el Teacher ya fue seleccionado usando ese split.
- Para evitar early stopping sobre etiquetas sintéticas, las configs fijan `val: false` durante el ajuste y un presupuesto fijo de 150 épocas. La evaluación fuera de entrenamiento se realiza por grupo y reporta separado cada `annotation_kind`.

### Exposición histórica y fugas

- Las 369 imágenes de `legacy_train` y las 92 de `legacy_val` fueron parte del split de Students históricos; los 94 IDs de video del inventario aparecen en el manifiesto histórico Student. Reentrenar con ellos no crea una comparación histórica independiente.
- La auditoría encontró 0 cruces de video y 0 hashes exactos entre legacy train y legacy val. También encontró 0 hashes exactos de los 30 pilotos seleccionados dentro del split Student.
- El inventario marca 306 ocurrencias en el pool candidato a piloto, 30 seleccionadas para el piloto principal y 25 para piloto diagnóstico. Los pilotos no tienen `video_id` verificable: la columna `camara` no se trata como ID de video. Las 582 huellas SHA-256 únicas sin procedencia de video del inventario global no deben asignarse por heurística; para Dataset B raw, en cambio, son **0 de 461**.
- La anotación de los pilotos se considera GT solo en el sentido de cómo la consumieron los evaluadores históricos; la trazabilidad de anotación humana debe confirmarse antes de presentarla como ground truth certificado.

### Evaluación final

- **No existe test final válido actualmente** (`splits/test.csv` no existe). Estado: **pendiente**.
- No crear un pseudo-test separando ahora frames de los mismos 94 videos: esos videos ya participaron en Students históricos y la información temporal puede correlacionarse.
- Requisito para cerrar test: recolectar videos objetivo nuevos, no expuestos a entrenamiento, pseudoetiquetado, selección de hiperparámetros ni pilotos; asignar por video, documentar hashes/procedencia, obtener anotaciones independientes y congelar el manifiesto antes de evaluar.
- Hasta entonces, todos los números de pilotos son desarrollo/diagnóstico y no una estimación final independiente.

## 3. Distribución por clase y riesgo de minoría

Ver `manifests/phase5_class_distribution.json` para los conteos detallados. Los datos relevantes son:

| Fuente/partición | Imágenes | `stand` (0) | `lying_down` (1) | Tipo |
|---|---:|---:|---:|---|
| Dataset A v2 train (Teacher) | 201 | 983 | 676 | Anotaciones YOLO fuente |
| Dataset A v2 val | 50 | 244 | 169 | Anotaciones YOLO fuente; expuestas al Teacher |
| Dataset B legacy train, pseudo sin filtro histórico | 369 | 6,842 | 36 | Pseudoetiquetas |
| Dataset B legacy train, filtro histórico tau=0.278317 | 369 | 6,008 | 36 | Pseudoetiquetas filtradas |
| Dataset B legacy val, pseudo sin filtro histórico | 92 | 1,717 | 9 | Pseudoetiquetas |
| Dataset B legacy val, filtro tau=0.278317 | 92 | 1,502 | 9 | Pseudoetiquetas filtradas |
| Piloto histórico 30 | 30 | 462 | 75 | Etiquetas de evaluación histórica |
| Piloto diagnóstico 25 | 25 | 112 | 103 | Etiquetas de evaluación diagnóstica histórica |

Los snapshots unfiltered/filtered de Student mantienen solo **36 instancias `lying_down` en train** frente a 6,842/6,008 `stand` (aprox. 190:1/167:1); no se debe inferir corrección/calibración de estos pseudo labels. El filtrado tau histórico no mejora el soporte minoritario: conserva 36/9 instancias clase 1 en train/val. En el piloto de 30 también es minoritaria (75 frente a 462); el piloto2 tiene más equilibrio (103 frente a 112), pero solo 25 imágenes y sin procedencia de video. Riesgo alto de representación/recall insuficiente de `lying_down`; no se inventarán ni alterarán etiquetas. MORAL v0 **no** incorpora balance dinámico de clase.

Los conteos históricos de Dataset B provienen de los `labels/train` y `labels/val` ya existentes en los snapshots Student `sin_filtro` y `con_filtro`; la carpeta antigua `DatasetB_pseudo` por sí sola está incompleta para este split (faltan cinco archivos de etiqueta) y no se usa como fuente del protocolo.

## 4. Experimentos preespecificados

Configs: `configs/phase5/E0.yaml` … `E4.yaml` y `configs/phase5/common.yaml`.

| ID | Definición | Datos / método |
|---|---|---|
| E0 | Teacher sin adaptación | Checkpoint Teacher existente; solo referencia/evaluación. |
| E1 | Student MORAL, pesos uniformes | CSV enriquecido train-only común; `uniform` (`w=1`). |
| E2 | Student con filtrado morfológico histórico | Snapshot histórico `con_filtro`, tau=0.278317. Cambia el conjunto de pseudoetiquetas; comparación metodológica distinta, no ablation de pesos. |
| E3 | Student MORAL, confianza Teacher | Mismo CSV de E1/E4; `confidence`, alpha=1. |
| E4 | Student MORAL, confianza + morfología | Mismo CSV de E1/E3; `combined`, alpha=beta=1. |

E1/E3/E4 comparten exactamente imágenes, cajas, clases, umbral de generación, checkpoint inicial Teacher (SHA-256 fijado en configs), semilla, resolución, aumentos y presupuesto; solo cambia `weight_mode`. No se modifica el CSV entre experimentos. E2 usa el mismo inicializador y presupuesto, pero su conjunto cambia por el filtrado histórico y debe reportarse aparte.

Condiciones controladas fijadas: seed 42/determinista, YOLOv8s, 640 px, 150 épocas, batch 16, optimizer `auto`; HSV `0.015/0.7/0.4`; Mosaic/MixUp/CutMix/Copy-Paste y transformaciones geométricas desactivados; `val=false` durante ajuste; sin balance dinámico (`cls_pw=0`, `class_weights=null`). Estos valores reproducen presupuesto Student histórico, no se han ejecutado ni optimizado en esta fase. E1/E3/E4 usan `MoralDetectionTrainer`; E2 usa el trainer estándar con el snapshot filtrado.

## 5. Generación completa: preflight y comando preparado

`src.generate_pseudolabels` acepta ahora `--train-manifest`. La generación completa por CLI **falla** si no se entrega. Antes de inferir valida que el CSV enumere exactamente las imágenes de Dataset B inventariadas como train, que rutas pertenezcan al root, split/video/hash coincidan, no haya contenido duplicado, ni imágenes piloto ni cruces con splits reservados. Si una exclusión deja fuera una sola imagen aprobada, aborta en lugar de escribir una salida parcial. La salida también debe ser nueva/vacía. No se ejecutó este comando.

Comando preparado para GPU (no ejecutar hasta aprobación explícita de generación):

```bash
YOLO_CONFIG_DIR="$PWD/results/ultralytics_config" \\
MPLCONFIGDIR="$PWD/results/matplotlib_config" \\
python -m src.generate_pseudolabels \\
  --config config.yaml \\
  --train-manifest manifests/phase5_train.csv \\
  --output-dir results/pseudolabels_moral_v0_full \\
  --device 0
```

Al autorizarlo, se debe activar el entorno GPU ya instalado antes de ejecutar el comando; no requiere instalación nueva. La allow-list limita la inferencia a **369** imágenes incluso si el root Dataset B contiene 461. El generador seguirá avisando que `splits/test.csv` falta: esto no autoriza a inventar un test; el allow-list y la exclusión histórica de val/pilotos protegen esta generación train-only. Si se descubre una reserva adicional antes de generar, detenerse, actualizar auditoría/manifiestos y regenerar hashes.

## 6. Bloqueos antes de entrenar

1. Obtener aprobación independiente para ejecutar la generación completa; aún no hay CSV MORAL completo.
2. Confirmar la procedencia de anotación manual/GT de los dos pilotos antes de usarlos como GT en nuevos reportes.
3. Diseñar anotación/datos nuevos para un test final por video; no existe test final válido.
4. Revisar la política de datos para la minoría `lying_down`; sin alterar las etiquetas ni activar balance MORAL por ahora, evaluar si hacen falta más ejemplos etiquetados.
5. Las rutas/configs son locales a esta máquina y apuntan de forma read-only a `AAgainPFC`; validarlas en el entorno de ejecución antes de cualquier comando de entrenamiento.

**Límite de fase:** no se generaron pseudoetiquetas completas, no se ejecutó E0–E4, no se instalaron dependencias y no se modificó `AAgainPFC` ni Ultralytics.
