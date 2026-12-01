# Diseño técnico: integración MORAL en la pérdida de detección

**Estado:** MORAL v0 implementada localmente; no se ha entrenado.  
**Inspección:** entorno `.venv-cpu`, Python 3.12.3, `ultralytics==8.4.163`, PyTorch `2.14.0+cpu`.  
**Alcance:** detección YOLOv8 clásica (p. ej. YOLOv8s con cabeza `Detect` one-to-many). No cubre todavía segmentación, pose, OBB, RT-DETR ni el camino end-to-end `E2ELoss`.

Los módulos de MORAL son locales en `src/moral/`; no se modificaron los archivos instalados de Ultralytics ni `AAgainPFC`. No hubo entrenamiento ni generación de pseudoetiquetas en esta fase. Las referencias de archivo y línea de abajo corresponden a la instalación dentro de `.venv-cpu/lib/python3.12/site-packages/ultralytics/`.

MORAL v0 implementa `uniform`, `confidence`, `morphology` y `combined`, con `0 < w_min <= w_i <= 1`. El balance de clases no está implementado; pesos `class_weights` no unitarios y `cls_pw` distinto de cero se rechazan.

## 1. Implementación inspeccionada

### Criterio de detección

- `ultralytics/utils/loss.py:338-486`: `v8DetectionLoss`.
- `__call__` delega a `loss`; `loss` llama a `get_assigned_targets_and_loss` y multiplica el vector de tres pérdidas por el tamaño del batch (`loss.py:472-486`).
- `get_assigned_targets_and_loss` prepara targets, asigna positivos y calcula clasificación, caja y DFL (`loss.py:403-464`).
- `BboxLoss.forward` calcula CIoU y DFL sobre `fg_mask`, ponderados por la suma de los `target_scores` asignados (`loss.py:111-156`). DFL usa distribución discreta con interpolación entre dos bins (`loss.py:89-108`).
- Para un modelo de detección estándar, `DetectionModel.init_criterion()` devuelve `v8DetectionLoss`. En esta versión elige `E2ELoss` si la cabeza expone `one2one_cv2` (`nn/tasks.py:608-610`). La propuesta debe comprobar que el checkpoint YOLOv8s usa la ruta clásica antes de construir el trainer.

### Asignación y formas de tensores

En `v8DetectionLoss.get_assigned_targets_and_loss`:

1. El batch plano se concatena como `[batch_idx, cls, bbox_xywh]` (`loss.py:418-421`).
2. `preprocess()` agrupa las filas por `batch_idx`, las rellena a `max_gt` por imagen y convierte las cajas normalizadas xywh a xyxy en coordenadas de imagen (`loss.py:376-392`).
3. `mask_gt` marca las cajas reales por área no nula (`loss.py:421-423`).
4. Se decodifican cajas predichas y `TaskAlignedAssigner` devuelve, entre otros, `fg_mask` y `target_gt_idx` (`loss.py:425-434`). TAL selecciona candidatos por centro dentro de GT, combina score de clase e IoU, toma top-k y resuelve anchors asignados a más de un GT (`utils/tal.py:137-175,177-201`).

La salida `target_gt_idx` tiene forma `[B, A]`: para cada anchor es el índice **local a esa imagen** del GT asignado; `fg_mask` identifica cuáles de esos anchors son positivos. Los índices de padding existen en la matriz, así que solo se deben usar para ponderar tras aplicar `fg_mask`.

El batch del dataloader contiene `cls: [N,1]`, `bboxes: [N,4]` (xywh normalizadas) y `batch_idx: [N]`. `YOLODataset.collate_fn` concatena instancias y suma el índice de imagen a cada `batch_idx` (`data/dataset.py:412-440`). `batch_idx` es el ordinal de imagen **dentro del batch**, no el ID global de imagen ni el índice del dataset.

### Componentes y normalización stock

- **Clasificación:** BCE con logits, reducción sin promedio; se suma sobre anchors y clases y se divide por `target_scores_sum` (`loss.py:438-442`). Los targets de TAL son scores blandos de alineación/calidad, no solo one-hot.
- **Localización:** `1 - CIoU` para positivos, ponderado por la suma del score objetivo de ese anchor (`loss.py:131-136`).
- **DFL:** cross-entropy interpolada entre los bins izquierdo y derecho; usa el mismo peso por anchor que CIoU (`loss.py:97-108,137-142`).
- **Normalizador:** `target_scores.sum().clamp_(min=1)` (`loss.py:436`). Es común para los tres componentes; después se aplican las ganancias `hyp.box`, `hyp.cls` y `hyp.dfl` (`loss.py:457-459`). El vector de pérdida se multiplica por `B` en `loss()` (`loss.py:480-486`). No hay promedio por número de instancias positivas.
- Sin GT, TAL retorna máscaras/scores vacíos o cero; `target_scores_sum` queda al menos en 1. La BCE de fondo sigue activa y las pérdidas de caja/DFL quedan en cero (`utils/tal.py:85-95`, `loss.py:436-455`).

Esta instalación también tiene soporte de clase `class_weights` en `v8DetectionLoss`: multiplica la BCE por columna de clase, incluidas las salidas negativas de esa clase (`loss.py:360-364,438-442`). `DetectionTrainer` puede calcularlas mediante `cls_pw` y conteos del train (`detect/train.py:155-184`); el default instalado `cls_pw` es 0 (`cfg/default.yaml:106`). No se debe sumar silenciosamente este mecanismo a otro factor MORAL de balance: la primera versión debería usar una sola fuente de balance y registrarla explícitamente.

## 2. Flujo del dataloader y riesgo de correspondencia

1. `YOLODataset.get_label_files()` calcula el `.txt` compañero de cada imagen; `verify_image_label()` lee filas YOLO de cinco campos y crea arrays de clase y xywh (`data/dataset.py:156-163,206-230`; `data/utils.py:330-390`).
2. `BaseDataset.get_image_and_label()` copia las etiquetas, adjunta `im_file` e imagen, y llama `update_labels_info()` (`data/base.py:428-450`). `YOLODataset.update_labels_info()` coloca las cajas en `Instances`, mientras `cls` sigue como array paralelo (`data/dataset.py:380-410`).
3. Los transforms modifican imagen y etiquetas antes de `Format`. `Format` entrega tensores `cls`, `bboxes` y `batch_idx` (`data/augment.py:2263-2427`). La ruta de train usa `v8_transforms`; val aplica `LetterBox` sin las augmentations de train (`data/dataset.py:306-337`).
4. `im_file` sigue en el diccionario del sample/batch y puede servir para resolver `image_id`; no debe inferirse identidad global desde `batch_idx`.
5. Un campo adicional de instancia debe ser un array paralelo a `cls`/`Instances` antes del formato y terminar como tensor por instancia en el batch. El `collate_fn` stock concatena un conjunto fijo de claves (`cls`, `bboxes`, etc.), por lo que `pseudo_weight` necesita un collator/dataset propio que lo concatene en exactamente el mismo orden (`dataset.py:412-440`). `DetectionTrainer.preprocess_batch()` mueve todo tensor del batch al device (`detect/train.py:107-137`).

### Por qué los transforms requieren tratamiento explícito

- Mosaic combina cuatro o nueve imágenes; concatena clases e instancias y elimina cajas de área cero (`augment.py:434-453,635-653,725-771`). Las procedencias y pesos deben concatenarse usando las mismas máscaras.
- MixUp concatena instancias/clases de dos imágenes (`augment.py:774-851`). Además de preservar el orden, hay que definir si la fiabilidad se multiplica por la contribución de mezcla `r`/`1-r`.
- CutMix filtra y recorta las instancias de la segunda imagen, y luego concatena clases/cajas (`augment.py:944-975,994-1024`). El peso requiere usar exactamente `indexes2`, y se debe decidir si una caja recortada reduce su peso según el área visible.
- `RandomPerspective.apply_instances()` filtra los índices de `cls` y cajas usando `box_candidates` (`augment.py:1203-1235`); cualquier peso auxiliar debe usar el mismo índice `i`.
- CopyPaste puede añadir, filtrar o reemplazar instancias; Albumentations espacial también puede filtrar. Flip conserva el orden cuando solo refleja la geometría, pero se debe probar.
- Apagar solo Mosaic no garantiza la correspondencia. Para una primera versión conservadora también se deben desactivar MixUp, CutMix, CopyPaste y las transformaciones geométricas/espaciales que puedan eliminar o reordenar instancias. Augmentations puramente fotométricas no alteran la tabla de instancias.

### Peligro adicional: parser y cache

`verify_image_label()` elimina filas duplicadas con `np.unique(..., return_index=True)` (`data/utils.py:368-373`). Los índices devueltos se aplican al array de etiquetas y pueden quedar en orden de valores únicos, no necesariamente en el orden original del `.txt`. Por tanto, alinear `pseudo_weight` solo con “fila CSV número k = etiqueta número k” no es una garantía suficiente. La carga debe hacer un join inequívoco por imagen + clase + caja redondeada/canónica, comprobar multiplicidades y fallar si una caja duplicada tiene procedencia/peso ambiguo; o reemplazar el parser de modo que la deduplicación aplique la misma máscara a la metadata. El cache debe incluir también hash/versión del CSV enriquecido y configuración de pesos, o invalidarse cuando cambien.

Los IDs del CSV sirven para trazabilidad, no para emparejar por posición del batch: resolver `im_file` canónico a `image_id`, y cada etiqueta a `detection_id` mediante la correspondencia validada de clase y xywh. Las etiquetas actuales están redondeadas a ocho decimales; el matcher debe reproducir esa cuantización o aplicar una tolerancia documentada y rechazar ambigüedades.

## 3. Arquitectura propuesta

La extensión se implementaría en módulos propios bajo `src/moral/`, sin editar Ultralytics instalado:

1. **Sidecar enriquecido:** cargar CSV de detecciones y `images.csv`, validar IDs/hashes/clase/caja, construir índice por ruta absoluta canónica del `im_file` y asociación unívoca a cada etiqueta YOLO. Mantener un identificador de procedencia por target para auditoría.
2. **Dataset/collator:** `MoralYOLODataset(YOLODataset)` adjunta un `pseudo_weight` por instancia tras resolver el sidecar; el transform/collator conserva y concatena ese tensor en paralelo a clases/cajas. `MoralDetectionTrainer(DetectionTrainer)` devuelve ese dataset en train, sin alterar el loader estándar de validación.
3. **Modelo/criterio:** usar `YOLO.train(trainer=...)`, interfaz aceptada en `engine/model.py:794-870`. El trainer construye una subclase local de `DetectionModel` que reemplaza `init_criterion()` con un criterio local compatible con `v8DetectionLoss`; no monkeypatch ni escribe dentro de `site-packages`. El criterio recibe el mismo diccionario y retorna el contrato stock (tensor de pérdida, métricas detached).
4. **Aislamiento de evaluación:** la lista del dataset MORAL de train solo puede contener filas marcadas como train y validarse contra los manifiestos de exclusión. No se cargan pseudoetiquetas para imágenes `val`/`test`. La validación permanece con el dataloader y loss estándar; ninguna estadística del balance de clases se estima a partir de val/test.

El primer prototipo debe fijar y comprobar explícitamente la arquitectura clásica `v8DetectionLoss`. Si el checkpoint resulta end-to-end, segmentación u otra cabeza, se detiene con error; no se debe aplicar esta implementación por semejanza de nombre.

## 4. Propuesta matemática

Para cada instancia pseudo `i`, MORAL v0 calcula:

\[
w_i = \operatorname{clip}\left(c_i^{\alpha} m_i^{\beta},\;w_{\min},\;1\right),
\]

`c_i` es `teacher_confidence`, `m_i` es `morphological_score`; `alpha`, `beta` y `w_min` son configurables. `uniform` fuerza 1; `confidence` usa solo `c_i^alpha`; `morphology` usa solo `m_i^beta`; `combined` usa ambos. Se definen exponentes cero como factor 1. Las puntuaciones deben ser finitas y estar en `[0,1]`; el resultado se recorta a `[w_min,1]`. La plausibilidad morfológica mide compatibilidad geométrica con la postura predicha; no es una probabilidad calibrada de que el Teacher haya detectado correctamente.

No hay factor de balance por clase en v0. Su posible incorporación debe ser una extensión separada, estimada exclusivamente con train y sin combinarla accidentalmente con `class_weights` de Ultralytics. Etiquetas reales/manuales, si se mezclan en el futuro, recibirían peso 1 salvo decisión explícita.

Para los anchors positivos, si `g(a)` es el GT index local que retorna TAL, definir `u_a = w_{g(a)}`. En v0 no existen pesos cero: el loader y loss los rechazan. Una versión futura podría excluir instancias de peso cero de TAL para que no compitan por anchors.

### Clasificación

Sea `q[a,k]` el target blando stock de TAL. Se usa la descomposición estable:

\[
L_{cls}^{MORAL}=\frac{\sum_{a,k}\left((1-q[a,k])\,\operatorname{softplus}(z[a,k]) + u_a q[a,k]\,\operatorname{softplus}(-z[a,k])\right)}{D},\qquad
D=\max(1,\sum target\_scores).
\]

Solo se pondera el término positivo `q*softplus(-z)`. **Todos los términos negativos** —anchors de fondo y clases no objetivo incluso en un anchor positivo— conservan la contribución stock. Con `u=1`, equivale a BCEWithLogits estándar, también para targets blandos.

### Localización y DFL

Para cada anchor positivo, `BboxLoss` usa `q_a = sum_k target_score[a,k]` como peso de calidad. Mantener la asignación y `q_a` de TAL sin cambios para todos los pesos positivos, pero ponderar sus numeradores:

\[
L_{box}^{MORAL}=\frac{\sum_{a\in fg} u_a q_a(1-CIoU_a)}{D},
\quad
L_{DFL}^{MORAL}=\frac{\sum_{a\in fg} u_a q_a DFL_a}{D}.
\]

Conservar el denominador `D` original y no sustituirlo por `sum(u_a q_a)`: el normalizador stock estabiliza por la calidad/cantidad asignada; dividir por pesos podría cancelar una atenuación uniforme y hacer que reducir todas las fiabilidades no redujera la contribución absoluta. Aplicar después las ganancias `hyp.box/cls/dfl` y el factor batch `B` estándar.

Implementación: conservar `target_scores_sum` **antes** de ponderar. Para caja/DFL pasar a `BboxLoss` scores `target_scores * u_a` y el denominador original. Para clasificación descomponer BCE con soft targets en términos positivos y negativos; escalar solo el término positivo. Si `u=1` para todas las instancias, el tensor, denominador y tres pérdidas deben coincidir con el criterio stock dentro de tolerancia numérica. El método se sobrescribe en un módulo local, sin parchear el paquete.

### Casos límite y gradientes

- **Peso entre 0 y 1:** reduce el término positivo de cls y las contribuciones positivas de box/DFL. Todos los términos negativos BCE permanecen estándar.
- **Peso 0:** rechazado por v0. Como extensión futura, podría excluirse el GT de `mask_gt` antes de TAL para que no compita por anchors.
- **Sin GT:** `D` vale 1 por el clamp stock; anchors de fondo mantienen BCE; box/DFL son cero. No indexar `target_gt_idx` en esta rama.
- **Finitud:** validar pesos finitos/no negativos, índices dentro del GT padded, `D` finito y al menos 1; no dividir por suma de pesos MORAL. Mantener los casts AMP/float de Ultralytics en BCE/DFL y revisar gradientes con autocast en GPU más adelante.

La operación sí afecta gradientes porque los multiplicadores son tensores aplicados a BCE/CIoU/DFL dentro del grafo, antes del `backward`; no es un reordenamiento ni un peso usado solo para muestreo. Los pesos en sí son metadata constantes sin gradiente.

## 5. Alternativas de propagación

| Alternativa | Diseño | Complejidad estimada (1 persona) | Riesgo |
|---|---|---:|---|
| **A. Dataset y transforms completos** | Propagar vector alineado por Mosaic, `RandomPerspective`, MixUp, CutMix, CopyPaste, flips/Albumentations, Format y collator; definir cómo `r` de MixUp y área visible de CutMix afectan fiabilidad. | 8–15 días | Alto: una máscara de filtrado no aplicada al vector causa silenciosamente pesos de otra caja; muchos caminos y combinaciones de transforms. Mejor a largo plazo si se requieren augmentations estándar. |
| **B. Prototipo con augmentations de instancia desactivadas** | Sidecar + dataset/collator propio; Mosaic, MixUp, CutMix, CopyPaste y transforms geométricos/espaciales a cero; mantener opcionalmente transforms fotométricos. Sin cambios en conteo/orden de instancias entre carga y Format. | 3–5 días | Bajo/medio: cambia el régimen de augmentations y puede afectar calidad/generalización; aún requiere join correcto contra parser/cache y pruebas. |

No basta con `mosaic=0`: para B deben apagarse también `mixup`, `cutmix`, `copy_paste`, rotación/traslación/escala/shear/perspective y flips o transforms espaciales hasta que su conservación se pruebe. `YOLODataset.close_mosaic()` apaga mosaic, copy-paste, mixup y cutmix (`dataset.py:368-378`), pero no constituye por sí solo una garantía de identidad ni desactiva `RandomPerspective`/flips.

**Implementación v0:** B con CSV como fuente conjunta de image_id/detection_id/clase/caja/peso; no consulta el parser YOLO para construir targets. El dataset valida los `.txt` contra filas CSV ordenadas por detection_id, filtra el manifiesto a `train`/`legacy_train`, y concatena pesos con targets en el collator. El pipeline usa LetterBox y HSV fotométrico; no usa Mosaic, MixUp, CutMix, CopyPaste ni transforms espaciales.

La Alternativa A sigue siendo el destino si el entrenamiento necesita los defaults de YOLO. No usar v0 en producción sin medir el impacto de no usar augmentations geométricas.

La interfaz futura (solo ilustrativa; **no ejecutada**) es `YOLO(...).train(trainer=MoralDetectionTrainer, data=..., moral_metadata_csv=..., moral_images_csv=..., moral_weight_mode="combined", moral_alpha=1.0, moral_beta=1.0, moral_w_min=0.05)`. El train del YAML debe apuntar a rutas originales disponibles en `images.csv`; el dataset intersecta esas rutas con filas train explícitas y deja el val loader estándar.

## 6. Pruebas mínimas antes de entrenar

1. **Pesos unitarios:** mismo batch y predicciones deterministas contra `v8DetectionLoss` stock; comparar pérdida por componente, loss total y gradientes. Implementado en `tests/test_moral_loss.py`.
2. **Peso reducido:** fixture con asignación controlada; `w=0.25` reduce positivos cls/box/DFL, deja negativos BCE intactos y no cambia TAL. Implementado en `tests/test_moral_loss.py`.
3. **Peso cero:** rechazo verificado en v0; el tratamiento como exclusión de TAL queda para una extensión.
4. **Gradientes finitos:** `backward()` en logits/distribuciones/cajas, comprobar `isfinite` y gradientes no nulos donde corresponde.
5. **Asociación instancia-peso:** usar imágenes con varias clases/cajas, permutar orden de CSV y comprobar que el resultado se asocia por ID/caja, no por posición del renglón; incluir duplicado exacto y verificar rechazo si no es unívoco.
6. **Batch multiimagen:** permutar orden del batch, probar `batch_idx` para varias imágenes y GT padding distinto; los pesos deben alcanzar el GT correcto tras `target_gt_idx`.
7. **Sin detecciones:** `cls`/`bboxes`/pesos vacíos, `batch_idx` vacío; loss y gradientes finitos, box/DFL cero y BCE de fondo funcional.
8. **Augmentations B:** verificar el pipeline LetterBox/HSV/MoralFormat y cardinalidad/orden después de transform, Format y collate. Implementado en `tests/test_moral_dataset.py`.
9. **Integridad y evaluación:** train loader rechaza `val`/`test`, IDs sin CSV, CSV huérfano y ruta de imagen no asociada; val loader no recibe `pseudo_weight` del train ni datos pseudo.
10. **Cache:** v0 no usa el cache de etiquetas stock: cada nueva instancia lee directamente los CSV enriquecidos y verifica hashes/ficheros YOLO asociados.

Los tests de pérdida deben usar un assigner stub/determinista para aislar multiplicadores y, además, al menos un test de integración contra el TAL real de esta versión. No es requisito entrenar para validar el contrato de gradientes.

## 7. Riesgos y decisiones pendientes

- La versión inspeccionada tiene detalles propios (incluido `class_weights` y selección de `E2ELoss`); copiar criterios antiguos de blogs/otras versiones no es suficiente.
- Sobrescribir el método de pérdida duplica código de Ultralytics y puede divergir al actualizar. Fijar `ultralytics==8.4.163`, probar firma/atributos esperados al iniciar y repetir equivalencia contra stock al cambiar de versión.
- La salida actual de la prueba CPU es un smoke test limitado; no es por sí sola el índice definitivo de pseudoetiquetas de train. No usar filas históricas `val` ni generar pseudoetiquetas para val/test.
- El parser stock puede eliminar/reordenar duplicados, la caché puede quedar obsoleta y transformaciones pueden cambiar la cardinalidad. Fallar cerrado ante asociación no biyectiva.
- No hay balance de clases en v0; el trainer rechaza `cls_pw != 0` y la loss rechaza `class_weights` no unitarios.
- Confianza del Teacher y plausibilidad morfológica pueden correlacionarse; producto, exponentes, topes y distribución de pesos requieren validación en datos de desarrollo/train, sin ajustar con test final.
- Las muestras CPU observadas no incluyeron detecciones `lying_down`; las pruebas de ambas clases deben ser sintéticas/controladas además del próximo smoke de datos.
- La elección de denominador define la escala global. Esta propuesta preserva el denominador stock deliberadamente; se debe confirmar con la hipótesis de entrenamiento antes de fijar los parámetros.

## 8. Estimación y recomendación final

Prototipo **B**: aproximadamente **3–5 días** incluyendo dataset/collator, emparejamiento robusto, criterio local y pruebas sin entrenamiento. Extensión **A**: aproximadamente **8–15 días**, principalmente por conservar alineamiento a través de transforms de mezcla/corte y sus pruebas combinatorias.

La estimación original de B fue 3–5 días y de A 8–15 días. La implementación actual cubre B, pero requiere aprobación y revisión antes de cualquier entrenamiento. El siguiente paso debe ser revisar los módulos y resultados numéricos sintéticos; después, corregir lo que se solicite y definir explícitamente un train set pseudo etiquetado y separado de val/test.
