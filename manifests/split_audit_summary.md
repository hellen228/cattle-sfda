# Resumen de auditoría de datos y divisiones

La auditoría es de solo lectura sobre el proyecto original; los informes se escriben en cattle-sfda.

## Inventario
- Ocurrencias de imágenes: **3414**.
- Imágenes únicas por SHA-256: **1043**.
- Grupos con duplicados exactos: **742**; copias redundantes adicionales: **2371**.
- Etiquetas emparejadas: **2396**; ausentes cuando se esperaban: **0**; no esperadas por política: **1018**.
- Video identificable por manifiesto explícito: **94 IDs distintos**; hashes únicos sin procedencia de video: **582** (1114 ocurrencias).
- Archivos de etiqueta huérfanos: **0**.

## Divisiones históricas y riesgos
- Manifiesto Student revisado: `/home/hellen/Documentos/AAgainPFC/DatasetB_Student_Split/split_manifest.csv` (461 filas).
- Videos por split histórico: train=75, val=19.
- Videos compartidos entre train/val/test: **0**.
- Grupos SHA-256 exactos que cruzan splits: **0**.
- Fugas por hash dentro de una misma fuente/split conocido (incluida estructura train/val de Dataset A): **0**.
- Asignaciones train/val diferentes entre versiones alternativas del mismo contenido: **78** (advertencia si se mezclan versiones, no fuga interna por sí sola).
- Imágenes históricas de piloto con hash exacto en el split Student: **0**.
- Rutas de imagen/etiqueta ausentes referenciadas por el manifiesto: **0 / 0**.
- El cruce de video significa posible dependencia temporal; los IDs solo se aceptan cuando aparecen en manifiestos explícitos.
- El piloto histórico no contiene columna explícita `video_id`; su columna `camara` no se interpreta como video.
- El test piloto y el conjunto diagnóstico se consideran desarrollo/diagnóstico y no pueden presentarse como test final independiente.

## Patrones de duplicados exactos por conjuntos
- 456 grupos; 1824 copias extras: `dataset_b_pseudo_filtered;dataset_b_pseudo_unfiltered;dataset_b_raw;student_split_filtered;student_split_unfiltered`.
- 251 grupos; 502 copias extras: `dataset_a_raw;dataset_a_teacher_legacy;dataset_a_teacher_v2`.
- 30 grupos; 30 copias extras: `pilot_candidate_images;pilot_development`.
- 5 grupos; 15 copias extras: `dataset_b_pseudo_filtered;dataset_b_raw;student_split_filtered;student_split_unfiltered`.

## Otros hallazgos
- **info — pilot_video_provenance**: 1 hallazgo(s). Ejemplo(s): Pilot video provenance: not established; 'camara' is not treated as video_id.
- **warning — split_assignment_differs_between_dataset_versions**: 78 hallazgo(s). Ejemplo(s): dataset_a_teacher_legacy=train; dataset_a_teacher_v2=val | dataset_a_teacher_legacy=train; dataset_a_teacher_v2=val

No se calcula similitud visual perceptual. Los hashes SHA-256 detectan igualdad exacta; nombres/frame consecutivo solo señalan posible correlación temporal.
