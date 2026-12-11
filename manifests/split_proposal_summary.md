# Propuesta preliminar de divisiones por video

**No es una división definitiva.** Este informe no crea `splits/train.csv`, `val.csv`, `dev.csv` ni `test.csv`.

- Dataset B contiene 461 ocurrencias de imagen inventariadas; 94 IDs de video fueron ligados mediante manifiestos explícitos.
- 0 imágenes de Dataset B no tienen procedencia de video determinable y no se asignan.
- 94 IDs de video explícitos permiten una propuesta train/dev por grupos.
- Propuesta reproducible con seed=42: aproximadamente 80% de los IDs asignables a train candidate y 20% a development candidate.
- Conteos de roles: {'development_candidate': 19, 'train_candidate': 75}.
- IDs de video presentes en el manifiesto histórico Student: 94; esos datos ya participaron en los Students previos.
- En consecuencia, Dataset B no es una fuente de test final independiente para comparar los Students históricos. Cualquier nuevo split train/dev requiere volver a entrenar los baselines sin los grupos reservados.
- No se asigna ningún video actual a test final. Se requieren videos nuevos no usados en entrenamiento, validación, pseudoetiquetado ni evaluación piloto, con anotación manual independiente.
- El piloto (30 imágenes), el conjunto diagnóstico piloto 2 y su pool relacionado se reservan para desarrollo/diagnóstico; no son test final.
- La selección piloto usa una columna `camara`, no `video_id`; no se interpreta como ID de video. Su independencia temporal respecto a otros datos no puede verificarse sin metadatos originales.
- `exact_pilot_hash_overlap` solo detecta igualdad SHA-256. No se calcula similitud perceptual ni se infieren videos por prefijos del nombre.

## Criterio antes de aprobar splits
1. Auditar los videos y procedencia de todas las imágenes candidatas.
2. Recopilar/seleccionar videos objetivo aún no expuestos a los modelos, separados por video.
3. Mantener el piloto anterior como desarrollo; reservar nuevos videos anotados para el test final.
4. Fijar la lista por video y el manifiesto antes de entrenar o generar pseudoetiquetas.
