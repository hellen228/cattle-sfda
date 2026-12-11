# Evaluación exploratoria retrospectiva de 30 imágenes

Ejecutar desde la raíz del checkout, con los checkpoints recibidos bajo
`modelos/results/phase5_runs/`. Esta evaluación es inferencia CPU: no entrena,
no recalcula pseudoetiquetas de entrenamiento ni usa la pérdida MORAL como métrica.

## Pruebas y ejecución

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-cpu/bin/python -m unittest discover -s tests -p test_evaluate_preliminary.py -v
PYTHONDONTWRITEBYTECODE=1 YOLO_CONFIG_DIR="$PWD/results/ultralytics_config" MPLCONFIGDIR="$PWD/results/matplotlib_config" .venv-cpu/bin/python -m src.evaluate_preliminary
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/results/matplotlib_config" .venv-cpu/bin/python -m src.plot_preliminary
```

Los dos últimos comandos ya se ejecutaron para `results/phase6_preliminary/`.
No repetirlos sobre la misma carpeta: rechazan sobrescribir. Para una repetición
explícita independiente usar `--output results/phase6_preliminary_repeat` en ambos.
Los gráficos se generan exclusivamente desde `predictions.csv`, sin nueva inferencia.

## Condiciones y significado

- Los Students se cargan desde `last.pt`, con la clase personalizada importada
  de `src.moral.trainer`. El evaluador selecciona EMA de la misma forma que YOLO
  cuando el checkpoint contiene EMA; no modifica el checkpoint.
- E1/E3: 150 épocas confirmadas por el checkpoint y `results.csv`. E4: 95,
  checkpoint parcial. E0 es el Teacher seleccionado históricamente, no un
  Student de 150 épocas. Su checkpoint fue stripped (`epoch=-1`); el historial
  fuente tiene 47 épocas y no se debe interpretar `train_args.epochs=150` como
  el número de épocas realmente completadas por el Teacher seleccionado.
- AP: `BaseValidator.match_predictions`, `ap_per_class` y `compute_ap` de
  Ultralytics 8.4.163, IoU .50:.05:.95, predicciones desde conf .001. AP global
  es media de las dos clases.
- P/R/F1 y TP/FP/FN: se filtran predicciones con conf>=.25 y se vuelve a
  emparejar por imagen y clase, uno a uno, a IoU>=.50. Las P/R/F1 globales se
  calculan de sumas TP/FP/FN (micro), no de promedios por clase ni del umbral
  de máximo F1. Sin predicciones de una clase se representa Precision=0 por
  convención, no como tasa de acierto medida sobre detecciones existentes.
- `imgsz=640`, NMS IoU=.70, `max_det=300`, sin aumentos, sin filtro morfológico,
  `rect=False`, imagen por imagen, CPU float32, cuatro threads.
- Las matrices de confusión espacial ignoran clase al emparejar; separan
  confusiones entre posturas de fondo. Son diagnóstico distinto de los conteos
  class-aware y no se suman como errores adicionales a esos conteos.

## Batch de entrenamiento: discrepancia aún abierta

`args.yaml`, `experiment_lock.json`, preflight y marcadores E1/E3 dicen 16.
`train_args.batch` dentro de los tres checkpoints dice 8. No se recibieron logs
de consola `.log`/stdout/stderr que permitan demostrar la causa. Ultralytics
8.4.163 contempla reducción automática del batch por OOM/CUDA memory error en
la primera época; es una explicación posible, **no una causa confirmada**.
La evaluación no depende de ese batch: usa inferencia idéntica para todos.

## Alcance

Desarrollo retrospectivo, no test independiente. No hay IDs de video
verificados, ni auditoría independiente del proceso de revisión humana. Existen
propuestas históricas asistidas por Teacher; las etiquetas finales no son
idénticas byte a byte a esas propuestas, lo cual no prueba por sí solo revisión
humana exhaustiva. Se conserva la confirmación de la investigadora y esta
limitación. No modificar umbrales a partir de estos resultados para favorecer
una variante ni presentar los resultados de E4-95 como conclusión definitiva.
