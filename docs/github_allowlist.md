# Allow-list de exportación para GitHub

El exportador `src/prepare_github_export.py` copia exclusivamente la allow-list
embebida en `ALLOWLIST`; no copia `.git`, `config.yaml`, `manifests/`, `results/`,
datasets, bundles ni entornos. Sanitiza las referencias locales de documentación
y configs de protocolo a valores portables; la preparación runtime las reemplaza
con rutas locales verificadas. No ejecuta comandos Git.

## Archivos autorizados

- `.gitignore`, `README.md`, `requirements.txt`
- `src/` de auditoría/generación y launcher E1/E3/E4, incluyendo `src/moral/`
- `tests/` de MORAL, launcher y portabilidad
- `configs/phase5/common.yaml`, `E1.yaml`, `E3.yaml`, `E4.yaml`
- `configs/datasets/dataset_b_phase5_moral.yaml`
- `docs/remote_training_guide.md`, `experimental_protocol.md`,
  `moral_implementation_design.md` y este archivo
- `EXPORT_ALLOWLIST.json`, generado en el directorio exportado como registro

No se autoriza incluir `config.yaml`: contiene rutas locales privadas y solo se
necesita al construir el bundle en la laptop original. Tampoco se publican
`manifests/` originales, ya que contienen rutas históricas y no son necesarios
para el entrenamiento desde el bundle verificado.

## Destino sugerido

Preparar el export en una carpeta nueva, por ejemplo `$HOME/cattle-sfda-export`,
fuera del repositorio de origen y distinta del checkout privado existente. Ejecutar
primero en modo comprobación y revisar el resultado; copiar solo con `--copy`.
No ejecutar `git init`, `git add`, commit ni push hasta revisar el export y
confirmar su ubicación.

## Integración B1-r2 en el checkout existente

La copia Git privada existente se actualiza archivo por archivo desde el export
sanitizado; no reemplazar ni copiar `.git`, no inicializar otro repositorio y no
usar sincronización con borrado. Comparar primero el estado local y preservar
todo archivo ajeno a la allow-list. `EXPORT_ALLOWLIST.json` registra los 63
archivos aprobados para esta versión, además del propio registro de export.

Con selección explícita `--dataset-version B1-r2 --experiment-group E5-E6-E7`,
se añaden perfiles/guard de batch/evaluador, `AGENTS.md`, configuraciones phase8,
el lock **de metadatos** `configs/datasets/b1_r2_version.json`, el dataset YAML
portable, protocolo B1-r2 y sus tests. El lock no contiene imágenes ni cajas:
solo identidad, hashes y metadatos. No exportar los CSV/labels/imágenes del freeze.

Los archivos MORAL y configuraciones B0 coinciden con el checkout anterior y
se conservan sin alteraciones. Las guías previas se mantienen y se amplían; las
instrucciones de smoke GPU y val=False no autorizan entrenar automáticamente.
Los commits y push quedan a cargo de la persona después de revisar el diff.

## Corrección posterior al merge

El merge incorporó configuración/manifiestos locales. Se retiran únicamente del
índice Git `config.yaml` y `manifests/`, manteniendo sus archivos en disco e
ignorándolos para futuros commits. No se borra ni reescribe el historial.
Sus versiones antiguas seguirán existiendo en los commits previos.

Se revisaron y conservaron las guías históricas, E0/E2, scripts de análisis y
tests adicionales sin datos. Ahora se enumeran explícitamente en la allow-list;
no se incluye ningún manifiesto original, imagen, etiqueta, checkpoint o ZIP.
E2 requiere su snapshot filtrado externo y no forma parte del bundle E5/E6/E7.
