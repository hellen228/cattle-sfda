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

El repositorio Git actual detectado está en `/home/hellen/Documentos`. Preparar el
export bajo `/home/hellen/cattle-sfda-github`, fuera de ese repositorio. Ejecutar
primero en modo comprobación y revisar el resultado; copiar solo con `--copy`.
No ejecutar `git init`, `git add`, commit ni push hasta revisar el export y
confirmar su ubicación.

## Integración B1-r2 en el checkout existente

La copia Git privada existente se actualiza archivo por archivo desde el export
sanitizado; no reemplazar ni copiar `.git`, no inicializar otro repositorio y no
usar sincronización con borrado. Comparar primero el estado local y preservar
todo archivo ajeno a la allow-list. `EXPORT_ALLOWLIST.json` registra los49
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
