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
