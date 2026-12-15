# Inventario de datos quitados del repositorio

Durante la reorganización (diciembre 2026) se quitaron del árbol de `main` las fotos, videos y pesos pesados.
Después se limpiaron también las muestras: **ya no queda ninguna foto de estudiantes** en las carpetas de datos
del sistema (`data/`) ni en las referencias del salón de `experiments/face-recognition/`.

> [!IMPORTANT]
> Los archivos **NO se borraron del historial de git**. Siguen disponibles en el commit
> **`0c11f4c`** (último commit antes de la reorganización) y en GitHub, porque el repo es público.
> Ver al final cómo recuperarlos o cómo borrarlos definitivamente.

## Resumen

| | Antes | Después |
|---|---:|---:|
| Archivos en `main` | 5.770 | ~140 |
| Tamaño del árbol | ~1,2 GB | ~145 MB (casi todo son notebooks con salidas) |
| Fotos de entrenamiento (`data/faces`) | 4.985 (6 personas) | 0 |
| Fotos de referencia de estudiantes (`data/ref-standard`, `face-recognition/data/classroom`) | 181 | 0 |

## Imágenes que siguen en el repo

| Ruta | Contenido |
|---|---|
| `inference/test/ik.jpeg` | Imagen de prueba para la inferencia |
| `experiments/face-detection/sampledata/` | 9 fotos grupales tomadas de internet (pruebas de detección) |
| `experiments/face-detection/minidataset/` | 3 imágenes del dataset etiquetado + `labels.xml` |
| `experiments/face-detection/minidataset/data/classroom/` | 3 referencias (`ref/thais`) y 9 imágenes/frames del salón (`test/`) |
| `experiments/face-detection/rnretinaface/test/` | `img2.jpg` y 3 resultados procesados |
| `experiments/face-recognition/data/scarlett-johansson/` | 6 fotos de una figura pública (pruebas de DeepFace) |
| `experiments/folders_test/` | `img-prueba/` (3) y `prueba_deepface/img-00.png` |

Las carpetas `data/raw/`, `data/faces/`, `data/ref/` y `data/ref-standard/` quedan **vacías** en el repo (git no guarda
carpetas vacías, por eso no aparecen al clonar). Los scripts las crean solos la primera vez y avisan qué poner en ellas.

## Qué se quitó

| Ruta original (en el commit `0c11f4c`) | Archivos | Tamaño | Qué era |
|---|---:|---:|---|
| `*/.ipynb_checkpoints/` | 38 | 117.5 MB | Copias automáticas de Jupyter |
| `*/__pycache__/` | 39 | 0.1 MB | Caché de Python |
| `.gitattributes` | 1 | 0.0 MB | Regla de Git LFS ya sin uso |
| `face-detection/libs/opencv-data/` | 39 | 41.8 MB | Cascadas de OpenCV (vienen con opencv-python: cv2.data.haarcascades) |
| `face-detection/libs/weights-retinaface/` | 1 | 0.0 MB | Puntero LFS de RetinaFace (retina-face descarga los pesos solo) |
| `face-detection/minidataset/` | 58 | 15.2 MB | Imágenes (se conservan 3 en el repo) |
| `face-detection/minidataset/data/classroom/ref/` | 1 | 2.3 MB | Imágenes (se conservan 3 en el repo) |
| `face-detection/minidataset/data/classroom/test/` | 110 | 10.1 MB | Imágenes (se conservan 9 en el repo) |
| `face-detection/minidataset/data/classroom/test/` | 5 | 114.1 MB | Videos del salón |
| `face-detection/rnretinaface/test/processed-images/` | 7 | 1.0 MB | Imágenes (se conservan 3 en el repo) |
| `face-detection/sampledata/classroom/` | 26 | 3.1 MB | Imágenes (se conservan 3 en el repo) |
| `face-detection/sampledata/crowds/` | 7 | 4.1 MB | Imágenes (se conservan 3 en el repo) |
| `face-detection/sampledata/others/` | 30 | 11.6 MB | Imágenes (se conservan 3 en el repo) |
| `face-detection/testdataset/` | 4 | 28.2 MB | Grillas de resultados con rostros |
| `face-detection/testdataset/face_detection/` | 21 | 0.1 MB | Duplicado de dsfdpytorch/face_detection |
| `face-detection/testyolov8/model/` | 2 | 110.4 MB | Pesos YOLOv8 (se descargan solos con ultralytics) |
| `face-recognition/data/classroom/ref-standard/` | 60 | 4.5 MB | Imágenes (**todas quitadas**) |
| `face-recognition/data/classroom/ref/` | 61 | 62.2 MB | Imágenes (**todas quitadas**) |
| `face-recognition/data/scarlett-johansson/ref/` | 7 | 3.6 MB | Imágenes (se conservan 3 en el repo) |
| `face-recognition/data/scarlett-johansson/test/` | 30 | 39.8 MB | Imágenes (se conservan 3 en el repo) |
| `face-recognition/results/` | 1 | 0.3 MB | Salida generada por los scripts |
| `folders_test/PruebaUnion/` | 1 | 5.8 MB | Modelo entrenado con rostros (experimento) |
| `last_version/` | 1 | 0.0 MB | Reemplazado por la nueva documentación |
| `last_version/create_data/persons/TAHIS/` | 34 | 1.0 MB | Imágenes (**todas quitadas**) |
| `last_version/create_data/ref-standard/*/` | 60 | 4.5 MB | Imágenes (**todas quitadas**) |
| `last_version/model_version/` | 1 | 0.0 MB | Reemplazado por la nueva documentación |
| `last_version/model_version/entrenamiento_model/` | 1 | 0.0 MB | Reemplazado por la nueva documentación |
| `last_version/model_version/entrenamiento_model/data/Anibal/` | 1368 | 122.4 MB | Imágenes (**todas quitadas**) |
| `last_version/model_version/entrenamiento_model/data/Camilo/` | 670 | 62.1 MB | Imágenes (**todas quitadas**) |
| `last_version/model_version/entrenamiento_model/data/Edward/` | 1289 | 156.6 MB | Imágenes (**todas quitadas**) |
| `last_version/model_version/entrenamiento_model/data/Jeison/` | 560 | 73.8 MB | Imágenes (**todas quitadas**) |
| `last_version/model_version/entrenamiento_model/data/Kendrick/` | 506 | 60.3 MB | Imágenes (**todas quitadas**) |
| `last_version/model_version/entrenamiento_model/data/Thais/` | 592 | 42.2 MB | Imágenes (**todas quitadas**) |
| `last_version/model_version/entrenamiento_model/models/` | 2 | 18.1 MB | Intermedio del entrenamiento (se regenera) |
| `last_version/model_version/models/` | 2 | 0.0 MB | Modelo de relleno (clases class1/class2), no era el entrenado |
| `last_version/model_version/result/` | 1 | 0.2 MB | Salida generada por los scripts |
| **Total** | **5636** | **1117 MB** | |

## Cómo recuperar algo

Cualquier carpeta se puede traer de vuelta desde el commit anterior a la reorganización:

```powershell
# Ejemplo: recuperar todas las fotos de entrenamiento de Thais en data/faces/Thais
git checkout 0c11f4c -- last_version/model_version/entrenamiento_model/data/Thais
git mv last_version/model_version/entrenamiento_model/data/Thais data/faces/Thais   # o moverla a mano
```

Para trabajar con el dataset completo **sin subirlo de nuevo**, recupéralo y déjalo solo en tu disco:
todo lo que pongas en `data/` queda ignorado por `.gitignore`, así que no se sube por accidente
(ver `data/README.md`).

## Cómo borrarlas definitivamente (pendiente de decidir)

Si se decide que las fotos no deben seguir siendo públicas, hay que reescribir el historial.
Esto cambia los hashes de todos los commits y **obliga a todos a volver a clonar**:

```powershell
pip install git-filter-repo
git clone --mirror https://github.com/kendrick25/dfacescan.git
cd dfacescan.git
git filter-repo --invert-paths `
  --path last_version/model_version/entrenamiento_model/data `
  --path last_version/create_data/persons `
  --path last_version/create_data/ref-standard `
  --path face-recognition/data `
  --path data/faces `
  --path data/raw `
  --path data/ref-standard `
  --path experiments/face-recognition/data/classroom `
  --path face-detection/minidataset `
  --path face-detection/testyolov8/model
git push --force --mirror
```

Después, en GitHub conviene pedir a soporte que limpie las vistas en caché, y cada integrante debe borrar su copia local y clonar de nuevo.
Los notebooks de `experiments/` también contienen imágenes incrustadas en sus salidas; si se busca quitar todos los rostros, hay que limpiar sus salidas (`jupyter nbconvert --clear-output --inplace experiments/**/*.ipynb`).
