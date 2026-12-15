# dfacescan — Reconocimiento facial para asistencia autónoma

Sistema que identifica a los estudiantes presentes en fotos del salón para registrar la asistencia.
Detecta las caras con **RetinaFace**, las convierte en vectores con **FaceNet512** (vía DeepFace) y un
**RandomForest** decide a quién pertenece cada cara.

![Diagrama de flujo](docs/flujo.png)

## Estructura

```txt
dfacescan/
├── data/            Datos para alimentar los modelos (no se suben; solo hay una muestra) → data/README.md
├── create_data/     1. Recorta rostros de las fotos originales                         → create_data/README.md
├── training/        2. Genera embeddings y entrena el clasificador                       → training/README.md
├── models/          Modelo entrenado (face_classifier.pkl, label_encoder.pkl, informe)   → models/README.md
├── inference/       3. Reconoce personas en fotos nuevas                                 → inference/README.md
├── experiments/     Pruebas anteriores de detectores y reconocimiento (archivo)          → experiments/README.md
├── docs/            Diagrama y DATA.md (inventario de datos quitados del repo)
├── requirements.txt
└── versions.py      Verifica las versiones instaladas
```

## Instalación

Python **3.10** (probado con 3.10.15).

```powershell
conda create -n dfacescan python=3.10
conda activate dfacescan
# Solo si tienes GPU NVIDIA:
conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1.0
pip install -r requirements.txt
python versions.py
```

Sin GPU, cambia `tensorflow==2.10.1` por `tensorflow-cpu==2.10.1` en `requirements.txt`.
La primera ejecución descarga los pesos de RetinaFace y FaceNet512 (~200 MB) en `~/.deepface/weights`.

## Uso rápido

Todos los comandos se ejecutan desde la raíz del repo.

```powershell
# 1. Alimentar con datos: fotos en data/raw/<Persona>/  →  recortes en data/faces/<Persona>/
python create_data/create_data_retina.py

# 2. Entrenar
python training/generate_embeddings.py
python training/train_classifier.py
python training/analyze_results.py        # opcional: informe en models/informe/

# 3. Reconocer: fotos en inference/test/  →  resultados en inference/result/
python inference/test_models.py
```

## Carpetas que hay que crear a mano

| Carpeta | Para qué | Si no existe… |
|---|---|---|
| `data/raw/<Persona>/` | Fotos originales de cada persona (entrada de `create_data_retina.py`) | El script la crea vacía, avisa y se detiene |
| `data/faces/<Persona>/` | Recortes de rostro para entrenar (si no usas `create_data_retina.py`) | `generate_embeddings.py` la crea vacía, avisa y se detiene |
| `data/ref/<persona>/` | Fotos de referencia para `ref_data.py` (solo notebooks de verificación) | `ref_data.py` la crea vacía, avisa y se detiene |
| `inference/test/` | Fotos a reconocer | `test_models.py` la crea vacía, avisa y se detiene |

Las carpetas de **salida** (`data/faces/`, `data/ref-standard/`, `models/`, `models/informe/`, `inference/result/`)
se crean solas. El **nombre de cada subcarpeta de persona es la etiqueta** que mostrará el modelo.
Las carpetas que necesitan los notebooks de `experiments/` están detalladas en `experiments/README.md`.

## Privacidad

El repo es público y trabaja con fotos de personas reales. Las carpetas `data/`, `inference/test/`,
`inference/result/` y las de datos de `experiments/` están en `.gitignore`: **no subas fotos nuevas**.
Las fotos que había antes siguen en el historial de git; ver [`docs/DATA.md`](docs/DATA.md) para recuperarlas o borrarlas definitivamente.
