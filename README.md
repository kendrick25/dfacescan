# dfacescan — Reconocimiento facial para asistencia autónoma

**dfacescan** es un sistema de inteligencia artificial para tomar asistencia de forma autónoma: a partir de
una foto o un frame de video del salón de clases, detecta todas las caras presentes, reconoce a qué
estudiante pertenece cada una y marca como *desconocido* a quien no está registrado.

El repositorio documenta también la **investigación** que llevó a esa solución: se probaron varios detectores
de rostros y varios enfoques de reconocimiento antes de elegir el que se implementó.

![Diagrama de flujo](docs/flujo.png)

## Objetivo

El sistema planeado (diagrama de arriba) captura imágenes de una cámara del salón cada cierto tiempo, separa
cada rostro detectado, lo compara con la base de estudiantes y marca la asistencia de los que reconoce; los que no
están en la base se ignoran. Eso impone dos requisitos:

- **Detectar muchas caras pequeñas** en una sola imagen de un salón o un grupo, no solo una cara frontal cerca de la cámara.
- **Reconocer a todo el curso** en un tiempo razonable y poder agregar estudiantes nuevos sin rehacer el sistema.

## Investigación y pruebas

### 1. Primeras pruebas: OpenCV y librerías de uso general (`experiments/folders_test/`)

| Prueba | Qué se hizo | Resultado |
|---|---|---|
| Haar Cascades + **EigenFaces / FisherFaces / LBPH** (OpenCV) | Detección con Haar y entrenamiento de un reconocedor con ~30 fotos de 3 estudiantes | De los tres se eligió LBPH por tolerar mejor cambios de iluminación y expresión; quedó como prueba con cámara web y caras frontales |
| **MediaPipe** Face Detection | Detección y seguimiento de caras en video de la cámara web | Prueba de detección en tiempo real; no incluye reconocimiento |
| **face_recognition** (dlib) | Comparar una cara de referencia contra el video de la cámara web | Verifica a una persona de referencia a la vez |
| **DeepFace** (FaceNet512 + RetinaFace) y ajuste fino de InceptionResNetV2 | Verificar cada cara contra carpetas de fotos por persona; intento de reentrenar una red con las fotos | DeepFace con FaceNet512 y RetinaFace fue la base de las fases siguientes |

Estas pruebas trabajaban con una o pocas personas frente a la cámara; para un salón completo el trabajo siguió con redes profundas (DeepFace).

### 2. Detección de rostros en fotos grupales (`experiments/face-detection/`)

Se comparó cada detector sobre fotos de salones y multitudes (`sampledata/`) y sobre un mini dataset de
61 imágenes con las caras etiquetadas a mano en CVAT (`minidataset/labels.xml`).

| Detector | Observación |
|---|---|
| Haar Cascades (OpenCV) | Prueba visual sobre una foto grupal (sin métricas guardadas) |
| MTCNN | Prueba visual sobre una foto grupal (sin métricas guardadas) |
| **RetinaFace** | Detectó **todas** las caras etiquetadas en las 3 imágenes de comparación (55/55, 68/68 y 44/44) en **0,4–0,7 s** por imagen |
| DSFD (PyTorch) | Detectó 52/55, 65/68 y 44/44, en **3,8–7,1 s** por imagen (unas 10 veces más lento) |
| YOLOv8 | Detecta *personas* completas, no rostros (p. ej. 15 personas y 8 sillas en una foto del salón); no sirve para recortar caras |
| Subdivisión de la imagen + RetinaFace | Dividir la foto en una cuadrícula y detectar en cada parte ayuda con caras muy pequeñas o lejanas |

**Elección: RetinaFace.** En la comparación medida contra las etiquetas fue el más preciso y además el más rápido.

### 3. Reconocimiento por similitud (`experiments/face-recognition/`)

Primero se reconoció a los estudiantes **comparando cada cara detectada contra fotos de referencia** de cada
estudiante con `DeepFace.verify` (FaceNet512, distancia coseno, umbral entre 0,41 y 0,49), más reglas para resolver
choques cuando dos caras coincidían con la misma persona. Se probó con un salón de ~20 estudiantes, con referencias
estandarizadas (`create_data/ref_data.py`) y con un caso de control con fotos públicas.

Funcionaba, pero **no escalaba**: cada cara se compara contra cada estudiante, así que el tiempo crece con el tamaño
del curso. En una de las pruebas, detectar las caras de un frame tardó ~21 s y compararlas contra **un solo** estudiante
otros ~13 s, y había que repetir esa comparación para los 19 estudiantes. Además, cada estudiante dependía de unas
pocas fotos de referencia.

### 4. Solución implementada: FaceNet512 + clasificador

En lugar de comparar contra cada referencia, se **entrena un clasificador**:

1. **Detección:** RetinaFace localiza cada rostro en la imagen.
2. **Representación:** FaceNet512 (vía DeepFace, preentrenado) convierte cada rostro en un vector de 512 números (*embedding*).
3. **Clasificación:** un **RandomForest** entrenado con cientos de fotos por estudiante decide a quién pertenece cada
   embedding con **una sola predicción**, sin importar cuántos estudiantes haya. Si la confianza es menor a 0,75, el rostro
   se marca como desconocido.
4. **Resultado:** imagen con cada rostro enmarcado (verde = reconocido con su nombre, rojo = desconocido) y listado por consola.

Por qué esta opción:

- **Velocidad:** el costo por cara es fijo, sin importar cuántos estudiantes haya en el curso.
- **Robustez:** aprende de muchas fotos por persona (ángulos, luz, distancia), no de unas pocas referencias.
- **Mantenimiento:** agregar un estudiante solo requiere sus fotos y volver a entrenar el clasificador; FaceNet512 no se reentrena.

### Estado

El pipeline completo (preparar datos → entrenar → reconocer) funciona y está en `create_data/`, `training/` e `inference/`.
El modelo incluido en `models/` reconoce a 5 estudiantes; hay que reentrenarlo con el dataset completo
(ver [`training/README.md`](training/README.md)). Pendiente para la asistencia: conectar la captura periódica desde la
cámara y el registro de la lista de asistencia.

## Estructura

```txt
dfacescan/
├── data/            Datos para alimentar los modelos (vacía en el repo; cada quien pone sus fotos) → data/README.md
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
