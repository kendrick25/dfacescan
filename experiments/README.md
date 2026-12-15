# experiments/ — Pruebas e investigación (archivo)

Aquí quedan las pruebas que llevaron a la versión final (`create_data/`, `training/`, `inference/`).
**No hace falta para usar el sistema.** Se conservan el código y los notebooks, pero sus datos se
quitaron o se redujeron a unas pocas imágenes públicas (ver [`docs/DATA.md`](../docs/DATA.md)), así que la mayoría
**no corre tal cual**: primero hay que crear las carpetas y poner las imágenes que se indican abajo.

Todas las carpetas de datos, pruebas y resultados de `experiments/` están en `.gitignore`.

| Carpeta | Qué se probó |
|---|---|
| `face-detection/` | Comparación de detectores: Haar Cascades, MTCNN, RetinaFace, DSFD, YOLOv8 y subdivisión de imágenes para caras pequeñas |
| `face-recognition/` | Reconocimiento por similitud contra fotos de referencia (DeepFace), pruebas de asistencia en el salón |
| `folders_test/` | Primeras pruebas con OpenCV/LBPH, MediaPipe y DeepFace |

Cada notebook se ejecuta **desde su propia carpeta** (las rutas son relativas a ella).

## Carpetas e imágenes necesarias

### face-detection/

| Notebook | Necesita | ¿Se crea solo? |
|---|---|---|
| `haarcascade/testhaarcascade.ipynb` | `../libs/opencv-data/haarcascades/*.xml` (quitado) → cambia la ruta por `cv2.data.haarcascades + "haarcascade_frontalface_default.xml"`; imagen `../sampledata/crowds/group-people-9.jpg` | No |
| `nrmtcnn/testmtcnn.ipynb` | `../sampledata/others/img-01.png` | No |
| `rnretinaface/testretinaface.ipynb` | `../sampledata/others/IMG_8812.jpg` | No |
| `rnretinaface/testsubdivisionretinaface.ipynb` | `../sampledata/classroom/20160622_101427.jpg`, `../sampledata/crowds/group-people-10.jpg` | No |
| `rnretinaface/test/testzoom.ipynb` | `./img2.jpg` (incluida) | `processed-images/` sí |
| `imageprocessing/subdivideimage.ipynb` | `../sampledata/crowds/group-people-12.jpg`, `../sampledata/others/img_3540.jpg` | No |
| `dsfdpytorch/testdsfdpytorch.ipynb` | `pip install -e .` en `dsfdpytorch/`; imágenes de `../minidataset/` y `../sampledata/` | No |
| `testdataset/test.ipynb`, `sample-retina-vs-dsfd.ipynb` | `../minidataset/image000.jpg … image060.jpg` + `../minidataset/labels.xml` (incluido, etiquetas de caras en formato XML de CVAT) | Las grillas `grid_*.png` sí |
| `testyolov8/test-persons.ipynb` | `pip install ultralytics`; pesos `./model/yolov8l.pt` y `yolov8s.pt` (quitados; `YOLO("yolov8s.pt")` los descarga), imágenes del salón en `../minidataset/data/classroom/test/` (quitadas: hay que poner las propias) | `model/` no |

`sampledata/` y `minidataset/` conservan solo 3 imágenes por carpeta; recupera el resto desde el commit `0c11f4c`
(ver `docs/DATA.md`) o usa tus propias imágenes con el mismo nombre.

### face-recognition/

Todos los notebooks usan rutas `./data/...` relativas a `experiments/face-recognition/`:

```txt
experiments/face-recognition/data/
├── classroom/                                     ← vacía en el repo: todas las fotos de estudiantes se quitaron
│   ├── ref/<apellido-nombre>/img-00.png ...      ← fotos de referencia de cada estudiante (CREAR)
│   ├── ref-standard/<apellido-nombre>/img-00.png ← generadas con create_data/ref_data.py (CREAR o generar)
│   ├── rawdata/s1/*.png                           ← fotos del salón, sesión 1 (CREAR)
│   ├── rawdata/s2/recording_<fecha>/frame-NNN.jpg ← frames de video del salón, sesión 2 (CREAR)
│   └── test/vd/frame-NNN.jpg, test/*.jpg          ← imágenes de prueba (CREAR)
├── scarlett-johansson/ref/img-ref-NN.png, test/img-NN.png   ← prueba con una persona pública (quedan 3 + 3 imágenes)
└── random/img-00.png                                         ← (test-report.ipynb)
```

- `scripts/createdirs.py` crea automáticamente las carpetas `data/classroom/ref/<estudiante>/` vacías
  (ejecútalo desde `scripts/`). Las demás hay que crearlas a mano.
- Las fotos de referencia deben tener **una sola cara** por imagen; los nombres `img-00.png`, `img-01.png`, … son los
  que buscan los notebooks.
- `recognition.py` y `test-recognition-attendance.ipynb` escriben `test.json` / `results/test.json` (la carpeta `results/` hay que crearla).
- `Untitled1.ipynb` escribe en `./output/` (crearla antes).

### folders_test/

Estos scripts tienen **rutas absolutas** de los equipos donde se escribieron (por ejemplo `D:/Nueva carpeta/Archivos UTP/...`).
Para usarlos hay que editar esas rutas.

| Script | Necesita |
|---|---|
| `PruebaUnion/Base_Data_Image.py`, `Base_Data_VD.py` | Carpeta de fotos/video de una persona y carpeta destino `Data/<persona>/` (editar rutas). Genera `rostro_N.jpg` |
| `PruebaUnion/Entrenamiento.py` | `Data/<persona>/*.jpg` → genera `ModelFaceFrontalData2024.xml` (LBPH; quitado del repo) |
| `PruebaUnion/Reconocimiento_Facial.py` | `ModelFaceFrontalData2024.xml` + `haarcascade_frontalface_default.xml` (incluido) + cámara |
| `PruebasLibrerias/*.py` | Cámara web o una imagen `img2.jpg` (editar ruta); `FaceID*.py` usan el haarcascade de OpenCV |
| `prueba_deepface/*.py` | Carpetas `data/<persona>/`, `test/` y `Resultados/` (crearlas y editar rutas). Ver `prueba_deepface/guia` |
