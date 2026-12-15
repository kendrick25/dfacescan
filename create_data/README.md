# create_data/ — Preparar las imágenes

Convierte fotos normales en recortes de rostro listos para el modelo. Los dos scripts usan
RetinaFace (vía DeepFace) para detectar las caras.

| Script | Entrada (hay que crearla) | Salida (se crea sola) | Para qué sirve |
|---|---|---|---|
| `create_data_retina.py` | `data/raw/<Persona>/*.jpg` | `data/faces/<Persona>/<Persona>_rostro_N.jpg` | **Datos de entrenamiento** del clasificador |
| `ref_data.py` | `data/ref/<persona>/*.jpg` | `data/ref-standard/<persona>/img-NN.png` | Referencias de tamaño fijo (224×298) para los notebooks de verificación por similitud |

## Carpetas que debes crear

Solo las de **entrada**. Si no existen, el script las crea vacías, avisa y se detiene para que
pongas las fotos:

```txt
data/raw/
├── Anibal/      foto1.jpg, foto2.png ...
├── Camilo/
└── Thais/
```

- Una subcarpeta **por persona**; el nombre de la subcarpeta es la etiqueta que usará el modelo.
- Formatos aceptados: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.
- Pueden ser fotos individuales o grupales, pero en las grupales se recortan **todas** las caras:
  revisa `data/faces/<Persona>/` después y borra las que no correspondan.

## Uso

Desde la raíz del repo:

```powershell
python create_data/create_data_retina.py
# opciones:
python create_data/create_data_retina.py --input data/raw --output data/faces --margin 0.1 --attempts 5
```

- `--margin`: agranda el recorte alrededor de la cara (0.1 = 10 %). El modelo actual se entrenó con `0`.
- `--attempts`: si no encuentra caras, reintenta con la imagen más grande (320 px, 420 px, …).
- Si la carpeta de salida ya tiene recortes, la numeración continúa (no sobreescribe).

```powershell
python create_data/ref_data.py
python create_data/ref_data.py --input data/ref --output data/ref-standard --margin 0.2 --width 224
```

El paso siguiente es el entrenamiento: [`training/README.md`](../training/README.md).
