# training/ — Entrenar el modelo de reconocimiento

El modelo tiene dos partes:

1. **FaceNet512** (preentrenado, vía DeepFace): convierte cada rostro en un vector de 512 números (*embedding*).
   No se reentrena; se descarga solo la primera vez (~95 MB en `~/.deepface/weights`).
2. **RandomForestClassifier** (scikit-learn): aprende a qué persona pertenece cada embedding. **Esto es lo que se entrena.**

## Carpetas

| Carpeta | ¿Hay que crearla? | Contenido |
|---|---|---|
| `data/faces/<Persona>/` | **Sí** (o generarla con `create_data/create_data_retina.py`) | Recortes de rostro, uno por imagen |
| `models/` | No, se crea sola | `face_classifier.pkl`, `label_encoder.pkl`, `embeddings.npy`, `labels.npy` |
| `models/informe/` | No, se crea sola | Reportes JSON, gráficos y `model_analysis.md` |

Requisitos de los datos:
- Al menos **2 personas**.
- Al menos **2 imágenes válidas por persona** (recomendado 100+), porque el 20 % se separa para validar.
- Cada imagen debe contener una cara detectable; las que fallan se saltan y se reportan en `failed_images`.

## Pasos

Desde la raíz del repo, en este orden:

```powershell
python training/load_data.py            # 1. (opcional) verifica cuántas imágenes hay por persona
python training/generate_embeddings.py  # 2. calcula los embeddings → models/embeddings.npy + labels.npy
python training/train_classifier.py     # 3. entrena y guarda models/face_classifier.pkl + label_encoder.pkl
python training/analyze_results.py      # 4. (opcional) gráficos y models/informe/model_analysis.md
```

El paso 2 es el lento (en el entrenamiento original, ~4.400 imágenes tardaron ~25 min en GPU).
Cada vez que agregues o quites personas/fotos hay que repetir los pasos 2 y 3.

## Cambios respecto a la versión anterior

- **Bug corregido:** cuando una imagen fallaba, se descartaba su embedding pero no su etiqueta, así que
  todas las etiquetas siguientes quedaban desfasadas. En el modelo de noviembre 2024 fallaron 593 de 4.985
  imágenes y por eso **Thais quedó fuera del modelo** (solo reconoce Anibal, Camilo, Edward, Jeison y Kendrick).
  Se recomienda reentrenar con el dataset completo.
- La validación ahora usa un 20 % estratificado (antes era ~9 imágenes en total, por eso la precisión de 1.00 no era representativa).
- Las rutas ya no dependen de la carpeta desde donde ejecutes el script.
