# inference/ — Usar el modelo para reconocer personas

`test_models.py` toma fotos (por ejemplo del salón), detecta todas las caras con RetinaFace, calcula su
embedding con FaceNet512 y le pregunta al clasificador quién es cada una.

## Carpetas

| Carpeta | ¿Hay que crearla? | Contenido |
|---|---|---|
| `inference/test/` | **Sí** (si no existe, el script la crea vacía, avisa y se detiene) | Fotos a analizar: `.jpg`, `.jpeg` o `.png`. Pueden tener varias personas. |
| `inference/result/` | No, se crea sola | `result_<nombre>.jpg` con los recuadros dibujados |
| `models/` | Ya existe en el repo | `face_classifier.pkl` y `label_encoder.pkl` (ver `models/README.md`) |

Ambas carpetas están en `.gitignore`: las fotos de prueba y los resultados no se suben.

## Uso

Desde la raíz del repo:

```powershell
python inference/test_models.py
# con otras carpetas / umbrales:
python inference/test_models.py --input mis_fotos --output salida --confidence 0.75 --similarity 0.92 --distance 20
```

Salida en consola, por cada cara: etiqueta y coordenadas. En la imagen: **verde** = persona reconocida (con su nombre),
**rojo** = desconocido.

## Cómo decide (umbrales)

| Parámetro | Defecto | Efecto |
|---|---|---|
| `--confidence` | 0.75 | Probabilidad mínima del clasificador para aceptar un nombre. Súbelo si hay confusiones, bájalo si salen demasiados "desconocido". |
| `--similarity` | 0.92 | Similitud coseno para reutilizar una cara ya reconocida en una imagen anterior… |
| `--distance` | 20 | …siempre que esté a menos de estos píxeles de la posición anterior (útil para frames de video seguidos). |

- Caras de menos de 30×30 px se marcan como desconocidas.
- Una misma persona no se asigna dos veces por la regla de similitud, pero el clasificador sí puede repetir nombres.
- El clasificador **solo conoce a las personas con las que se entrenó**: cualquier otra cara aparecerá con el nombre
  más parecido si supera el umbral de confianza.

## Ver qué hay dentro del modelo

```powershell
python inference/inspect_model.py
```

Muestra el tipo de clasificador y la lista de personas que reconoce.
