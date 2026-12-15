# models/ — Modelo entrenado

| Archivo | En el repo | Qué es |
|---|---|---|
| `face_classifier.pkl` | Sí | RandomForest (100 árboles) entrenado sobre embeddings FaceNet512 (512 dimensiones) |
| `label_encoder.pkl` | Sí | Traduce el número de clase al nombre de la persona |
| `embeddings.npy`, `labels.npy` | No (`.gitignore`) | Intermedios de `training/generate_embeddings.py`; se regeneran |
| `informe/` | Sí | Reportes del último entrenamiento (JSON, gráficos, `model_analysis.md`) |

**Modelo actual** (18-nov-2024): reconoce `Anibal`, `Camilo`, `Edward`, `Jeison`, `Kendrick`.
Thais quedó fuera por un bug ya corregido (ver `training/README.md`); conviene reentrenar.

- Se usa desde `inference/test_models.py` y se regenera con los scripts de `training/`.
- Los `.pkl` se cargan con `joblib`; usa las mismas versiones de `scikit-learn` y `numpy` con que se entrenaron
  (ver `requirements.txt`), si no puede fallar al cargar.
- Los pesos de FaceNet512 y RetinaFace **no** están aquí: DeepFace los descarga solo en `~/.deepface/weights`.
