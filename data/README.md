# data/ — Datos para alimentar los modelos

Esta carpeta está **vacía en el repositorio**: las fotos de rostros no se suben (todo lo que pongas aquí queda
ignorado por `.gitignore`). Cada quien guarda sus datos en local dentro de estas carpetas, con esta estructura.
No hace falta crearlas a mano: los scripts las crean la primera vez y avisan qué poner en cada una.

```txt
data/
├── raw/            ← 1. Fotos originales, una carpeta por persona
│   └── <Persona>/foto1.jpg, foto2.jpg ...
├── faces/          ← 2. Recortes de rostro (los genera create_data_retina.py). ESTO entrena el modelo
│   └── <Persona>/<Persona>_rostro_0.jpg ...
├── ref/            ← (opcional) Fotos de referencia para verificación por similitud
│   └── <persona>/...
└── ref-standard/   ← (opcional) Referencias estandarizadas 224x298 (las genera ref_data.py)
    └── <persona>/img-00.png ...
```

## Cómo agregar una persona nueva al modelo

1. Crea `data/raw/<Nombre>/` y copia ahí sus fotos. El **nombre de la carpeta es la etiqueta** que
   mostrará el modelo, así que usa siempre el mismo (por ejemplo `Thais`, no `TAHIS` en un lado y `Thais` en otro).
2. Recorta los rostros:
   ```powershell
   python create_data/create_data_retina.py
   ```
   Esto crea `data/faces/<Nombre>/`. Revisa a mano esa carpeta y **borra los recortes que no sean de esa
   persona** (en fotos grupales se recortan todas las caras).
3. Reentrena (ver `training/README.md`):
   ```powershell
   python training/generate_embeddings.py
   python training/train_classifier.py
   ```

Si ya tienes recortes de rostro listos, puedes saltarte el paso 2 y copiarlos directamente a `data/faces/<Nombre>/`.

## Recomendaciones para buenos datos

- **Cantidad:** mínimo ~20 rostros por persona; idealmente 100+. Intenta que todas las personas tengan
  cantidades parecidas (en el modelo actual había de 506 a 1.368 por persona).
- **Variedad:** distintos ángulos, iluminación, distancia a la cámara, con y sin lentes. Incluye fotos tomadas
  en el salón real, con la misma cámara que se usará para la asistencia.
- **Limpieza:** un solo rostro por recorte, nada borroso ni demasiado pequeño (< 30 px se descarta en la inferencia).
- **Formato:** `.jpg`, `.jpeg`, `.png`, `.bmp` o `.webp`.
- **Privacidad:** son fotos de personas reales. No las subas al repo público; compártelas por un medio privado.

El inventario de lo que se quitó del repo y cómo recuperarlo está en [`docs/DATA.md`](../docs/DATA.md).
