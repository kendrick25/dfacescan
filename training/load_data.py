import os
import cv2

# Carpeta de entrenamiento por defecto: <repo>/data/faces/<Persona>/*.jpg
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "faces"))


def ensure_input_dir(path, hint):
    """Crea la carpeta de entrada si no existe y avisa qué poner en ella. Devuelve False si está vacía."""
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)
        print(f"[AVISO] Se creó la carpeta {path}\n        {hint}")
        return False
    if not os.listdir(path):
        print(f"[AVISO] La carpeta {path} está vacía.\n        {hint}")
        return False
    return True

def load_data(data_dir=DATA_DIR):
    print("Iniciando carga de datos...")
    images = []
    labels = []
    
    if not ensure_input_dir(data_dir, "Pon los recortes de rostro en <carpeta>/<Persona>/*.jpg (o genera con create_data/create_data_retina.py)"):
        return [], []

    for label in os.listdir(data_dir):
        label_dir = os.path.join(data_dir, label)
        if os.path.isdir(label_dir):
            print(f"Cargando imágenes de: {label}")
            for img_name in os.listdir(label_dir):
                img_path = os.path.join(label_dir, img_name)
                img = cv2.imread(img_path)
                if img is not None:
                    images.append(img_path)  # Guarda la ruta de la imagen
                    labels.append(label)      # Guarda la etiqueta
                else:
                    print(f"Error: No se pudo cargar la imagen {img_path}")

    print(f"Cargadas {len(images)} imágenes de {len(set(labels))} personas.")  # Mensaje de carga
    return images, labels


if __name__ == "__main__":
    # Verificación rápida: cuenta imágenes legibles por persona
    imgs, labs = load_data()
    for persona in sorted(set(labs)):
        print(f"  {persona}: {labs.count(persona)} imágenes")
