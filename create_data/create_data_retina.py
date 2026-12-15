"""
Paso 1 del pipeline: convierte fotos originales en recortes de rostro para entrenar.

Entrada : data/raw/<Persona>/*.jpg     (fotos completas, una carpeta por persona)
Salida  : data/faces/<Persona>/<Persona>_rostro_N.jpg   (un recorte por rostro detectado)

Uso (desde la raíz del repo):
    python create_data/create_data_retina.py
    python create_data/create_data_retina.py --input data/raw --output data/faces --margin 0.1
"""
import argparse
import os

import cv2
import imutils
from deepface import DeepFace

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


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


def process_person(person_name, images_path, person_data_path, margin_ratio, max_resize_attempts):
    os.makedirs(person_data_path, exist_ok=True)

    # Continuar la numeración si la carpeta ya tiene rostros (permite agregar fotos nuevas)
    count = len([f for f in os.listdir(person_data_path) if f.lower().endswith(IMG_EXT)])

    images = [f for f in os.listdir(images_path) if f.lower().endswith(IMG_EXT)]
    for image_name in images:
        image_path = os.path.join(images_path, image_name)
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"No se pudo leer la imagen {image_name}")
            continue

        faces_detected = False
        resize_attempts = 0
        # Intentar con imágenes cada vez más grandes hasta detectar rostros
        while resize_attempts < max_resize_attempts and not faces_detected:
            frame_resized = imutils.resize(frame, width=320 + resize_attempts * 100)
            scale_factor = frame.shape[1] / frame_resized.shape[1]
            try:
                faces = DeepFace.extract_faces(img_path=frame_resized, detector_backend="retinaface",
                                               enforce_detection=True)
                faces_detected = True
                for face_data in faces:
                    area = face_data["facial_area"]
                    x, y, w, h = area["x"], area["y"], area["w"], area["h"]

                    margin_x = int(w * margin_ratio)
                    margin_y = int(h * margin_ratio)

                    # Ajustar coordenadas al tamaño original y agregar margen
                    x = int(x * scale_factor) - margin_x
                    y = int(y * scale_factor) - margin_y
                    w = int(w * scale_factor) + 2 * margin_x
                    h = int(h * scale_factor) + 2 * margin_y

                    rostro = frame[max(y, 0):min(y + h, frame.shape[0]), max(x, 0):min(x + w, frame.shape[1])]
                    if rostro.size == 0:
                        continue
                    cv2.imwrite(os.path.join(person_data_path, f"{person_name}_rostro_{count}.jpg"), rostro)
                    count += 1
            except Exception as e:
                print(f"No se detectaron rostros en {image_name}, intento {resize_attempts + 1}: {e}")
            resize_attempts += 1

        if not faces_detected:
            print(f"No se detectaron rostros después de {max_resize_attempts} intentos en {image_name}.")


def main():
    parser = argparse.ArgumentParser(description="Recorta rostros de data/raw para entrenar el modelo.")
    parser.add_argument("--input", default=os.path.join(ROOT, "data", "raw"),
                        help="Carpeta con una subcarpeta de fotos por persona (por defecto data/raw)")
    parser.add_argument("--output", default=os.path.join(ROOT, "data", "faces"),
                        help="Carpeta destino de los recortes (por defecto data/faces)")
    parser.add_argument("--margin", type=float, default=0.0,
                        help="Margen extra alrededor del rostro, proporción del tamaño (0 = sin margen)")
    parser.add_argument("--attempts", type=int, default=5, help="Intentos de redimensionado por imagen")
    args = parser.parse_args()

    if not ensure_input_dir(args.input, "Pon una subcarpeta por persona con sus fotos: <carpeta>/<Persona>/foto.jpg"):
        return

    for person_name in sorted(os.listdir(args.input)):
        images_path = os.path.join(args.input, person_name)
        if not os.path.isdir(images_path):
            continue
        print(f"Procesando: {person_name}")
        process_person(person_name, images_path, os.path.join(args.output, person_name),
                       args.margin, args.attempts)

    print("Proceso de detección y almacenamiento de rostros completado.")


if __name__ == "__main__":
    main()
