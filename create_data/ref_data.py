"""
Genera imágenes de referencia estandarizadas (una cara por imagen, tamaño fijo 224x298, relación 3:4).

Entrada : data/ref/<persona>/*.jpg            (fotos de referencia, una carpeta por persona)
Salida  : data/ref-standard/<persona>/img-NN.ext

Estas referencias se usan para comparar rostros por similitud (verificación) en los
notebooks de asistencia de experiments/face-recognition. No se usan para entrenar el clasificador.

Uso (desde la raíz del repo):
    python create_data/ref_data.py
    python create_data/ref_data.py --input data/ref --output data/ref-standard --margin 0.2 --width 224
"""
import argparse
import os

import cv2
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


def main():
    parser = argparse.ArgumentParser(description="Crea recortes de referencia estandarizados.")
    parser.add_argument("--input", default=os.path.join(ROOT, "data", "ref"))
    parser.add_argument("--output", default=os.path.join(ROOT, "data", "ref-standard"))
    parser.add_argument("--margin", type=float, default=0.2, help="Margen extra alrededor del rostro")
    parser.add_argument("--width", type=int, default=224, help="Ancho del recorte final")
    args = parser.parse_args()

    aspect_ratio = 3 / 4
    output_width = args.width
    output_height = int(output_width / aspect_ratio)

    if not ensure_input_dir(args.input, "Pon una subcarpeta por persona con sus fotos de referencia: <carpeta>/<persona>/foto.jpg"):
        return

    for person_name in sorted(os.listdir(args.input)):
        images_path = os.path.join(args.input, person_name)
        if not os.path.isdir(images_path):
            continue
        person_data_path = os.path.join(args.output, person_name)
        os.makedirs(person_data_path, exist_ok=True)

        count = 0
        for image_name in sorted(os.listdir(images_path)):
            if not image_name.lower().endswith(IMG_EXT):
                continue
            frame = cv2.imread(os.path.join(images_path, image_name))
            if frame is None:
                print(f"No se pudo leer la imagen {image_name}")
                continue
            try:
                faces = DeepFace.extract_faces(img_path=frame, detector_backend="retinaface",
                                               enforce_detection=False)
            except Exception as e:
                print(f"Error al procesar la imagen {image_name}: {e}")
                continue

            for face_data in faces:
                area = face_data["facial_area"]
                x, y, w, h = area["x"], area["y"], area["w"], area["h"]
                margin_x, margin_y = int(w * args.margin), int(h * args.margin)
                x = max(x - margin_x, 0)
                y = max(y - margin_y, 0)
                w = min(w + 2 * margin_x, frame.shape[1] - x)
                h = min(h + 2 * margin_y, frame.shape[0] - y)

                rostro = frame[y:y + h, x:x + w]
                if rostro.size == 0:
                    print(f"Rostro vacío en la imagen {image_name}")
                    continue
                rostro = cv2.resize(rostro, (output_width, output_height))

                ext = os.path.splitext(image_name)[1].lower()
                output_path = os.path.join(person_data_path, f"img-{count:02d}{ext}")
                if ext in (".jpg", ".jpeg"):
                    cv2.imwrite(output_path, rostro, [cv2.IMWRITE_JPEG_QUALITY, 95])
                elif ext == ".png":
                    cv2.imwrite(output_path, rostro, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                else:
                    cv2.imwrite(output_path, rostro)
                print(f"Imagen guardada: {output_path}")
                count += 1

    print("Proceso de detección y almacenamiento de rostros completado.")


if __name__ == "__main__":
    main()
