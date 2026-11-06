"""Prueba rápida: cámara + reconocimiento con la base de rostros guardada.
Verde = conocido, Rojo = desconocido. (YOLOv5 se integrará después en otro módulo.)"""
import time

import cv2

from face_database import FaceDatabase
from face_engine import FaceEngine


def main() -> None:
    db = FaceDatabase()  # lee data/faces.json
    print("Personas cargadas:", db.list_people())
    engine = FaceEngine()

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    prev = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        for face in engine.detect(frame):
            name, score = db.identify(face.normed_embedding)
            color = (0, 255, 0) if name else (0, 0, 255)
            label = f"{name} ({score:.2f})" if name else f"Desconocido ({score:.2f})"
            x1, y1, x2, y2 = map(int, face.bbox)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        now = time.time()
        cv2.putText(frame, f"FPS: {1 / (now - prev):.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        prev = now

        cv2.imshow("Prueba de reconocimiento", frame)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
