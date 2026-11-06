"""
Registro de rostros. Ejemplos:

  python register_face.py add --name Juan --images foto1.jpg foto2.jpg
  python register_face.py add --name Juan --folder fotos/juan
  python register_face.py camera --name Juan
  python register_face.py list
  python register_face.py delete --name Juan
"""
import argparse
from pathlib import Path

import cv2

from face_database import FaceDatabase
from face_engine import FaceEngine, read_image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def add_from_images(engine: FaceEngine, db: FaceDatabase, name: str, paths: list[Path]) -> None:
    saved = 0
    for path in paths:
        img = read_image(path)
        if img is None:
            print(f"  [X] No se pudo leer: {path}")
            continue
        face = engine.largest_face(img)
        if face is None:
            print(f"  [X] No se detectó rostro en: {path.name}")
            continue
        db.add_embedding(name, face.normed_embedding)
        saved += 1
        print(f"  [OK] {path.name}")
    print(f"\n{saved}/{len(paths)} rostros guardados para '{name}'.")


def add_from_camera(engine: FaceEngine, db: FaceDatabase, name: str, camera_index: int) -> None:
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)  # CAP_DSHOW abre más rápido en Windows
    if not cap.isOpened():
        print("No se pudo abrir la cámara.")
        return

    saved = 0
    print("ESPACIO = guardar rostro | ESC o Q = salir")
    print("Tip: guarda 3-5 capturas con distinto ángulo e iluminación.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        face = engine.largest_face(frame)
        view = frame.copy()
        if face is not None:
            x1, y1, x2, y2 = map(int, face.bbox)
            cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(view, f"{name} - guardados: {saved}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("Registro de rostro", view)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == 32:  # ESPACIO
            if face is None:
                print("  [X] No se detecta rostro, intenta de nuevo.")
            else:
                db.add_embedding(name, face.normed_embedding)
                saved += 1
                print(f"  [OK] Captura {saved} guardada.")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n{saved} rostros guardados para '{name}'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gestión de rostros conocidos")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_add = sub.add_parser("add", help="Registrar desde imágenes")
    p_add.add_argument("--name", required=True)
    p_add.add_argument("--images", nargs="*", default=[])
    p_add.add_argument("--folder")

    p_cam = sub.add_parser("camera", help="Registrar desde la cámara")
    p_cam.add_argument("--name", required=True)
    p_cam.add_argument("--camera-index", type=int, default=0)

    sub.add_parser("list", help="Listar personas registradas")

    p_del = sub.add_parser("delete", help="Eliminar una persona")
    p_del.add_argument("--name", required=True)

    args = parser.parse_args()
    db = FaceDatabase()

    if args.cmd == "list":
        people = db.list_people()
        if not people:
            print("No hay rostros registrados.")
        for n, c in people.items():
            print(f"- {n}: {c} muestra(s)")
        return

    if args.cmd == "delete":
        print("Eliminado." if db.remove_person(args.name) else "Esa persona no existe.")
        return

    engine = FaceEngine()
    if args.cmd == "add":
        paths = [Path(p) for p in args.images]
        if args.folder:
            paths += [p for p in Path(args.folder).iterdir() if p.suffix.lower() in IMAGE_EXTS]
        if not paths:
            print("Indica --images o --folder.")
            return
        add_from_images(engine, db, args.name, paths)
    elif args.cmd == "camera":
        add_from_camera(engine, db, args.name, args.camera_index)


if __name__ == "__main__":
    main()
