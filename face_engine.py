"""Envoltorio de InsightFace (detección + embeddings) con soporte GPU."""
import cv2
import numpy as np

from config import DET_SIZE, MODEL_NAME, PROVIDERS


def _preload_cuda_libs() -> None:
    """Permite que onnxruntime-gpu encuentre las DLL de CUDA/cuDNN ya incluidas con PyTorch."""
    try:
        import torch  # noqa: F401  (cargar torch primero deja disponibles las DLL de CUDA)
    except ImportError:
        pass
    try:
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
    except Exception:
        pass


class FaceEngine:
    def __init__(self):
        _preload_cuda_libs()
        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(name=MODEL_NAME, providers=PROVIDERS)
        self.app.prepare(ctx_id=0, det_size=DET_SIZE)  # ctx_id=0 -> primera GPU
        self._report_device()

    def _report_device(self) -> None:
        import onnxruntime as ort
        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            print("[FaceEngine] Usando GPU (CUDA).")
        else:
            print("[FaceEngine] CUDA NO disponible: se usa CPU. "
                  "Revisa que onnxruntime-gpu esté instalado (y no onnxruntime).")

    def detect(self, frame_bgr: np.ndarray):
        """Devuelve la lista de rostros detectados (cada uno con .bbox y .normed_embedding)."""
        return self.app.get(frame_bgr)

    def largest_face(self, frame_bgr: np.ndarray):
        faces = self.detect(frame_bgr)
        if not faces:
            return None
        return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def read_image(path) -> np.ndarray | None:
    """Lee imágenes también con rutas con acentos/espacios en Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)
