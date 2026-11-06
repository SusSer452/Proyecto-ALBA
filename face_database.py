"""Almacenamiento persistente de rostros (embeddings) en un archivo JSON."""
import json
import os
from pathlib import Path

import numpy as np

from config import EMBEDDING_SIZE, FACES_DB_PATH, SIMILARITY_THRESHOLD


def _normalize(vec) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


class FaceDatabase:
    """
    Formato del JSON:
    {
      "Juan": {"embeddings": [[...512 floats...], [...]]},
      "Maria": {"embeddings": [[...]]}
    }
    Cada persona puede tener varios embeddings (distintos ángulos/luz),
    lo que mejora la precisión del reconocimiento.
    """

    def __init__(self, path: Path = FACES_DB_PATH):
        self.path = Path(path)
        self._data: dict = {}
        self._labels: list[str] = []
        self._matrix = np.empty((0, EMBEDDING_SIZE), dtype=np.float32)
        self.load()

    # ---------- Persistencia ----------
    def load(self) -> None:
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                self._data = json.load(f)
        else:
            self._data = {}
        self._rebuild_index()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)  # escritura atómica: evita JSON corrupto

    def _rebuild_index(self) -> None:
        """Convierte todo a una matriz de NumPy para comparar rápido en tiempo real."""
        labels, vectors = [], []
        for name, info in self._data.items():
            for emb in info["embeddings"]:
                labels.append(name)
                vectors.append(emb)
        self._labels = labels
        self._matrix = (
            np.asarray(vectors, dtype=np.float32)
            if vectors
            else np.empty((0, EMBEDDING_SIZE), dtype=np.float32)
        )

    # ---------- Gestión ----------
    def add_embedding(self, name: str, embedding) -> None:
        emb = _normalize(embedding).tolist()
        self._data.setdefault(name, {"embeddings": []})["embeddings"].append(emb)
        self.save()
        self._rebuild_index()

    def remove_person(self, name: str) -> bool:
        if name in self._data:
            del self._data[name]
            self.save()
            self._rebuild_index()
            return True
        return False

    def list_people(self) -> dict[str, int]:
        return {n: len(i["embeddings"]) for n, i in self._data.items()}

    # ---------- Reconocimiento ----------
    def identify(self, embedding, threshold: float = SIMILARITY_THRESHOLD):
        """Devuelve (nombre | None, similitud). None = rostro desconocido."""
        if len(self._labels) == 0:
            return None, 0.0
        sims = self._matrix @ _normalize(embedding)  # similitud coseno
        best = int(np.argmax(sims))
        score = float(sims[best])
        if score >= threshold:
            return self._labels[best], score
        return None, score
