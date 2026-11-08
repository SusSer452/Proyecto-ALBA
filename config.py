"""Configuración central del proyecto."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FACES_DB_PATH = DATA_DIR / "faces.json"

# Modelo de InsightFace (buffalo_l = más preciso, buffalo_s = más rápido)
MODEL_NAME = "buffalo_l"
DET_SIZE = (640, 640)
EMBEDDING_SIZE = 512

# Se intenta primero la GPU y, si no está disponible, se usa la CPU
PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]

# Similitud coseno mínima para considerar que dos rostros son la misma persona.
# Sube el valor si hay falsos positivos, bájalo si no reconoce a personas conocidas.
SIMILARITY_THRESHOLD = 0.50
