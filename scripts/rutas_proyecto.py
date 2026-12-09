"""Rutas del proyecto relativas a la ubicación de los módulos Python."""

from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
NOTEBOOK_DIR = PROJECT_ROOT / "notebook"
DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DIR = DATASET_DIR / "raw"
PROCESSED_DIR = DATASET_DIR / "processed"
