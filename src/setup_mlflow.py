"""Inicialización, utilidades SHA-256 y registro verificable en MLflow SQLite local."""

import hashlib
import json
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
from sklearn.base import BaseEstimator

from src.config import (
    MLFLOW_ARTIFACTS_DIR,
    MLFLOW_EXPERIMENTS,
    MLFLOW_TRACKING_URI,
)


def sha_archivo(ruta: Path) -> str:
    """Calcula el digest SHA-256 de un archivo binario."""
    with Path(ruta).open("rb") as archivo:
        return hashlib.file_digest(archivo, "sha256").hexdigest()


def huella_indices(indices: Any) -> str:
    """Calcula un digest SHA-256 determinista sobre un arreglo de índices enteros."""
    arr = np.asarray(indices, dtype="<i8")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _serializar_json(valor: Any) -> Any:
    if isinstance(valor, Path):
        return str(valor)
    if isinstance(valor, np.generic):
        return valor.item()
    if isinstance(valor, np.ndarray):
        return valor.tolist()
    if isinstance(valor, BaseEstimator):
        return {"constructor": f"{type(valor).__module__}.{type(valor).__qualname__}", "params": valor.get_params(deep=False)}
    if callable(valor):
        return f"{valor.__module__}.{valor.__qualname__}"
    raise TypeError(f"Tipo no serializable en JSON canónico: {type(valor).__name__}.")


def json_canonico(valor: Any) -> str:
    """Serializa un objeto a JSON ordenado sin espacios ambiguos."""
    return json.dumps(
        valor,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=_serializar_json,
    )


def escribir_sha256_manifiesto(carpeta: Path) -> dict[str, str]:
    """Genera sha256.json con las huellas de todos los artefactos contenidos en carpeta."""
    carpeta = Path(carpeta)
    manifiesto = {
        p.relative_to(carpeta).as_posix(): sha_archivo(p)
        for p in sorted(carpeta.rglob("*"))
        if p.is_file() and p.name != "sha256.json"
    }
    (carpeta / "sha256.json").write_text(json_canonico(manifiesto) + "\n", encoding="utf-8")
    return manifiesto


def ensure_mlflow_experiments() -> dict[str, str]:
    """Configura el tracking URI SQLite local y garantiza los 3 experimentos base."""
    MLFLOW_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    experiment_ids: dict[str, str] = {}
    for exp_name in MLFLOW_EXPERIMENTS:
        existing = client.get_experiment_by_name(exp_name)
        if existing is None:
            artifact_uri = (MLFLOW_ARTIFACTS_DIR / exp_name).resolve().as_uri()
            exp_id = client.create_experiment(exp_name, artifact_location=artifact_uri)
        else:
            exp_id = existing.experiment_id
        experiment_ids[exp_name] = exp_id
    return experiment_ids


def log_parametros_seguros(params: dict[str, Any]) -> None:
    """Registra parámetros respetando el límite de 500 caracteres de MLflow."""
    limpios = {}
    for clave, valor in params.items():
        texto = valor if isinstance(valor, str) else json_canonico(valor)
        if len(texto) > 500:
            digest = hashlib.sha256(texto.encode("utf-8")).hexdigest()[:16]
            texto = f"{texto[:470]}...sha256:{digest}"
        limpios[clave] = texto
    mlflow.log_params(limpios)


def log_metricas_finitas(metrics: dict[str, Any]) -> None:
    """Registra solo métricas numéricas finitas en MLflow."""
    limpias = {k: float(v) for k, v in metrics.items() if v is not None and np.isfinite(float(v))}
    mlflow.log_metrics(limpias)


if __name__ == "__main__":
    ids = ensure_mlflow_experiments()
    print(f"MLflow tracking URI: {MLFLOW_TRACKING_URI}")
    for name, exp_id in ids.items():
        print(f"  - Experiment '{name}' (id={exp_id})")
