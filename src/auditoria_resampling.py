"""Auditoría en tiempo de ejecución del escalado y remuestreo dentro de folds."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from typing import Any

from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

_AUDITORIAS: ContextVar[list[dict[str, Any]] | None] = ContextVar("auditorias_resampling", default=None)
_TIEMPO_ESCALADO: ContextVar[float] = ContextVar("tiempo_escalado_fold", default=0.0)


@contextmanager
def medir_remuestreo():
    """Captura registros de auditoría de escalado/remuestreo dentro de un ajuste."""
    registros: list[dict[str, Any]] = []
    token_aud = _AUDITORIAS.set(registros)
    token_esc = _TIEMPO_ESCALADO.set(0.0)
    try:
        yield registros
    finally:
        _AUDITORIAS.reset(token_aud)
        _TIEMPO_ESCALADO.reset(token_esc)


class RobustScalerCronometrado(RobustScaler):
    """RobustScaler que mide exclusivamente el tiempo de fit_transform en entrenamiento."""

    def fit_transform(self, X, y=None, **params):
        inicio = perf_counter()
        salida = super().fit_transform(X, y, **params)
        _TIEMPO_ESCALADO.set(perf_counter() - inicio)
        return salida


class RandomUnderSamplerAuditado(RandomUnderSampler):
    """RandomUnderSampler con verificación de conservación exacta de observaciones."""

    def fit_resample(self, X, y, **params):
        inicio = perf_counter()
        X_res, y_res = super().fit_resample(X, y, **params)
        duracion = perf_counter() - inicio
        auditorias = _AUDITORIAS.get()
        if auditorias is not None:
            auditorias.append(_auditar_rus(self, X, y, X_res, y_res, duracion))
        return X_res, y_res


class SMOTEAuditado(SMOTE):
    """SMOTE con verificación de integridad de originales y conteo sintético exacto."""

    def fit_resample(self, X, y, **params):
        inicio = perf_counter()
        X_res, y_res = super().fit_resample(X, y, **params)
        duracion = perf_counter() - inicio
        auditorias = _AUDITORIAS.get()
        if auditorias is not None:
            auditorias.append(_auditar_smote(self, X, y, X_res, y_res, duracion))
        return X_res, y_res


def _auditar_rus(sampler, X, y, X_res, y_res, segundos: float) -> dict[str, Any]:
    posiciones = sampler.sample_indices_
    X_in = np.asarray(X)
    X_out = np.asarray(X_res)
    y_in = np.asarray(y, dtype=int)
    y_out = np.asarray(y_res, dtype=int)

    if np.unique(posiciones).size != len(posiciones) or np.any((posiciones < 0) | (posiciones >= len(y_in))):
        raise ValueError("RUS repitió filas o seleccionó posiciones fuera del entrenamiento.")
    if not np.array_equal(X_in[posiciones], X_out, equal_nan=True):
        raise ValueError("RUS modificó o sintetizó valores de predictores.")
    if not np.array_equal(y_in[posiciones], y_out):
        raise ValueError("RUS desalineó etiquetas.")

    antes = np.bincount(y_in, minlength=2)
    despues = np.bincount(y_out, minlength=2)
    esperado_maj = int(antes[1] / float(sampler.sampling_strategy))
    if despues[1] != antes[1] or abs(int(despues[0]) - esperado_maj) > 1:
        raise ValueError("RUS no conservó la clase minoritaria o la proporción solicitada.")

    retiradas = len(y_in) - len(y_out)
    escalado = _TIEMPO_ESCALADO.get()
    return {
        "metodo": "rus",
        "indices_len": len(y_in),
        "legitimas_antes": int(antes[0]),
        "fraudes_antes": int(antes[1]),
        "legitimas_despues": int(despues[0]),
        "fraudes_despues": int(despues[1]),
        "fraudes_reales": int(antes[1]),
        "fraudes_sinteticos": 0,
        "eliminadas": int(retiradas),
        "eliminadas_pct": 100.0 * retiradas / len(y_in),
        "filas_despues": int(len(y_out)),
        "ratio_minoria_mayoria": float(despues[1] / despues[0]),
        "sampling_time": float(segundos),
        "scaling_time": float(escalado),
        "verificado": True,
    }


def _auditar_smote(sampler, X, y, X_res, y_res, segundos: float) -> dict[str, Any]:
    X_in = np.asarray(X)
    X_out = np.asarray(X_res)
    y_in = np.asarray(y, dtype=int)
    y_out = np.asarray(y_res, dtype=int)

    if X_in.shape[1] != X_out.shape[1] or not np.isfinite(X_out).all():
        raise ValueError("SMOTE produjo dimensiones distintas o valores no finitos.")
    if not np.array_equal(X_in, X_out[: len(y_in)]) or not np.array_equal(y_in, y_out[: len(y_in)]):
        raise ValueError("SMOTE alteró las observaciones originales del fold.")

    antes = np.bincount(y_in, minlength=2)
    despues = np.bincount(y_out, minlength=2)
    sinteticas = len(y_out) - len(y_in)
    esperado_min = int(antes[0] * float(sampler.sampling_strategy))
    if despues[0] != antes[0] or abs(int(despues[1]) - esperado_min) > 1 or not np.all(y_out[len(y_in) :] == 1):
        raise ValueError("SMOTE alteró la clase mayoritaria o generó etiquetas fuera de la minoritaria.")

    escalado = _TIEMPO_ESCALADO.get()
    return {
        "metodo": "smote",
        "indices_len": len(y_in),
        "legitimas_antes": int(antes[0]),
        "fraudes_antes": int(antes[1]),
        "legitimas_despues": int(despues[0]),
        "fraudes_despues": int(despues[1]),
        "fraudes_reales": int(antes[1]),
        "fraudes_sinteticos": int(sinteticas),
        "eliminadas": 0,
        "eliminadas_pct": 0.0,
        "filas_despues": int(len(y_out)),
        "ratio_minoria_mayoria": float(despues[1] / despues[0]),
        "sampling_time": float(segundos),
        "scaling_time": float(escalado),
        "verificado": True,
    }


def consolidar_auditoria_fold(registros: list[dict[str, Any]], n_train_original: int, n_fraudes_original: int) -> dict[str, Any]:
    """Resume una o más etapas de remuestreo ejecutadas en un mismo fold."""
    if not registros:
        return {
            "legitimas_antes": n_train_original - n_fraudes_original,
            "fraudes_antes": n_fraudes_original,
            "legitimas_despues": n_train_original - n_fraudes_original,
            "fraudes_despues": n_fraudes_original,
            "fraudes_reales": n_fraudes_original,
            "fraudes_sinteticos": 0,
            "eliminadas": 0,
            "filas_despues": n_train_original,
            "sampling_time": 0.0,
            "scaling_time": float(_TIEMPO_ESCALADO.get()),
        }
    primero, ultimo = registros[0], registros[-1]
    return {
        "legitimas_antes": primero["legitimas_antes"],
        "fraudes_antes": primero["fraudes_antes"],
        "legitimas_despues": ultimo["legitimas_despues"],
        "fraudes_despues": ultimo["fraudes_despues"],
        "fraudes_reales": primero["fraudes_reales"],
        "fraudes_sinteticos": sum(r["fraudes_sinteticos"] for r in registros),
        "eliminadas": sum(r["eliminadas"] for r in registros),
        "filas_despues": ultimo["filas_despues"],
        "sampling_time": sum(r["sampling_time"] for r in registros),
        "scaling_time": float(max(r["scaling_time"] for r in registros)),
    }


def tabla_resumen_auditoria(filas_auditoria: list[dict[str, Any]]) -> pd.DataFrame:
    """Convierte la lista de auditorías de folds en DataFrame agregado por media."""
    df = pd.DataFrame(filas_auditoria)
    return df.mean(numeric_only=True).to_frame().T
