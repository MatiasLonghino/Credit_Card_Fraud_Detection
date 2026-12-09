"""Auditoría de SMOTE y tiempos de escalado para el pipeline compartido."""

from contextvars import ContextVar
from time import perf_counter

import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import RobustScaler

from remuestreo import _auditorias


_tiempo_escalado = ContextVar("tiempo_escalado_smote", default=0.0)


class RobustScalerCronometrado(RobustScaler):
    def fit_transform(self, X, y=None, **params):
        inicio = perf_counter()
        salida = super().fit_transform(X, y, **params)
        _tiempo_escalado.set(perf_counter() - inicio)
        return salida


class SMOTEAuditado(SMOTE):
    def fit_resample(self, X, y, **params):
        inicio = perf_counter()
        X_salida, y_salida = super().fit_resample(X, y, **params)
        duracion = perf_counter() - inicio
        auditoria = _auditorias.get()
        if auditoria is not None:
            auditoria.append(auditar_smote(self, X, y, X_salida, y_salida, duracion))
        return X_salida, y_salida


def auditar_smote(sampler, X, y, X_salida, y_salida, segundos):
    entrada, salida = np.asarray(X), np.asarray(X_salida)
    originales, etiquetas = np.asarray(y), np.asarray(y_salida)
    if entrada.shape[1] != salida.shape[1] or not np.isfinite(salida).all():
        raise ValueError("SMOTE produjo un ancho distinto o datos no finitos.")
    if not np.array_equal(entrada, salida[:len(y)]) or not np.array_equal(originales, etiquetas[:len(y)]):
        raise ValueError("SMOTE no conservó intactas las observaciones originales.")
    antes = np.bincount(originales.astype(int), minlength=2)
    despues = np.bincount(etiquetas.astype(int), minlength=2)
    sinteticas = len(etiquetas) - len(originales)
    if (despues[0] != antes[0] or despues[1] != int(antes[0] * sampler.sampling_strategy)
            or not np.all(etiquetas[len(y):] == 1)):
        raise ValueError("SMOTE alteró la mayoría o la proporción solicitada.")
    escalado = _tiempo_escalado.get()
    _tiempo_escalado.set(0.0)
    return {
        "indices_train": y.index.to_numpy(copy=True),
        "n_predictoras": entrada.shape[1],
        "legitimas_antes": int(antes[0]), "fraudes_antes": int(antes[1]),
        "legitimas_despues": int(despues[0]), "fraudes_despues": int(despues[1]),
        "fraudes_reales": int(antes[1]), "fraudes_sinteticos": sinteticas,
        "total_antes": len(originales), "total_despues": len(etiquetas),
        "sinteticas_pct": 100 * sinteticas / len(etiquetas),
        "ratio_minoria_mayoria": despues[1] / despues[0], "sampling_time": segundos,
        "scaling_time": escalado, "verificado": True,
    }


def configurar_smote(semilla, sampling_strategy=.50, k_neighbors=5):
    return {
        "metodo": "smote", "constructor": SMOTEAuditado,
        "params": {"sampling_strategy": sampling_strategy, "k_neighbors": k_neighbors, "random_state": semilla},
    }
