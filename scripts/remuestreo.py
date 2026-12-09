"""Auditoría del RandomUnderSampler sin cambiar su selección de observaciones."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

import numpy as np
from imblearn.under_sampling import RandomUnderSampler


_auditorias = ContextVar("auditorias_remuestreo", default=None)


@contextmanager
def medir_remuestreo():
    registros = []
    token = _auditorias.set(registros)
    try:
        yield registros
    finally:
        _auditorias.reset(token)


class RandomUnderSamplerAuditado(RandomUnderSampler):
    """Ejecuta el mismo sampler y registra evidencia únicamente durante el ajuste."""

    def fit_resample(self, X, y, **params):
        inicio = perf_counter()
        X_reducido, y_reducido = super().fit_resample(X, y, **params)
        segundos = perf_counter() - inicio
        auditorias = _auditorias.get()
        if auditorias is not None:
            auditorias.append(auditar_muestra(self, X, y, X_reducido, y_reducido, segundos))
        return X_reducido, y_reducido


def auditar_muestra(sampler, X, y, X_reducido, y_reducido, segundos):
    posiciones = sampler.sample_indices_
    etiquetas = np.asarray(y)
    nuevas = np.asarray(y_reducido)
    if np.unique(posiciones).size != len(posiciones) or np.any((posiciones < 0) | (posiciones >= len(y))):
        raise ValueError("El remuestreo repitió filas o usó posiciones fuera del entrenamiento.")
    if not np.array_equal(np.asarray(X)[posiciones], np.asarray(X_reducido), equal_nan=True):
        raise ValueError("El sampler cambió o sintetizó filas.")
    if not np.array_equal(etiquetas[posiciones], nuevas):
        raise ValueError("El sampler cambió las etiquetas.")
    if X.shape[1] != X_reducido.shape[1]:
        raise ValueError("El sampler cambió el número de predictoras.")
    antes = np.bincount(etiquetas.astype(int), minlength=2)
    despues = np.bincount(nuevas.astype(int), minlength=2)
    if antes[1] != despues[1] or despues[0] != int(antes[1] / sampler.sampling_strategy):
        raise ValueError("La reducción no respetó la minoría o la proporción solicitada.")
    retiradas = len(y) - len(y_reducido)
    return {
        "indices_train": y.index.to_numpy(copy=True),
        "posiciones_seleccionadas": posiciones.copy(),
        "n_predictoras": X.shape[1],
        "legitimas_antes": int(antes[0]), "fraudes_antes": int(antes[1]),
        "legitimas_despues": int(despues[0]), "fraudes_despues": int(despues[1]),
        "eliminadas": retiradas, "eliminadas_pct": 100 * retiradas / len(y),
        "ratio_minoria_mayoria": despues[1] / despues[0], "sampling_time": segundos,
        "verificado": True,
    }


def configurar_undersampling(semilla, sampling_strategy=.10):
    return {
        "metodo": "random_undersampling", "constructor": RandomUnderSamplerAuditado,
        "params": {"sampling_strategy": sampling_strategy, "random_state": semilla, "replacement": False},
    }
