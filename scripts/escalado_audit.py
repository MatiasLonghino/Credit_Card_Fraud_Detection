"""Evidencia de ajuste del RobustScaler de alcance completo."""

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from smote_audit import RobustScalerCronometrado


_auditoria = ContextVar("auditoria_escalado_completo", default=None)


@contextmanager
def medir_escalado():
    registros = []
    token = _auditoria.set(registros)
    try:
        yield registros
    finally:
        _auditoria.reset(token)


class RobustScalerAuditado(RobustScalerCronometrado):
    def fit_transform(self, X, y=None, **params):
        resultado = super().fit_transform(X, y, **params)
        if not np.isfinite(resultado).all() or resultado.shape != X.shape:
            raise ValueError("El escalado completo produjo datos no finitos o un cambio de dimensiones.")
        if y is not None and not X.index.equals(y.index):
            raise ValueError("Las etiquetas y predictoras del escalador tienen índices distintos.")
        registros = _auditoria.get()
        if registros is not None:
            registros.append((X.index.to_numpy(copy=True), tuple(X.columns)))
        return resultado
