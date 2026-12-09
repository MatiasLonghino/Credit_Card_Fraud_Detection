"""Catálogo de modelos, estrategias de balanceo y evaluación CV sin data leakage."""

from collections import Counter
from time import perf_counter
from typing import Any
import warnings

from imblearn.pipeline import Pipeline as ImbPipeline
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
import xgboost as xgb

from src.auditoria_resampling import (
    RandomUnderSamplerAuditado,
    RobustScalerCronometrado,
    SMOTEAuditado,
    consolidar_auditoria_fold,
    medir_remuestreo,
)
from src.config import ALL_FEATURES, BETA_F2, DEFAULT_THRESHOLD, RANDOM_STATE, SCALE_FEATURES
from src.evaluacion import calcular_metricas_completas, probabilidad_positiva

ESTRATEGIAS_ORDEN = (
    "none",
    "class_weight",
    "rus_0.10",
    "rus_1.00",
    "smote_0.50",
    "smote_1.00",
    "smote_0.05_rus_1.00",
)

MICRO_SMOTE_ESTRATEGIAS = (
    "smote_0.005",
    "smote_0.010",
    "smote_0.025",
    "smote_0.050",
    "smote_0.100",
    "smote_0.250",
)

ETIQUETAS_ESTRATEGIA = {
    "none": "Baseline (sin balanceo)",
    "class_weight": "Class Weight / SPW",
    "rus_0.10": "RUS 0.10",
    "rus_1.00": "RUS 1.00",
    "smote_0.005": "Micro-SMOTE 0.005",
    "smote_0.010": "Micro-SMOTE 0.010",
    "smote_0.025": "Micro-SMOTE 0.025",
    "smote_0.050": "SMOTE 0.050",
    "smote_0.100": "SMOTE 0.100",
    "smote_0.250": "SMOTE 0.250",
    "smote_0.50": "SMOTE 0.50",
    "smote_1.00": "SMOTE 1.00",
    "smote_0.05_rus_1.00": "SMOTE 0.05 + RUS 1.00",
}


def etiqueta_estrategia(estrategia: str) -> str:
    """Devuelve etiqueta legible incluso para ratios SMOTE/RUS parametrizados."""
    return ETIQUETAS_ESTRATEGIA.get(estrategia, estrategia.replace("_", " ").upper())


class XGBAutoBalanced(xgb.XGBClassifier):
    """XGBClassifier que calcula scale_pos_weight internamente en cada fold de fit."""

    def fit(self, X, y, **kwargs):
        y_arr = np.asarray(y, dtype=int)
        n_pos = max(1, int((y_arr == 1).sum()))
        n_neg = int((y_arr == 0).sum())
        self.set_params(scale_pos_weight=float(n_neg / n_pos))
        return super().fit(X, y_arr, **kwargs)


class GBAutoBalanced(GradientBoostingClassifier):
    """GradientBoostingClassifier que calcula sample_weight balanceado dentro de fit."""

    def fit(self, X, y, **kwargs):
        y_arr = np.asarray(y, dtype=int)
        sw = compute_sample_weight("balanced", y_arr)
        return super().fit(X, y_arr, sample_weight=sw, **kwargs)


class KMeansDistanciaFeatures(BaseEstimator, TransformerMixin):
    """Agrega distancias euclídeas a centroides K-Means ajustados únicamente en entrenamiento."""

    def __init__(self, n_clusters: int = 3, random_state: int = RANDOM_STATE):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters,
            init="k-means++",
            n_init=10,
            random_state=self.random_state,
        )
        self.kmeans_.fit(X)
        return self

    def transform(self, X):
        dists = self.kmeans_.transform(X)
        return np.hstack([X, dists])

    def get_feature_names_out(self, input_features=None):
        base = np.asarray(input_features) if input_features is not None else np.array([])
        nuevas = np.array([f"kmeans_dist_{i}" for i in range(self.n_clusters)])
        return np.concatenate([base, nuevas]) if len(base) else nuevas


def crear_preprocesador(
    columnas: list[str] | tuple[str, ...] = ALL_FEATURES,
    escalar_todas: bool = False,
) -> ColumnTransformer:
    """Escala Time y Amount con RobustScalerCronometrado (o todas si escalar_todas=True)."""
    if escalar_todas:
        escalar = list(columnas)
    else:
        escalar = [c for c in SCALE_FEATURES if c in columnas]
    transformadores = [("robust", RobustScalerCronometrado(), escalar)] if escalar else []
    return ColumnTransformer(
        transformers=transformadores,
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def construir_clasificador(
    familia: str,
    estrategia: str,
    l1_ratio: float = 0.0,
    C: float = 1.0,
    random_state: int = RANDOM_STATE,
    hilos: int = -1,
) -> BaseEstimator:
    """Instancia el estimador base correspondiente a una de las 7 familias permitidas."""
    cw = "balanced" if estrategia == "class_weight" else None

    if familia == "LogisticRegression":
        return LogisticRegression(
            l1_ratio=l1_ratio,
            C=C,
            solver="liblinear",
            tol=1e-3,
            class_weight=cw,
            max_iter=400,
            random_state=random_state,
        )
    if familia == "KNeighborsClassifier":
        if estrategia == "class_weight":
            raise ValueError("KNeighborsClassifier no admite ponderación nativa de clases.")
        return KNeighborsClassifier(n_neighbors=5, weights="uniform", metric="minkowski", p=2, n_jobs=hilos)
    if familia == "BaggingClassifier":
        base = DecisionTreeClassifier(max_depth=10, class_weight=cw, random_state=random_state)
        return BaggingClassifier(
            estimator=base,
            n_estimators=20,
            max_samples=0.4,
            max_features=1.0,
            bootstrap=True,
            oob_score=False,
            random_state=random_state,
            n_jobs=hilos,
        )
    if familia == "RandomForestClassifier":
        return RandomForestClassifier(
            n_estimators=50,
            max_depth=12,
            min_samples_leaf=1,
            max_features="sqrt",
            bootstrap=True,
            oob_score=False,
            class_weight=cw,
            random_state=random_state,
            n_jobs=hilos,
        )
    if familia == "AdaBoostClassifier":
        base = DecisionTreeClassifier(max_depth=1, class_weight=cw, random_state=random_state)
        return AdaBoostClassifier(estimator=base, n_estimators=15, learning_rate=0.7, random_state=random_state)
    if familia == "GradientBoostingClassifier":
        cls = GBAutoBalanced if estrategia == "class_weight" else GradientBoostingClassifier
        return cls(
            n_estimators=35,
            learning_rate=0.1,
            max_depth=3,
            subsample=0.5,
            max_features="sqrt",
            random_state=random_state,
        )
    if familia == "XGBClassifier":
        cls = XGBAutoBalanced if estrategia == "class_weight" else xgb.XGBClassifier
        return cls(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            eval_metric="aucpr",
            n_jobs=hilos,
            random_state=random_state,
        )
    raise ValueError(f"Familia no soportada: {familia}")


def pasos_resampling(
    estrategia: str,
    random_state: int = RANDOM_STATE,
    k_neighbors: int = 5,
) -> list[tuple[str, Any]]:
    """Devuelve los pasos de remuestreo auditados para ImbPipeline."""
    if estrategia in ("none", "class_weight"):
        return []
    if estrategia == "smote_0.05_rus_1.00":
        return [
            ("res_smote", SMOTEAuditado(sampling_strategy=0.05, k_neighbors=k_neighbors, random_state=random_state)),
            ("res_rus", RandomUnderSamplerAuditado(sampling_strategy=1.00, random_state=random_state)),
        ]
    if estrategia.startswith("rus_"):
        ratio = float(estrategia.split("_", 1)[1])
        return [("res", RandomUnderSamplerAuditado(sampling_strategy=ratio, random_state=random_state))]
    if estrategia.startswith("smote_"):
        ratio = float(estrategia.split("_", 1)[1])
        return [("res", SMOTEAuditado(sampling_strategy=ratio, k_neighbors=k_neighbors, random_state=random_state))]
    raise ValueError(f"Estrategia de desbalanceo desconocida: {estrategia}")


def construir_pipeline(
    clf: BaseEstimator,
    estrategia: str = "none",
    k_features: int | None = None,
    extra_transformer: BaseEstimator | None = None,
    columnas_entrada: list[str] | tuple[str, ...] = ALL_FEATURES,
    random_state: int = RANDOM_STATE,
    escalar_todas: bool = False,
    k_neighbors: int = 5,
) -> ImbPipeline:
    """Ensambla el pipeline anti-leakage dentro de imblearn.pipeline.Pipeline."""
    pasos: list[tuple[str, Any]] = [("prep", crear_preprocesador(columnas_entrada, escalar_todas=escalar_todas))]
    if k_features is not None and k_features < len(columnas_entrada):
        pasos.append(("sel", SelectKBest(score_func=f_classif, k=k_features)))
    if extra_transformer is not None:
        pasos.append(("extra", clone(extra_transformer)))
    pasos.extend(pasos_resampling(estrategia, random_state=random_state, k_neighbors=k_neighbors))
    pasos.append(("clf", clone(clf)))
    return ImbPipeline(pasos)


def extraer_features_activas(pipe: ImbPipeline, columnas_entrada: list[str] | tuple[str, ...]) -> tuple[int, list[str]]:
    """Extrae la cantidad y nombres de predictores efectivamente utilizados en el clasificador."""
    if "prep" in pipe.named_steps:
        cols = np.asarray(pipe.named_steps["prep"].get_feature_names_out())
    else:
        cols = np.asarray(columnas_entrada)
    if "sel" in pipe.named_steps:
        cols = cols[pipe.named_steps["sel"].get_support()]
    if "extra" in pipe.named_steps:
        cols = np.concatenate([cols, pipe.named_steps["extra"].get_feature_names_out()])

    clf = pipe.named_steps["clf"]
    if isinstance(clf, LogisticRegression):
        activas = cols[np.abs(clf.coef_[0]) > 1e-8]
        return len(activas), list(activas)
    return len(cols), list(cols)


def evaluar_cv_completo(
    nombre_config: str,
    familia: str,
    estrategia: str,
    modo_features: str,
    clf: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    k_features: int | None = None,
    extra_transformer: BaseEstimator | None = None,
    umbral: float = DEFAULT_THRESHOLD,
    beta: int = BETA_F2,
    hilos_blas: int = 8,
    escalar_todas: bool = False,
    k_neighbors: int = 5,
) -> tuple[dict[str, Any], np.ndarray, pd.DataFrame]:
    """Ejecuta Stratified K-Fold completo devolviendo resumen, OOF y detalle por fold."""
    oof_probs = np.full(len(y_train), np.nan, dtype=float)
    visitas = np.zeros(len(y_train), dtype=int)
    filas_folds: list[dict[str, Any]] = []
    contador_cols: Counter[str] = Counter()
    n_feats_folds: list[int] = []

    for fold_num, (tr_idx, val_idx) in enumerate(folds, start=1):
        X_tr_f, y_tr_f = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_val_f, y_val_f = X_train.iloc[val_idx], y_train.iloc[val_idx]

        pipe = construir_pipeline(
            clf=clf,
            estrategia=estrategia,
            k_features=k_features,
            extra_transformer=extra_transformer,
            columnas_entrada=list(X_train.columns),
            escalar_todas=escalar_todas,
            k_neighbors=k_neighbors,
        )

        with threadpool_limits(limits=hilos_blas), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t0 = perf_counter()
            with medir_remuestreo() as registros:
                pipe.fit(X_tr_f, y_tr_f)
            fit_sec = perf_counter() - t0

            aud = consolidar_auditoria_fold(registros, len(y_tr_f), int(y_tr_f.sum()))

            t1 = perf_counter()
            p_tr = probabilidad_positiva(pipe, X_tr_f)
            tr_pred_sec = perf_counter() - t1

            t2 = perf_counter()
            p_val = probabilidad_positiva(pipe, X_val_f)
            val_pred_sec = perf_counter() - t2

        oof_probs[val_idx] = p_val
        visitas[val_idx] += 1

        m_tr = calcular_metricas_completas(y_tr_f, p_tr, umbral=umbral, beta=beta)
        m_val = calcular_metricas_completas(y_val_f, p_val, umbral=umbral, beta=beta)
        n_f, cols_f = extraer_features_activas(pipe, list(X_train.columns))
        n_feats_folds.append(n_f)
        contador_cols.update(cols_f)

        fila = {
            "fold": fold_num,
            "n_features": n_f,
            "fit_time_sec": fit_sec,
            "train_predict_sec": tr_pred_sec,
            "predict_time_sec": val_pred_sec,
            **{f"aud_{k}": v for k, v in aud.items()},
            **{f"train_{k}": v for k, v in m_tr.items()},
            **{f"val_{k}": v for k, v in m_val.items()},
        }
        filas_folds.append(fila)

    assert np.all(visitas == 1) and np.isfinite(oof_probs).all(), f"Fallo en cobertura OOF de {nombre_config}."

    df_folds = pd.DataFrame(filas_folds)
    m_oof = calcular_metricas_completas(y_train, oof_probs, umbral=umbral, beta=beta)
    n_splits = len(folds)
    consenso = [col for col, cnt in contador_cols.most_common() if cnt >= (n_splits // 2 + 1)]

    metricas_clave = (
        "pr_auc", "average_precision", "roc_auc", "accuracy",
        "precision", "recall", "f1_score", "f2_score", "mcc", "brier_score", "log_loss",
    )
    resumen: dict[str, Any] = {
        "Config": nombre_config,
        "Familia": familia,
        "Estrategia": estrategia,
        "Estrategia_label": etiqueta_estrategia(estrategia),
        "Modo_features": modo_features,
        "n_features_mean": float(np.mean(n_feats_folds)),
        "features_consenso": ",".join(consenso),
        "fit_time_sec": float(df_folds["fit_time_sec"].mean()),
        "predict_time_sec": float(df_folds["predict_time_sec"].mean()),
        "scaling_time_sec": float(df_folds["aud_scaling_time"].mean()),
        "sampling_time_sec": float(df_folds["aud_sampling_time"].mean()),
        "filas_ajuste_mean": float(df_folds["aud_filas_despues"].mean()),
        "legitimas_retenidas_mean": float(df_folds["aud_legitimas_despues"].mean()),
        "fraudes_reales_mean": float(df_folds["aud_fraudes_reales"].mean()),
        "fraudes_sinteticos_mean": float(df_folds["aud_fraudes_sinteticos"].mean()),
    }
    for m in metricas_clave:
        tr_mean = float(df_folds[f"train_{m}"].mean())
        val_mean = float(df_folds[f"val_{m}"].mean())
        val_std = float(df_folds[f"val_{m}"].std(ddof=1))
        resumen[f"train_{m}_mean"] = tr_mean
        resumen[f"val_{m}_mean"] = val_mean
        resumen[f"val_{m}_std"] = val_std
        resumen[f"val_{m}_se"] = val_std / np.sqrt(n_splits)
        resumen[f"{m}_gap"] = tr_mean - val_mean

    for k, v in m_oof.items():
        resumen[f"oof_{k}"] = v

    return resumen, oof_probs, df_folds
