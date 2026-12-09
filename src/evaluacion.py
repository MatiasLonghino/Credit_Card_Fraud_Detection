"""Métricas completas de clasificación desbalanceada, calibración, umbrales y gráficos."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
)

from src.config import BETA_F2, COLORS, DEFAULT_THRESHOLD

RECALL_OBJETIVOS = (0.75, 0.80, 0.85, 0.90, 0.95)
PRECISION_OBJETIVOS = (0.70, 0.80, 0.90, 0.95)


def probabilidad_positiva(modelo: Any, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Extrae la probabilidad de la clase fraudulenta (1) validando el orden de clases."""
    clases = np.asarray(modelo.classes_)
    if set(clases) != {0, 1}:
        raise ValueError(f"Clases inesperadas en estimador: {clases}.")
    idx_pos = int(np.flatnonzero(clases == 1).item())
    return np.asarray(modelo.predict_proba(X)[:, idx_pos], dtype=float)


def _dividir(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def calcular_metricas_completas(
    y_true: pd.Series | np.ndarray,
    prob: np.ndarray,
    umbral: float = DEFAULT_THRESHOLD,
    beta: int = BETA_F2,
    amounts: pd.Series | np.ndarray | None = None,
) -> dict[str, float | int]:
    """Calcula métricas de ranking, calibración, confusión, F1/F2, MCC e impacto en monto."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    if y.shape != p.shape or not np.isfinite(p).all():
        raise ValueError("Probabilidades inválidas o desalineadas respecto a y_true.")
    p_clip = np.clip(p, 0.0, 1.0)
    pred = (p_clip >= umbral).astype(int)

    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    precision = _dividir(tp, tp + fp)
    recall = _dividir(tp, tp + fn)
    especificidad = _dividir(tn, tn + fp)
    f1 = _dividir(2 * tp, 2 * tp + fp + fn)
    b2 = beta**2
    f2 = _dividir((1 + b2) * tp, (1 + b2) * tp + b2 * fn + fp)

    dos_clases = bool((tp + fn) and (tn + fp))
    if dos_clases:
        p_curva, r_curva, _ = precision_recall_curve(y, p_clip, pos_label=1)
        pr_auc = float(auc(r_curva, p_curva))
        ap = float(average_precision_score(y, p_clip))
        roc = float(roc_auc_score(y, p_clip))
        bal_acc = (recall + especificidad) / 2.0
    else:
        pr_auc = ap = roc = bal_acc = np.nan

    res: dict[str, float | int] = {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": _dividir(tp + tn, len(y)),
        "precision": precision,
        "recall": recall,
        "specificity": especificidad,
        "f1_score": f1,
        "f2_score": f2,
        "mcc": float(matthews_corrcoef(y, pred)) if len(np.unique(pred)) > 1 or dos_clases else 0.0,
        "balanced_accuracy": float(bal_acc),
        "pr_auc": pr_auc,
        "average_precision": ap,
        "roc_auc": roc,
        "brier_score": float(np.mean((p_clip - y) ** 2)),
        "log_loss": float(log_loss(y, p_clip, labels=[0, 1])),
    }

    if amounts is not None:
        amt = np.asarray(amounts, dtype=float)
        monto_total = float(amt[y == 1].sum())
        monto_tp = float(amt[(y == 1) & (pred == 1)].sum())
        monto_fn = float(amt[(y == 1) & (pred == 0)].sum())
        monto_fp = float(amt[(y == 0) & (pred == 1)].sum())
        res.update({
            "monto_total_fraude": monto_total,
            "monto_detectado_tp": monto_tp,
            "monto_perdido_fn": monto_fn,
            "monto_falsa_alarma_fp": monto_fp,
            "monto_recuperado_pct": 100.0 * monto_tp / monto_total if monto_total > 0 else 0.0,
        })
    return res


def puntos_operativos(y_true: pd.Series | np.ndarray, prob: np.ndarray) -> pd.DataFrame:
    """Evalúa todos los umbrales alcanzables (prob >= threshold) de forma vectorizada."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    orden = np.argsort(p, kind="stable")
    valores = np.unique(np.r_[0.0, 0.5, 1.0, p])
    idx = np.searchsorted(p[orden], valores, side="left")

    total_pos = int(y.sum())
    total_neg = len(y) - total_pos
    fraudes_antes = np.r_[0, np.cumsum(y[orden])][idx]
    tp = total_pos - fraudes_antes
    fp = len(y) - idx - tp
    fn = total_pos - tp
    tn = total_neg - fp

    def _coc(a, b):
        return np.divide(a, b, out=np.zeros(len(valores), dtype=float), where=b != 0)

    precision = _coc(tp, tp + fp)
    recall = _coc(tp, tp + fn)
    especificidad = _coc(tn, tn + fp)
    denom_mcc = np.sqrt((tp + fp).astype(float) * (tp + fn) * (tn + fp) * (tn + fn))

    return pd.DataFrame({
        "threshold": valores,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": _coc(tp + tn, len(y)),
        "precision": precision,
        "recall": recall,
        "specificity": especificidad,
        "f1": _coc(2 * tp, 2 * tp + fp + fn),
        "f2": _coc(5 * tp, 5 * tp + fp + 4 * fn),
        "mcc": _coc(tp * tn - fp * fn, denom_mcc),
    })


def equivalencias_operativas(
    y_true: pd.Series | np.ndarray,
    prob: np.ndarray,
    recalls: tuple[float, ...] = RECALL_OBJETIVOS,
    precisions: tuple[float, ...] = PRECISION_OBJETIVOS,
) -> pd.DataFrame:
    """Determina umbrales mínimos alcanzables para objetivos fijos de Recall o Precision."""
    puntos = puntos_operativos(y_true, prob)
    activos = puntos.loc[puntos["tp"].add(puntos["fp"]).gt(0)]
    filas: list[dict[str, Any]] = []

    for metrica, objetivos in (("recall", recalls), ("precision", precisions)):
        es_rec = metrica == "recall"
        criterios = ["fp", "tp", "threshold"] if es_rec else ["tp", "fp", "threshold"]
        orden = activos.sort_values(criterios, ascending=[es_rec, not es_rec, False])
        for obj in objetivos:
            viables = orden.loc[orden[metrica].ge(obj)]
            fila = viables.iloc[0].to_dict() if not viables.empty else {}
            filas.append({"criterio": metrica, "objetivo": obj, **fila})
    return pd.DataFrame(filas)


def optimizar_umbral_metrica(
    y_true: pd.Series | np.ndarray,
    prob: np.ndarray,
    beta: float = 1.0,
) -> tuple[float, float]:
    """Encuentra el umbral OOF en [0.005, 0.995] que maximiza F-beta."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    umbrales = np.linspace(0.005, 0.995, 199)
    b2 = beta**2
    scores = []
    for t in umbrales:
        pred = p >= t
        tp = int(np.sum((y == 1) & pred))
        fp = int(np.sum((y == 0) & pred))
        fn = int(np.sum((y == 1) & (~pred)))
        denom = (1 + b2) * tp + b2 * fn + fp
        scores.append(((1 + b2) * tp / denom) if denom > 0 else 0.0)
    mejor_idx = int(np.argmax(scores))
    return float(umbrales[mejor_idx]), float(scores[mejor_idx])


def curva_calibracion_cuantiles(
    y_true: pd.Series | np.ndarray,
    prob: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Agrupa probabilidades por cuantiles para evaluar calibración empírica."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    bordes = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
    bins = np.searchsorted(bordes[1:-1], p, side="right")
    return (
        pd.DataFrame({"bin": bins, "p": p, "y": y})
        .groupby("bin")
        .agg(prob_media=("p", "mean"), freq_observada=("y", "mean"), n=("p", "size"), fraudes=("y", "sum"))
        .reset_index()
    )


def figura_confusiones_oof(
    filas: list[dict[str, Any]] | pd.DataFrame,
    por_fila: int = 3,
    titulo: str = "Matrices de confusión (conteo absoluto y % por clase real)",
):
    """Dibuja una grilla de matrices de confusión anotadas con conteo y % por fila."""
    df = pd.DataFrame(filas)
    n = len(df)
    cols = min(por_fila, max(1, n))
    rows = int(np.ceil(n / cols))
    fig, ejes = plt.subplots(rows, cols, figsize=(4.3 * cols, 3.6 * rows), layout="constrained")
    ejes_flat = np.atleast_1d(ejes).ravel()
    fig.suptitle(titulo, fontsize=13)

    for ax, (_, fila) in zip(ejes_flat, df.iterrows()):
        tn = int(fila.get("oof_tn", fila.get("tn", 0)))
        fp = int(fila.get("oof_fp", fila.get("fp", 0)))
        fn = int(fila.get("oof_fn", fila.get("fn", 0)))
        tp = int(fila.get("oof_tp", fila.get("tp", 0)))
        mat = np.array([[tn, fp], [fn, tp]], dtype=int)
        pct = 100.0 * mat / np.maximum(mat.sum(axis=1, keepdims=True), 1)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(2):
            for j in range(2):
                color_txt = "white" if pct[i, j] > 55 else "#1a1a1a"
                ax.text(j, i, f"{mat[i, j]:,}\n({pct[i, j]:.1f} %)".replace(",", "."),
                        ha="center", va="center", color=color_txt, fontsize=9, fontweight="bold")
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["Real 0", "Real 1"])
        ax.grid(False)
        ax.set_title(str(fila.get("titulo", fila.get("Config", fila.get("algoritmo", "")))), fontsize=9.5)

    for ax in ejes_flat[n:]:
        ax.axis("off")
    return fig


def _dibujar_panel_cluster_con_reales(
    ax,
    proy: np.ndarray,
    asignacion: np.ndarray,
    y_real: np.ndarray,
    titulo: str,
) -> None:
    """Dibuja agrupamiento coloreado por clúster superponiendo legítimas y fraudes reales."""
    etiquetas_unicas = sorted(np.unique(asignacion))
    paleta_clusters = ["#0072B2", "#009E73", "#E69F00", "#56B4E9", "#332288", "#882255"]
    color_ruido = "#CC79A7"

    idx_color = 0
    for cl in etiquetas_unicas:
        mask_cl = asignacion == cl
        col = color_ruido if cl == -1 else paleta_clusters[idx_color % len(paleta_clusters)]
        if cl != -1:
            idx_color += 1

        n_cl = int(mask_cl.sum())
        n_fra_cl = int((y_real[mask_cl] == 1).sum())
        tasa = 100.0 * n_fra_cl / max(1, n_cl)
        nombre_cl = "Ruido (-1)" if cl == -1 else f"Clúster {cl}"
        etiqueta_legend = f"{nombre_cl}: {n_cl:,} ({n_fra_cl} fraudes · {tasa:.1f}%)"

        m_leg = mask_cl & (y_real == 0)
        m_fra = mask_cl & (y_real == 1)
        if m_leg.any():
            ax.scatter(
                proy[m_leg, 0], proy[m_leg, 1],
                s=11, alpha=0.28, color=col, marker="o", edgecolors="none", zorder=2,
                label=etiqueta_legend,
            )
        else:
            ax.scatter([], [], s=24, color=col, marker="o", label=etiqueta_legend)

        if m_fra.any():
            ax.scatter(
                proy[m_fra, 0], proy[m_fra, 1],
                s=44, alpha=0.92, facecolor=col, edgecolor="black", linewidth=0.75,
                marker="D", zorder=5,
            )

    ax.scatter([], [], s=18, color="#555555", alpha=0.45, marker="o", label="Legítima real (0)")
    ax.scatter([], [], s=42, facecolor="white", edgecolor="black", linewidth=0.9, marker="D", label="Fraude real (1)")
    ax.set_title(titulo, fontsize=9.5)
    ax.legend(fontsize=6.6, loc="best", framealpha=0.9)


def graficar_proyeccion_clusters_con_reales(
    proyecciones: list[tuple[np.ndarray, str]],
    modelos_cluster: list[tuple[str, np.ndarray]],
    y_real: np.ndarray,
):
    """Grilla 2D para K-Means, K-Medoids y DBSCAN con transacciones reales y fraudes superpuestos."""
    n_filas = len(proyecciones)
    n_cols = len(modelos_cluster) + 1
    fig, ejes = plt.subplots(n_filas, n_cols, figsize=(4.8 * n_cols, 4.6 * n_filas), layout="constrained")
    ejes_mat = np.atleast_2d(ejes)

    for fila_idx, (proy, nombre_proy) in enumerate(proyecciones):
        for col_idx, (nombre_alg, labels_cl) in enumerate(modelos_cluster):
            _dibujar_panel_cluster_con_reales(
                ejes_mat[fila_idx, col_idx],
                proy=proy,
                asignacion=labels_cl,
                y_real=y_real,
                titulo=f"{nombre_proy} · {nombre_alg}",
            )

        ax_ref = ejes_mat[fila_idx, -1]
        m0 = y_real == 0
        m1 = y_real == 1
        ax_ref.scatter(proy[m0, 0], proy[m0, 1], s=11, alpha=0.25, color="#0072B2", marker="o", label=f"0 · Legítima ({int(m0.sum()):,})")
        ax_ref.scatter(proy[m1, 0], proy[m1, 1], s=36, alpha=0.9, facecolor="#D55E00", edgecolor="black", linewidth=0.6, marker="D", zorder=5, label=f"1 · Fraude ({int(m1.sum()):,})")
        ax_ref.set_title(f"{nombre_proy} · Etiqueta real (Class)", fontsize=9.5)
        ax_ref.legend(fontsize=7.5, loc="best", framealpha=0.9)

    return fig


def graficar_clustering_vs_clasificacion_2d(
    proy: np.ndarray,
    nombre_proy: str,
    clusters_km: np.ndarray,
    clusters_db: np.ndarray,
    preds_clf: np.ndarray,
    y_real: np.ndarray,
    nombre_clf: str,
):
    """Contrasta en 2D agrupamiento no supervisado frente a separación supervisada (TP/FP/FN/TN)."""
    fig, ejes = plt.subplots(1, 3, figsize=(16.5, 5.0), layout="constrained")
    _dibujar_panel_cluster_con_reales(ejes[0], proy, clusters_km, y_real, f"{nombre_proy} · K-Means (no supervisado)")
    _dibujar_panel_cluster_con_reales(ejes[1], proy, clusters_db, y_real, f"{nombre_proy} · DBSCAN (ruido -1)")

    ax = ejes[2]
    grupos = [
        ("TN · Legítima correcta", (y_real == 0) & (preds_clf == 0), "#0072B2", "o", 11, 0.22, "none", 2),
        ("FP · Falsa alerta", (y_real == 0) & (preds_clf == 1), "#E69F00", "^", 42, 0.88, "black", 4),
        ("FN · Fraude omitido", (y_real == 1) & (preds_clf == 0), "#CC79A7", "X", 54, 0.95, "black", 5),
        ("TP · Fraude detectado", (y_real == 1) & (preds_clf == 1), "#009E73", "D", 44, 0.92, "black", 6),
    ]
    for label, mask, col, mk, sz, alp, ec, zo in grupos:
        if mask.any():
            ax.scatter(
                proy[mask, 0], proy[mask, 1],
                s=sz, alpha=alp, facecolor=col, edgecolor=ec,
                linewidth=0.7 if ec != "none" else 0.0, marker=mk, zorder=zo,
                label=f"{label} ({int(mask.sum()):,})",
            )
    ax.set_title(f"{nombre_proy} · {nombre_clf} (OOF)", fontsize=9.5)
    ax.legend(fontsize=7.3, loc="best", framealpha=0.9)
    return fig


def calcular_curvas_aprendizaje(
    construir_fn,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    fracciones: tuple[float, ...] = (0.15, 0.45, 0.75, 1.0),
    random_state: int = 42,
    folds_100: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Calcula curvas de aprendizaje estratificadas por fold reutilizando 100 % si se provee."""
    from sklearn.base import clone
    from src.auditoria_resampling import consolidar_auditoria_fold, medir_remuestreo

    filas: list[dict[str, Any]] = []
    y_arr = y_train.to_numpy()
    folds_100_idx = folds_100.set_index("fold") if folds_100 is not None else None
    for fold_num, (tr_idx, val_idx) in enumerate(folds, start=1):
        rng = np.random.default_rng([random_state, fold_num])
        clases_idx = [rng.permutation(tr_idx[y_arr[tr_idx] == c]) for c in (0, 1)]
        X_val, y_val = X_train.iloc[val_idx], y_train.iloc[val_idx]

        for frac in fracciones:
            if frac == 1.0 and folds_100_idx is not None and fold_num in folds_100_idx.index:
                f_row = folds_100_idx.loc[fold_num]
                filas.append({
                    "fold": fold_num,
                    "fraccion": 1.0,
                    "filas_reales": len(tr_idx),
                    "filas_efectivas": int(f_row["aud_filas_despues"]),
                    "train_pr_auc": float(f_row["train_pr_auc"]),
                    "val_pr_auc": float(f_row["val_pr_auc"]),
                    "train_ap": float(f_row["train_average_precision"]),
                    "val_ap": float(f_row["val_average_precision"]),
                    "train_f2": float(f_row["train_f2_score"]),
                    "val_f2": float(f_row["val_f2_score"]),
                })
                continue

            sub_idx = np.sort(np.concatenate([c[: max(1, round(len(c) * frac))] for c in clases_idx]))
            X_sub, y_sub = X_train.iloc[sub_idx], y_train.iloc[sub_idx]
            pipe = clone(construir_fn(y_sub))
            with medir_remuestreo() as registros:
                pipe.fit(X_sub, y_sub)
            aud = consolidar_auditoria_fold(registros, len(y_sub), int(y_sub.sum()))
            p_tr = probabilidad_positiva(pipe, X_sub)
            p_val = probabilidad_positiva(pipe, X_val)
            m_tr = calcular_metricas_completas(y_sub, p_tr)
            m_val = calcular_metricas_completas(y_val, p_val)
            filas.append({
                "fold": fold_num,
                "fraccion": frac,
                "filas_reales": len(X_sub),
                "filas_efectivas": aud["filas_despues"],
                "train_pr_auc": m_tr["pr_auc"],
                "val_pr_auc": m_val["pr_auc"],
                "train_ap": m_tr["average_precision"],
                "val_ap": m_val["average_precision"],
                "train_f2": m_tr["f2_score"],
                "val_f2": m_val["f2_score"],
            })
    return pd.DataFrame(filas)


def tabla_umbrales_bancarios(
    y_true: pd.Series | np.ndarray,
    prob: np.ndarray,
    amounts: pd.Series | np.ndarray | None = None,
    tau_f2: float | None = None,
    tau_f1: float | None = None,
    recall_targets: tuple[float, ...] = (0.80, 0.85, 0.90),
    y_ref_umbrales: pd.Series | np.ndarray | None = None,
    prob_ref_umbrales: np.ndarray | None = None,
) -> pd.DataFrame:
    """Construye la matriz de decisión bancaria comparando umbrales estándar, F2, F1 y Recall SLA.

    Si se pasan y_ref_umbrales/prob_ref_umbrales (por ejemplo OOF de entrenamiento), los
    umbrales para los objetivos de Recall SLA se calibran sin fuga y se evalúan sobre y_true/prob.
    """
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(prob, dtype=float)
    n_legit = max(1, int((y_arr == 0).sum()))

    y_ref = y_arr if y_ref_umbrales is None else np.asarray(y_ref_umbrales, dtype=int)
    p_ref = p_arr if prob_ref_umbrales is None else np.asarray(prob_ref_umbrales, dtype=float)

    if tau_f2 is None:
        tau_f2, _ = optimizar_umbral_metrica(y_ref, p_ref, beta=2.0)
    if tau_f1 is None:
        tau_f1, _ = optimizar_umbral_metrica(y_ref, p_ref, beta=1.0)

    eq_ref = equivalencias_operativas(y_ref, p_ref, recalls=recall_targets, precisions=())
    politicas: list[tuple[str, float]] = [
        ("TH-01 · Estándar (0,50)", 0.50),
        ("TH-02 · Primario Banco (τ*F2)", float(tau_f2)),
        ("TH-03 · Equilibrado (τ*F1)", float(tau_f1)),
    ]
    for idx_r, rec_obj in enumerate(recall_targets, start=4):
        fila_eq = eq_ref[(eq_ref["criterio"] == "recall") & (eq_ref["objetivo"] == rec_obj)]
        if not fila_eq.empty and np.isfinite(fila_eq.iloc[0].get("threshold", np.nan)):
            politicas.append((f"TH-0{idx_r} · Step-Up Recall ≥ {int(round(rec_obj * 100))} %", float(fila_eq.iloc[0]["threshold"])))

    filas: list[dict[str, Any]] = []
    tp_base = fp_base = None
    for nombre, tau in politicas:
        m = calcular_metricas_completas(y_arr, p_arr, umbral=tau, beta=BETA_F2, amounts=amounts)
        tp = int(m["tp"])
        fp = int(m["fp"])
        if tp_base is None:
            tp_base, fp_base = tp, fp
            delta_fp_por_tp = np.nan
        else:
            d_tp = tp - tp_base
            d_fp = fp - fp_base
            delta_fp_por_tp = float(d_fp / d_tp) if d_tp > 0 else np.nan
        fila = {
            "Politica": nombre,
            "Umbral": round(tau, 4),
            "TP": tp,
            "FP": fp,
            "FN": int(m["fn"]),
            "Recall": float(m["recall"]),
            "Precision": float(m["precision"]),
            "F1": float(m["f1_score"]),
            "F2": float(m["f2_score"]),
            "Alertas_1k_legit": 1000.0 * fp / n_legit,
            "Delta_FP_por_TP": delta_fp_por_tp,
        }
        if amounts is not None:
            fila["Monto_TP"] = float(m["monto_detectado_tp"])
            fila["Monto_FN"] = float(m["monto_perdido_fn"])
            fila["Recuperacion_pct"] = float(m["monto_recuperado_pct"])
        filas.append(fila)
    return pd.DataFrame(filas)


def bootstrap_metricas_test(
    y_true: pd.Series | np.ndarray,
    prob: np.ndarray,
    umbral: float,
    amounts: pd.Series | np.ndarray | None = None,
    n_boot: int = 2000,
    random_state: int = 42,
) -> dict[str, tuple[float, float, float]]:
    """Calcula media e IC 95 % por bootstrap estratificado (preserva prevalencia de fraudes)."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(prob, dtype=float)
    amt_arr = None if amounts is None else np.asarray(amounts, dtype=float)

    idx_pos = np.flatnonzero(y_arr == 1)
    idx_neg = np.flatnonzero(y_arr == 0)
    rng = np.random.default_rng(random_state)

    metricas_acum: dict[str, list[float]] = {
        "average_precision": [],
        "pr_auc": [],
        "roc_auc": [],
        "f2_score": [],
        "f1_score": [],
        "recall": [],
        "precision": [],
    }
    if amt_arr is not None:
        metricas_acum["monto_recuperado_pct"] = []

    for _ in range(n_boot):
        s_pos = rng.choice(idx_pos, size=len(idx_pos), replace=True)
        s_neg = rng.choice(idx_neg, size=len(idx_neg), replace=True)
        idx = np.concatenate([s_neg, s_pos])
        yb = y_arr[idx]
        pb = np.clip(p_arr[idx], 0.0, 1.0)
        pred = (pb >= umbral).astype(int)

        tp = int(np.sum((yb == 1) & (pred == 1)))
        fp = int(np.sum((yb == 0) & (pred == 1)))
        fn = int(np.sum((yb == 1) & (pred == 0)))
        prec = _dividir(tp, tp + fp)
        rec = _dividir(tp, tp + fn)
        f1 = _dividir(2 * tp, 2 * tp + fp + fn)
        f2 = _dividir(5 * tp, 5 * tp + fp + 4 * fn)

        p_c, r_c, _ = precision_recall_curve(yb, pb, pos_label=1)
        metricas_acum["pr_auc"].append(float(auc(r_c, p_c)))
        metricas_acum["average_precision"].append(float(average_precision_score(yb, pb)))
        metricas_acum["roc_auc"].append(float(roc_auc_score(yb, pb)))
        metricas_acum["f2_score"].append(f2)
        metricas_acum["f1_score"].append(f1)
        metricas_acum["recall"].append(rec)
        metricas_acum["precision"].append(prec)

        if amt_arr is not None:
            amtb = amt_arr[idx]
            mt = float(amtb[yb == 1].sum())
            mtp = float(amtb[(yb == 1) & (pred == 1)].sum())
            metricas_acum["monto_recuperado_pct"].append(100.0 * mtp / mt if mt > 0 else 0.0)

    resumen: dict[str, tuple[float, float, float]] = {}
    for k, vals in metricas_acum.items():
        arr = np.asarray(vals, dtype=float)
        resumen[k] = (
            float(np.mean(arr)),
            float(np.quantile(arr, 0.025)),
            float(np.quantile(arr, 0.975)),
        )
    return resumen


def analizar_errores_test(
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    prob: np.ndarray,
    umbral: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Desglosa TP/FP/FN/TN por tramos de importe y estadísticos de probabilidad."""
    y_arr = np.asarray(y_test, dtype=int)
    p_arr = np.asarray(prob, dtype=float)
    pred = (p_arr >= umbral).astype(int)
    amt = X_test["Amount"].to_numpy(dtype=float)

    tramos = pd.cut(
        amt,
        bins=[-0.01, 10.0, 100.0, 500.0, float("inf")],
        labels=["<$10", "$10–$100", "$100–$500", ">$500"],
    )
    df_tmp = pd.DataFrame({
        "Tramo": tramos,
        "y": y_arr,
        "pred": pred,
        "prob": p_arr,
        "amount": amt,
    })

    filas_tramo: list[dict[str, Any]] = []
    for tramo, g in df_tmp.groupby("Tramo", observed=False):
        n_fra = int((g["y"] == 1).sum())
        tp = int(((g["y"] == 1) & (g["pred"] == 1)).sum())
        fn = int(((g["y"] == 1) & (g["pred"] == 0)).sum())
        fp = int(((g["y"] == 0) & (g["pred"] == 1)).sum())
        filas_tramo.append({
            "Tramo_Amount": str(tramo),
            "Total_tx": len(g),
            "Fraudes_reales": n_fra,
            "TP": tp,
            "FN": fn,
            "FP": fp,
            "Recall_tramo": _dividir(tp, n_fra),
            "Monto_TP": float(g.loc[(g["y"] == 1) & (g["pred"] == 1), "amount"].sum()),
            "Monto_FN": float(g.loc[(g["y"] == 1) & (g["pred"] == 0), "amount"].sum()),
        })

    categoria = np.select(
        [
            (y_arr == 1) & (pred == 1),
            (y_arr == 0) & (pred == 1),
            (y_arr == 1) & (pred == 0),
            (y_arr == 0) & (pred == 0),
        ],
        ["TP · Fraude detectado", "FP · Falsa alerta", "FN · Fraude omitido", "TN · Legítima correcta"],
        default="Otros",
    )
    df_tmp["Categoria"] = categoria
    df_scores = (
        df_tmp.groupby("Categoria", observed=False)
        .agg(
            N=("prob", "size"),
            Prob_min=("prob", "min"),
            Prob_mediana=("prob", "median"),
            Prob_p75=("prob", lambda s: float(np.quantile(s, 0.75))),
            Prob_max=("prob", "max"),
            Amount_mediana=("amount", "median"),
            Amount_total=("amount", "sum"),
        )
        .reset_index()
    )
    return pd.DataFrame(filas_tramo), df_scores
