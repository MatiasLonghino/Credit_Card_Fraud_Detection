"""Comparación y registro jerárquico del SET 6."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display
from mlflow.entities import Metric, Param
from sklearn.metrics import precision_recall_curve

from diagnostico_balanceo import _igualar, puntos_operativos
from early_stopping_xgboost import MAX_RONDAS, PACIENCIA, PARENT, TAGS, ejecutar, resumir_cv, verificar_identificadores
from experimentos import figura_confusiones_oof
from optuna_registro import _descargar, _leer_cv, publicar_archivos
from optuna_xgboost import bloquear, huella
from overfitting_xgboost import TRIAL
from registro_mlflow import _escribir_json, _leer_json, _tabla_oof


GRUPO_PARENT, GRUPO_HIJO = "set6", "resultados"
COLORES = {"EXP-61": "#386fa4", "EXP-62": "#d67c22", "EXP-63": "#26906e"}
METRICAS_PAREADAS = ["train_pr_auc", "val_pr_auc", "pr_auc_gap", "val_f2_score", "val_mcc", "val_log_loss", "val_brier_score"]


def _arboles(decisiones, exp):
    sub = decisiones.loc[decisiones["experimento"].eq(exp)]
    n = sub["arboles"]
    return {"paciencia": PACIENCIA[exp], "arboles_media": n.mean(), "arboles_std": n.std(ddof=1),
            "arboles_mediana": n.median(), "arboles_min": n.min(), "arboles_max": n.max(),
            "folds_early_stopping": int(sub["fin"].eq("early_stopping").sum()),
            "folds_limite_800": int(sub["fin"].eq("limite_800").sum())}


def operativos_oof(probabilidades, y):
    operaciones = []
    for exp, p in probabilidades.items():
        puntos = puntos_operativos(y, p)
        for clave, metas in (("recall", (.8, .9, .95)), ("precision", (.8, .9))):
            operaciones.extend({"experimento": exp, **r} for r in _igualar(puntos, clave, metas))
    operativos = pd.DataFrame(operaciones)
    operativos["punto"] = operativos["criterio"] + operativos["objetivo"].mul(100).astype(int).astype(str)
    operativos["recuento"] = operativos["fp"].where(operativos["criterio"].eq("recall"), operativos["tp"])
    return operativos


def comparar(datos, referencia, contexto):
    historial, decisiones, audit, folds, prob = datos
    probabilidades = {TRIAL: referencia["oof"], **prob}
    comparacion = [{**referencia["metricas"], "experimento": TRIAL, "paciencia": 0, "arboles_media": 500,
                   "arboles_std": 0, "arboles_mediana": 500, "arboles_min": 500, "arboles_max": 500,
                   "folds_early_stopping": 0, "folds_limite_800": 0}]
    for exp in PACIENCIA:
        comparacion.append({"experimento": exp, **resumir_cv(folds[exp], prob[exp], contexto), **_arboles(decisiones, exp)})
    tabla = pd.DataFrame(comparacion).set_index("experimento")
    assert (tabla["oof_tn"] + tabla["oof_fp"]).eq(227451).all()
    assert (tabla["oof_tp"] + tabla["oof_fn"]).eq(394).all()
    tabla["reduccion_gap"] = tabla.loc[TRIAL, "pr_auc_gap"] - tabla["pr_auc_gap"]
    tabla["reduccion_relativa_gap"] = tabla["reduccion_gap"] / tabla.loc[TRIAL, "pr_auc_gap"]
    operativos = operativos_oof(probabilidades, contexto["y"])
    tabla = tabla.join(operativos.pivot(index="experimento", columns="punto", values="recuento"), validate="one_to_one")
    base = referencia["folds"]
    base = base.assign(pr_auc_gap=base["train_pr_auc"] - base["val_pr_auc"])[METRICAS_PAREADAS]
    pares, medias = {}, []
    for exp, df in folds.items():
        df = df.set_index("fold")
        df = df.assign(pr_auc_gap=df["train_pr_auc"] - df["val_pr_auc"])
        delta = df[METRICAS_PAREADAS] - base
        pares[exp] = delta
        mejor = delta["val_pr_auc"].idxmax()
        reducen = delta["pr_auc_gap"].lt(0)
        mejora_prob = delta["val_log_loss"].lt(0) & delta["val_brier_score"].lt(0)
        resumen = {"experimento": exp, "fold_mas_favorable": int(mejor), "folds_gap_menor": int(reducen.sum()),
                   "folds_pr_mayor": int(delta["val_pr_auc"].gt(0).sum()),
                   "folds_gap_y_prob_mejoran": int((reducen & mejora_prob).sum())}
        resumen.update(delta.mean().add_prefix("delta_").to_dict())
        resumen.update(delta.drop(mejor).mean().add_prefix("sin_fold_favorable_").to_dict())
        medias.append(resumen)
    return tabla, probabilidades, operativos, pd.concat(pares, names=["experimento", "fold"]), pd.DataFrame(medias).set_index("experimento")


MATRICES = (
    ("Early Stopping y rendimiento predictivo", {
        "paciencia": "Paciencia", "arboles_media": "Árboles promedio", "arboles_std": "Desvío de árboles",
        "val_pr_auc_mean": "PR-AUC media", "oof_pr_auc": "PR-AUC OOF", "val_average_precision_mean": "Average Precision media",
        "oof_roc_auc": "ROC-AUC OOF", "oof_f2_score": "F2 OOF", "oof_mcc": "MCC OOF",
        "oof_balanced_accuracy": "Balanced Accuracy OOF",
    }, ()),
    ("Generalización y estabilidad", {
        "train_pr_auc_mean": "Train PR-AUC", "val_pr_auc_mean": "Validación PR-AUC", "pr_auc_gap": "Brecha PR-AUC",
        "val_pr_auc_std": "Desvío PR-AUC", "train_f2_score_mean": "Train F2", "val_f2_score_mean": "Validación F2",
        "f2_score_gap": "Brecha F2", "val_f2_score_std": "Desvío F2",
        "reduccion_gap": "Reducción absoluta de la brecha", "reduccion_relativa_gap": "Reducción relativa de la brecha",
    }, ("pr_auc_gap", "val_pr_auc_std", "f2_score_gap", "val_f2_score_std")),
    ("Detección de fraudes · OOF", {
        "oof_precision": "Precision", "oof_recall": "Recall", "oof_specificity": "Specificity",
        "oof_tp": "TP", "oof_tn": "TN", "oof_fp": "FP", "oof_fn": "FN",
        "recall80": "FP a Recall ≥ 80 %", "recall90": "FP a Recall ≥ 90 %", "recall95": "FP a Recall ≥ 95 %",
        "precision80": "TP a Precision ≥ 80 %", "precision90": "TP a Precision ≥ 90 %",
    }, ("oof_fp", "oof_fn", "recall80", "recall90", "recall95")),
    ("Calidad de probabilidades", {
        "train_log_loss_mean": "Train Log Loss", "val_log_loss_mean": "Validación Log Loss", "oof_log_loss": "Log Loss OOF",
        "train_brier_score_mean": "Train Brier", "val_brier_score_mean": "Validación Brier", "oof_brier_score": "Brier OOF",
        "oof_probabilidad_media": "Probabilidad media OOF", "oof_sesgo_medio": "Diferencia vs. prevalencia",
    }, ("val_log_loss_mean", "oof_log_loss", "val_brier_score_mean", "oof_brier_score", "oof_sesgo_medio")),
)


def mostrar_matrices(tabla, matrices=MATRICES):
    for titulo, columnas, minimizar in matrices:
        original = tabla[list(columnas)].T
        contenido = original.map(lambda x: "—" if pd.isna(x) else f"{x:.6f}")
        colores = pd.DataFrame("", index=original.index, columns=original.columns)
        for k in original.index:
            fila = original.loc[k]
            if k in {"arboles_media", "arboles_std"}:
                contenido.loc[k] = fila.map(lambda x: f"{x:.2f}")
                continue
            if k == "paciencia":
                contenido.loc[k] = fila.map(lambda x: f"{x:.0f}" if x else "Desactivado")
                continue
            if k in {"max_depth", "profundidad_maxima_entre_folds"}:
                contenido.loc[k] = fila.map(lambda x: "—" if pd.isna(x) else f"{x:.0f}")
                continue
            if k == "subsample":
                contenido.loc[k] = fila.map(lambda x: f"{x:.6f}")
                continue
            if k in {"oof_fp", "oof_tp", "oof_fn", "oof_tn"}:
                denominador = 394 if k in {"oof_fn", "oof_tp"} else 227451
                contenido.loc[k] = fila.map(lambda x: f"{x:,.0f} ({x / denominador:.2%})")
            if k in {"recall80", "recall90", "recall95", "precision80", "precision90"}:
                contenido.loc[k] = fila.map(lambda x: "—" if pd.isna(x) else f"{x:,.0f}")
            if k == "reduccion_relativa_gap":
                contenido.loc[k] = fila.map(lambda x: f"{x:.2%}")
            if k in {"oof_probabilidad_media", "train_brier_score_mean", "train_log_loss_mean"}:
                continue
            valores = fila.abs() if k == "oof_sesgo_medio" else fila
            colores.loc[k, valores.eq(valores.min() if k in minimizar else valores.max())] = (
                "background-color: #dcefdc; color: #153317; font-weight: 600"
            )
        display(contenido.rename(index=columnas).style.apply(
            lambda _: colores.rename(index=columnas), axis=None,
        ).set_caption(titulo))


def figuras_monitorizacion(historial, decisiones):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained", sharex=True)
    for ax, (fold, datos) in zip(axes.flat, historial.groupby("fold")):
        ax.plot(datos["ronda"], datos["pr_auc_monitor"], color="#5a6773", lw=1.1)
        for exp, d in decisiones.loc[decisiones["fold"].eq(fold)].set_index("experimento").iterrows():
            color = COLORES[exp]
            ax.scatter(d["arboles"], d["best_score"], color=color, facecolors="none", marker="o", s=42, zorder=3)
            ax.axvline(d["rondas_ejecutadas"], color=color, ls="--", lw=.9, label=f"P{d['paciencia']} · fin")
        ax.axvline(500, ls=":", color="black", lw=.9, label="500 históricos")
        ax.axvline(MAX_RONDAS, ls=":", color="gray", lw=.9, label="Límite 800")
        ax.set(title=f"Fold {fold}", xlabel="Ronda", ylabel="PR-AUC interna", xlim=(0, 810))
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
    fig.suptitle("Monitorización por fold · círculos en la mejor iteración")
    return fig


def figuras_arboles(decisiones):
    fig, (folds, distribucion) = plt.subplots(1, 2, figsize=(10.4, 3.8), layout="constrained")
    listas = []
    for exp in PACIENCIA:
        d = decisiones.loc[decisiones["experimento"].eq(exp)]
        folds.plot(d["fold"], d["arboles"], marker="o", label=exp, color=COLORES[exp])
        listas.append(d["arboles"].to_numpy())
    distribucion.boxplot(listas, tick_labels=list(PACIENCIA))
    for ax in (folds, distribucion):
        ax.axhline(500, ls=":", color="gray")
        ax.set_ylabel("Árboles seleccionados")
    folds.set(title="Selección por fold", xticks=range(1, 6), xlabel="Fold externo")
    folds.legend(fontsize=8)
    distribucion.set_title("Distribución entre folds")
    return fig


def figuras_comparacion(tabla, probabilidades, y):
    fig, (rend, gap) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    x = np.arange(len(tabla))
    rend.bar(x-.18, tabla["train_pr_auc_mean"], .36, label="Train", color="#386fa4")
    rend.bar(x+.18, tabla["val_pr_auc_mean"], .36, yerr=tabla["val_pr_auc_std"], label="Validación ± 1 desvío", color="#d67c22")
    rend.set(title="Generalización", xticks=x, xticklabels=tabla.index, ylabel="PR-AUC", ylim=(0, 1.1))
    rend.legend(fontsize=8)
    gap.bar(x, tabla["pr_auc_gap"], color="#6b82a0")
    gap.set(title="Brecha Train − validación", xticks=x, xticklabels=tabla.index, ylabel="PR-AUC")
    yield "generalizacion", fig
    fig, ax = plt.subplots(figsize=(7.5, 4.1), layout="constrained")
    for i, (exp, fila) in enumerate(tabla.iterrows()):
        ax.scatter(fila["pr_auc_gap"], fila["val_pr_auc_mean"], color=COLORES.get(exp, "#333"))
        ax.annotate(exp, (fila["pr_auc_gap"], fila["val_pr_auc_mean"]), xytext=(7, (i-1)*8),
                    textcoords="offset points")
    ax.margins(x=.19, y=.24)
    ax.set(title="Discriminación frente a brecha", xlabel="Brecha PR-AUC", ylabel="PR-AUC media de validación")
    yield "discriminacion_brecha", fig
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 3.5), layout="constrained")
    for ax, metrica, titulo in zip(axes, ("oof_log_loss", "oof_brier_score"), ("Log Loss OOF", "Brier OOF"), strict=True):
        ax.bar(tabla.index, tabla[metrica], color=[COLORES.get(e, "#666") for e in tabla.index])
        ax.set_title(titulo)
    yield "probabilidades", fig
    fig, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
    for exp, p in probabilidades.items():
        precision, recall, _ = precision_recall_curve(y, p, drop_intermediate=True)
        ax.plot(recall, precision, label=exp, color=COLORES.get(exp, "#333"))
    ax.axhline(y.mean(), ls=":", color="gray", label="Prevalencia")
    ax.set(title="Precision–Recall OOF", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(fontsize=8)
    yield "precision_recall_oof", fig
    yield "confusiones_oof", figura_confusiones_oof(tabla.rename_axis("algoritmo").reset_index(), por_fila=4)


def mostrar_generalizacion(operativos, pares, medias):
    for titulo, tabla in (("Puntos operativos efectivos", operativos[["experimento", "criterio", "objetivo", "threshold",
                                                                    "precision", "recall", "tp", "fp"]]),
                          ("Deltas por fold y medias pareadas", pares), ("Resumen pareado y sensibilidad al mejor fold", medias)):
        display(HTML(f"<details><summary>{titulo}</summary>"
                     + tabla.to_html(float_format=lambda v: f"{v:.7g}") + "</details>"))


def concluir(tabla, decisiones, medias, particiones, auditoria):
    ref = tabla.loc[TRIAL]
    variantes = tabla.loc[list(PACIENCIA)]
    delta_pr = variantes["val_pr_auc_mean"] - ref["val_pr_auc_mean"]
    brecha_menor = variantes["reduccion_gap"].gt(0)
    mejores_prob = variantes["oof_log_loss"].lt(ref["oof_log_loss"]) & variantes["oof_brier_score"].lt(ref["oof_brier_score"])
    primarias = brecha_menor & delta_pr.ge(0)
    secundarias = (brecha_menor & delta_pr.ge(-.001) & mejores_prob
                   & medias["folds_gap_menor"].ge(3) & variantes["val_pr_auc_std"].le(ref["val_pr_auc_std"]))
    elegibles = variantes.loc[primarias if primarias.any() else secundarias]
    elegido = (elegibles.sort_values(["val_pr_auc_mean", "oof_pr_auc", "reduccion_gap"], ascending=False).index[0]
               if len(elegibles) else TRIAL)
    lider = delta_pr.idxmax()
    nueva = variantes.loc[lider]
    fraudes = particiones.loc[particiones["particion"].eq("monitor"), "fraudes"]
    reducciones = ", ".join(f"{exp} {r.reduccion_relativa_gap:.2%}" for exp, r in variantes.iterrows())
    partes = [
        f"**Generalización.** Frente a Trial_035, las reducciones relativas de brecha fueron {reducciones}. "
        f"{lider} obtuvo la mayor PR-AUC media entre las configuraciones de Early Stopping "
        f"({nueva['val_pr_auc_mean']:.6f} frente a {ref['val_pr_auc_mean']:.6f}, Δ {delta_pr[lider]:+.6f}). "
        f"Su brecha fue {nueva['pr_auc_gap']:.6f} y su PR-AUC OOF fue {nueva['oof_pr_auc']:.6f}.",
    ]
    for exp, fila in variantes.iterrows():
        d = decisiones.loc[decisiones["experimento"].eq(exp)].sort_values("fold")
        cuenta = " / ".join(str(int(n)) for n in d["arboles"])
        par = medias.loc[exp]
        fp = ", ".join(f"{fila[k] - ref[k]:+,.0f}" for k in ("recall80", "recall90", "recall95"))
        partes.append(
            f"- **{exp} (P{PACIENCIA[exp]})** · árboles por fold {cuenta}, media {fila['arboles_media']:.1f} "
            f"y desvío {fila['arboles_std']:.1f}. Hubo {int(fila['folds_early_stopping'])} detenciones y "
            f"{int(fila['folds_limite_800'])} topes de 800. La brecha bajó en {int(par['folds_gap_menor'])}/5 folds, "
            f"la PR-AUC subió en {int(par['folds_pr_mayor'])}/5 y la brecha, Log Loss y Brier bajaron juntas "
            f"en {int(par['folds_gap_y_prob_mejoran'])}/5. Sin el fold más favorable (fold {int(par['fold_mas_favorable'])}), "
            f"el Δ medio de PR-AUC fue {par['sin_fold_favorable_val_pr_auc']:+.6f}. Δ desvío de PR-AUC "
            f"{fila['val_pr_auc_std']-ref['val_pr_auc_std']:+.6f}, Δ Log Loss OOF {fila['oof_log_loss']-ref['oof_log_loss']:+.7f}, "
            f"Δ Brier OOF {fila['oof_brier_score']-ref['oof_brier_score']:+.7f}. A 0,50 obtuvo "
            f"{int(fila['oof_tp'])} TP y {int(fila['oof_fp'])} FP. Las diferencias en FP a Recall ≥ 80 %, 90 % y 95 % fueron {fp}."
        )
    reentrenos = int(auditoria["etapa"].eq("reentrenamiento").sum())
    partes.extend([
        f"**Decisión.** Se conserva **{elegido}**. Se priorizó una brecha menor con PR-AUC media igual o superior. "
        "Para admitir una pérdida de hasta 0,001 se exigió además reducción de brecha en la mayoría de los folds, "
        "desvío de validación igual o menor y mejora simultánea de Log Loss y Brier OOF. "
        "El margen es descriptivo y la decisión está condicionada a los cinco folds.",
        f"**Alcance.** La monitorización contó con {fraudes.min()}–{fraudes.max()} fraudes por fold. "
        f"Se ajustaron cinco trayectorias internas y {reentrenos} modelos externos distintos. Los cambios al elegir "
        "la cantidad de árboles muestran cómo se mueve la brecha bajo este protocolo. La brecha restante y la "
        "variación entre folds dejan abierta la contribución de la complejidad y el muestreo de filas.",
    ])
    return elegido, "\n\n".join(partes)


def recuperar_o_ejecutar(cliente, experimento, identidad, diseno, referencia, catalogo, contexto, carpeta, particiones,
                        progreso=print):
    parent, hijos = verificar_identificadores(cliente, experimento, identidad)
    if parent is not None and parent.info.status == "FINISHED":
        with TemporaryDirectory(prefix="fraude_set6_recuperar_") as tmp:
            raiz = Path(tmp)
            evidencia = _descargar(cliente, parent.info.run_id, GRUPO_PARENT, raiz)
            if _leer_json(evidencia / "diseno.json") != diseno:
                raise RuntimeError("El diseño histórico del SET 6 difiere del diseño actual.")
            compartidos = [pd.read_csv(evidencia / f"{archivo}.csv", float_precision="round_trip") for archivo in (
                "historial_monitor", "decisiones", "remuestreo",
            )]
            folds, probabilidades = {}, {}
            for exp, run in hijos.items():
                if run is None or run.info.status != "FINISHED":
                    raise RuntimeError(f"El Parent Run terminó con {exp} pendiente.")
                destino = raiz / exp
                destino.mkdir()
                grupo = _descargar(cliente, run.info.run_id, GRUPO_HIJO, destino)
                folds[exp] = pd.read_csv(grupo / "folds.csv", float_precision="round_trip")
                probabilidades[exp] = _leer_cv(grupo, contexto, _leer_json(grupo / "resultado.json")["metricas"])
            return (*compartidos, folds, probabilidades)
    return ejecutar(referencia, catalogo, contexto, carpeta, identidad, particiones, progreso)


def _registrar_hijo(cliente, experimento, run, parent_id, exp, identidad, diseno, decisiones, auditoria, folds, prob, fila, contexto):
    tags = TAGS | {"experiment_id": exp, "experiment_identity": huella({"set6": identidad, "exp": exp}),
                   "mlflow.parentRunId": parent_id, "patience": str(PACIENCIA[exp]),
                   "monitor_history_path": f"{GRUPO_PARENT}/historial_monitor.csv"}
    if run is None:
        run = cliente.create_run(experimento, run_name=f"FASE2_XGBoost_EarlyStopping_P{PACIENCIA[exp]}", tags=tags)
    run_id = run.info.run_id
    datos = {k: float(v) for k, v in fila.items() if pd.notna(v)}
    if run.info.status != "FINISHED":
        with TemporaryDirectory(prefix="fraude_set6_hijo_") as tmp:
            salida = Path(tmp)
            _escribir_json(salida / "configuracion.json", {
                "referencias": {"trial": TAGS["reference_run_id"], "diagnostico": TAGS["diagnostic_run_id"], "parent": parent_id},
                "pipeline": diseno["pipeline_referencia"], "particiones": diseno["particiones"],
                "patience": PACIENCIA[exp], "max_early_stopping": MAX_RONDAS, "min_delta": 0.,
                "n_estimators_por_reentrenamiento": dict(zip(decisiones["fold"].astype(str), decisiones["arboles"], strict=True)),
            })
            decisiones.to_csv(salida / "decisiones.csv", index=False)
            auditoria.to_csv(salida / "remuestreo.csv", index=False)
            folds.to_csv(salida / "folds.csv", index=False)
            _escribir_json(salida / "resultado.json", {"metricas": datos})
            _tabla_oof(contexto, prob).to_csv(
                salida / "probabilidades_oof.zip", index=False,
                compression={"method": "zip", "archive_name": "probabilidades_oof.csv"},
            )
            fig = figura_confusiones_oof(pd.DataFrame([{"algoritmo": exp, **datos}]))
            fig.savefig(salida / "confusion_oof.png", dpi=140)
            plt.close(fig)
            precision, recall, _ = precision_recall_curve(contexto["y"], prob, drop_intermediate=True)
            fig, ax = plt.subplots(figsize=(6.8, 4.4), layout="constrained")
            ax.plot(recall, precision, color=COLORES[exp], label=exp)
            ax.axhline(contexto["y"].mean(), ls=":", color="gray")
            ax.set(title="Precision–Recall OOF", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
            ax.legend()
            fig.savefig(salida / "precision_recall_oof.png", dpi=140)
            plt.close(fig)
            publicar_archivos(cliente, run_id, GRUPO_HIJO, salida,
                              verificar=lambda r: np.testing.assert_array_equal(_leer_cv(r, contexto, datos), prob))
        ahora = time_ns() // 1_000_000
        parametros = {"max_rondas": MAX_RONDAS, "paciencia": PACIENCIA[exp],
                      "n_estimators_por_fold": str(decisiones["arboles"].tolist())}
        pendientes = [Param(k, str(v)) for k, v in parametros.items() if k not in run.data.params]
        cliente.log_batch(run_id, params=pendientes, metrics=[
            Metric(k, v, ahora, 0) for k, v in datos.items() if k not in run.data.metrics
        ])
        cliente.set_terminated(run_id, status="FINISHED")
    else:
        with TemporaryDirectory(prefix="fraude_set6_verificar_hijo_") as tmp:
            salida = _descargar(cliente, run_id, GRUPO_HIJO, tmp)
            np.testing.assert_array_equal(_leer_cv(salida, contexto, datos), prob)
    remoto = cliente.get_run(run_id)
    if remoto.info.status != "FINISHED" or any(remoto.data.tags.get(k) != v for k, v in tags.items()):
        raise RuntimeError(f"No se pudo verificar {exp} en MLflow.")
    for k, v in datos.items():
        np.testing.assert_allclose(remoto.data.metrics[k], v, rtol=1e-12, atol=1e-12, err_msg=k)
    return run_id


def publicar(cliente, experimento, carpeta, identidad, diseno, datos, auditoria_particiones, comparacion, contexto,
             elegido, conclusiones, progreso=print):
    historial, decisiones, auditoria, folds, prob = datos
    tabla, probabilidades, operativos, pares, medias = comparacion
    carpeta.mkdir(parents=True, exist_ok=True)
    with bloquear(carpeta / "publicacion.lock"):
        parent, hijos = verificar_identificadores(cliente, experimento, identidad)
        if parent is not None and parent.info.status == "FINISHED":
            with TemporaryDirectory(prefix="fraude_set6_verificar_parent_") as tmp:
                evidencia = _descargar(cliente, parent.info.run_id, GRUPO_PARENT, tmp)
                esperado = {"candidato": elegido, "hijos": {exp: r.info.run_id for exp, r in hijos.items()}}
                if _leer_json(evidencia / "decision.json") != esperado or any(r.info.status != "FINISHED" for r in hijos.values()):
                    raise RuntimeError("El Parent Run recuperado difiere de los resultados calculados.")
            return parent.info.run_id
        if parent is None:
            parent = cliente.create_run(experimento, run_name=PARENT,
                                       tags=TAGS | {"experiment_identity": identidad, "early_stopping_role": "parent"})
        parent_id = parent.info.run_id
        progreso(f"Parent Run · {parent_id}")
        ids = {}
        for exp in PACIENCIA:
            seleccion = decisiones.loc[decisiones["experimento"].eq(exp)]
            audit = auditoria.loc[auditoria["etapa"].eq("monitorizacion")].copy()
            audit_refit = auditoria.loc[auditoria["etapa"].eq("reentrenamiento")].merge(
                seleccion[["fold", "arboles"]], on=["fold", "arboles"], validate="one_to_one",
            )
            ids[exp] = _registrar_hijo(cliente, experimento, hijos[exp], parent_id, exp, identidad, diseno,
                                      seleccion, pd.concat([audit, audit_refit]), folds[exp], prob[exp], tabla.loc[exp], contexto)
            progreso(f"{exp} · OOF y métricas verificadas · {ids[exp]}")
        with TemporaryDirectory(prefix="fraude_set6_parent_") as tmp:
            salida = Path(tmp)
            _escribir_json(salida / "diseno.json", diseno)
            _escribir_json(salida / "decision.json", {"candidato": elegido, "hijos": ids})
            (salida / "conclusiones.md").write_text(conclusiones, encoding="utf-8")
            tablas = {"historial_monitor": historial, "particiones": auditoria_particiones, "decisiones": decisiones,
                      "remuestreo": auditoria, "comparacion": tabla, "puntos_operativos": operativos,
                      "diferencias_por_fold": pares, "resumen_pareado": medias}
            for nombre, df in tablas.items():
                df.to_csv(salida / f"{nombre}.csv", index=any(n is not None for n in df.index.names))
            for i, (_, cols, _) in enumerate(MATRICES, 1):
                tabla[list(cols)].rename(columns=cols).to_csv(salida / f"matriz_{i}.csv")
            figuras = [("monitorizacion", figuras_monitorizacion(historial, decisiones)),
                       ("arboles", figuras_arboles(decisiones)), *figuras_comparacion(tabla, probabilidades, contexto["y"])]
            for nombre, figura in figuras:
                figura.savefig(salida / f"{nombre}.png", dpi=140)
                plt.close(figura)
            publicar_archivos(cliente, parent_id, GRUPO_PARENT, salida)
        cliente.set_tag(parent_id, "selected_candidate", elegido)
        cliente.set_tag(parent_id, "verified_child_runs", "3")
        cliente.set_tag(parent_id, "monitoring_fits", "5")
        cliente.set_tag(parent_id, "external_refits", str(int(auditoria["etapa"].eq("reentrenamiento").sum())))
        cliente.set_terminated(parent_id, status="FINISHED")
        remoto = cliente.get_run(parent_id)
        if remoto.info.status != "FINISHED" or remoto.data.tags.get("selected_candidate") != elegido:
            raise RuntimeError("No se pudo verificar el estado final del Parent Run.")
        return parent_id
