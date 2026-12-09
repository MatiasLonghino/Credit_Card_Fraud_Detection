"""Tablas, figuras e informe del diagnóstico de Trial_035."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from mlflow.entities import Metric, Param

from optuna_registro import _buscar, _descargar, publicar_archivos
from optuna_xgboost import bloquear
from overfitting_xgboost import NOMBRE_RUN, TAGS, ejecutar_diagnostico
from registro_mlflow import _escribir_json


def _resumir(df, indice):
    metricas = [c for c in df if c.startswith(("train_", "val_"))]
    grupos = df.groupby(indice)[metricas]
    tabla = grupos.mean().add_suffix("_mean").join(grupos.std(ddof=1).add_suffix("_std"))
    tabla["pr_auc_gap"] = tabla["train_pr_auc_mean"] - tabla["val_pr_auc_mean"]
    tabla["f2_gap"] = tabla["train_f2_score_mean"] - tabla["val_f2_score_mean"]
    return tabla


def consolidar(datos):
    arboles = _resumir(datos["arboles_folds"], "arboles")
    aprendizaje = _resumir(datos["aprendizaje_folds"], "porcentaje")
    recuentos = datos["remuestreo"].groupby("porcentaje")[["originales", "fraudes_reales", "fraudes_sinteticos"]].mean()
    aprendizaje = aprendizaje.join(recuentos, validate="one_to_one")
    comunes = arboles.columns.intersection(aprendizaje.columns)
    pd.testing.assert_series_equal(arboles.iloc[-1][comunes], aprendizaje.loc[100, comunes], check_names=False)
    return arboles, aprendizaje


_DISCRIMINACION = {
    "train_pr_auc_mean": "Train · PR-AUC", "val_pr_auc_mean": "Validación · PR-AUC",
    "pr_auc_gap": "Brecha PR-AUC", "val_pr_auc_std": "Validación · desvío PR-AUC",
    "val_average_precision_mean": "Validación · Average Precision",
}
_CALIDAD = {
    "val_precision_mean": "Validación · Precision", "val_recall_mean": "Validación · Recall",
    "val_f2_score_mean": "Validación · F2", "val_mcc_mean": "Validación · MCC",
    "val_log_loss_mean": "Validación · Log Loss", "val_brier_score_mean": "Validación · Brier",
}
_RECUENTOS = {"originales": "Observaciones reales", "fraudes_reales": "Fraudes reales", "fraudes_sinteticos": "Fraudes sintéticos"}


def matrices(arboles, aprendizaje):
    yield "Árboles y discriminación", arboles[list(_DISCRIMINACION)].rename(columns=_DISCRIMINACION)
    yield "Árboles y calidad predictiva", arboles[list(_CALIDAD)].rename(columns=_CALIDAD)
    columnas = _RECUENTOS | {k: v for k, v in _DISCRIMINACION.items() if k != "val_average_precision_mean"}
    yield "Datos y generalización", aprendizaje[list(columnas)].rename(columns=columnas)
    columnas = {"val_average_precision_mean": _DISCRIMINACION["val_average_precision_mean"]} | _CALIDAD
    yield "Datos y calidad predictiva", aprendizaje[list(columnas)].rename(columns=columnas)


def mostrar_matrices(pares):
    for titulo, tabla in pares:
        formatos = {c: "{:,.1f}" if c in _RECUENTOS.values() else "{:.6f}" for c in tabla}
        display(tabla.style.format(formatos).set_caption(titulo).set_table_styles([
            {"selector": "caption", "props": [("font-weight", "600"), ("text-align", "left")]},
        ]))


def _curvas_metrica(ax, tabla, metrica, titulo, bandas=(), brecha=False):
    x = tabla.index.to_numpy()
    for clave, etiqueta, color in (("train", "Train", "#386fa4"), ("val", "Validación", "#c56818")):
        media = tabla[f"{clave}_{metrica}_mean"].to_numpy()
        ax.plot(x, media, marker="o", ms=3, lw=1.6, color=color, label=etiqueta)
        if clave in bandas:
            desvio = tabla[f"{clave}_{metrica}_std"].to_numpy()
            ax.fill_between(x, media - desvio, media + desvio, color=color, alpha=.15)
    if brecha:
        ax.plot(x, tabla["f2_gap"], color="#606b76", linestyle="--", label="Brecha")
    ax.set_title(titulo)
    ax.legend(fontsize=8)


def figuras(tabla, por_arboles, detalle, total_arboles):
    figura, ejes = plt.subplots(3, 2, figsize=(12.5, 10.8), layout="constrained")
    pr, gap, f2, logloss, brier, extra = ejes.flat
    _curvas_metrica(pr, tabla, "pr_auc", "PR-AUC · media ± 1 desvío",
                    bandas=("val",) if por_arboles else ("train", "val"))
    gap.plot(tabla.index, tabla["pr_auc_gap"], marker="o", ms=3, color="#386fa4")
    gap.set_title("Brecha de PR-AUC · Train − validación")
    _curvas_metrica(f2, tabla, "f2_score", "F2 a umbral 0,50", brecha=por_arboles)
    _curvas_metrica(logloss, tabla, "log_loss", "Log Loss")
    _curvas_metrica(brier, tabla, "brier_score", "Brier Score")
    if por_arboles:
        for fold, datos in detalle.groupby("fold"):
            extra.plot(datos["arboles"], datos["val_pr_auc"], label=f"Fold {fold}", lw=1.4)
        extra.set_title("PR-AUC de validación por fold")
        for ax in ejes.flat:
            ax.axvline(total_arboles, color="gray", ls=":", lw=1.1)
            ax.set_xlabel(f"Árboles acumulados · referencia {total_arboles}")
    else:
        for metrica, etiqueta in (("pr_auc", "PR-AUC"), ("average_precision", "Average Precision"),
                                  ("f2_score", "F2"), ("mcc", "MCC")):
            extra.plot(tabla.index, tabla[f"val_{metrica}_std"], marker="o", ms=3, label=etiqueta)
        extra.set_title("Estabilidad de validación · desvío entre folds")
        ticks = [f"{p:g} %\n{n:,.0f}" for p, n in zip(tabla.index, tabla["originales"], strict=True)]
        for ax in ejes.flat:
            ax.set_xticks(tabla.index, ticks)
            ax.set_xlabel("% de Train del fold y observaciones reales")
    extra.legend(fontsize=8, ncol=2)
    for ax in ejes.flat:
        ax.grid(alpha=.18)
    return figura


def analizar(arboles, aprendizaje, detalle, detalle_aprendizaje, referencia):
    origen = referencia["metricas"]
    total = int(arboles.index[-1])
    pr = int(arboles["val_pr_auc_mean"].idxmax())
    f2 = int(arboles["val_f2_score_mean"].idxmax())
    logloss = int(arboles["val_log_loss_mean"].idxmin())
    brier = int(arboles["val_brier_score_mean"].idxmin())
    maxima_brecha = int(arboles["pr_auc_gap"].idxmax())
    pico = arboles.loc[pr]
    final = arboles.loc[total]
    temprano = arboles.loc[arboles.index > pr]
    deterioros = temprano.loc[
        temprano["train_pr_auc_mean"].gt(pico["train_pr_auc_mean"])
        & temprano["pr_auc_gap"].gt(pico["pr_auc_gap"])
        & temprano["val_pr_auc_mean"].lt(pico["val_pr_auc_mean"])
    ]
    primer_deterioro = int(deterioros.index[0]) if len(deterioros) else None
    mas_corto = int(arboles.loc[arboles.index < total, "val_pr_auc_mean"].idxmax())
    corto = arboles.loc[mas_corto]
    cambios = arboles[["train_pr_auc_mean", "val_pr_auc_mean", "pr_auc_gap"]].diff()
    tramo = cambios.loc[
        cambios["train_pr_auc_mean"].gt(0) & cambios["val_pr_auc_mean"].lt(0) & cambios["pr_auc_gap"].gt(0)
    ]
    imax = detalle.groupby("fold")["val_pr_auc"].idxmax()
    maximos_fold = detalle.loc[imax, ["fold", "arboles", "val_pr_auc"]].sort_values("fold")
    ini, ante, fin = (aprendizaje.loc[i] for i in (10, 75, 100))
    pareados = detalle_aprendizaje.pivot(index="fold", columns="porcentaje", values="val_pr_auc")
    mejora_folds = int(pareados[100].gt(pareados[75]).sum())
    aumento_final = fin["val_pr_auc_mean"] - ante["val_pr_auc_mean"]
    aumento_anterior = ante["val_pr_auc_mean"] - aprendizaje.at[50, "val_pr_auc_mean"]
    importancia = referencia["importancia"]
    seleccion = ("PR-AUC validación", "Gap PR-AUC", "Desvío PR-AUC")
    importancias = importancia.loc[importancia["metrica"].isin(seleccion) & importancia["puesto"].le(3)]
    top = {m: ", ".join(f"`{x.parametro}` ({x.fraccion:.1%})" for x in importancias.loc[
        importancias["metrica"].eq(m)
    ].sort_values("puesto").itertuples()) for m in seleccion}
    otras_brecha = 1 - importancias.loc[importancias["metrica"].eq("Gap PR-AUC"), "fraccion"].sum()
    datos = {
        "arboles_historicos": total, "arboles_max_pr_auc": pr, "arboles_max_f2": f2, "arboles_min_log_loss": logloss,
        "arboles_min_brier": brier, "arboles_max_brecha": maxima_brecha, "primer_deterioro_pr_auc": primer_deterioro,
        "brecha_max": float(arboles.at[maxima_brecha, "pr_auc_gap"]), "brecha_final": float(final["pr_auc_gap"]),
        "brecha_en_max_pr_auc": float(pico["pr_auc_gap"]),
        "delta_pr_auc_max_vs_historico": float(pico["val_pr_auc_mean"] - origen["val_pr_auc_mean"]),
        "delta_pr_auc_train_75_a_100": float(fin["train_pr_auc_mean"] - ante["train_pr_auc_mean"]),
        "delta_pr_auc_validacion_75_a_100": float(fin["val_pr_auc_mean"] - ante["val_pr_auc_mean"]),
        "delta_brecha_10_a_100": float(fin["pr_auc_gap"] - ini["pr_auc_gap"]),
        "mejor_punto_antes_del_total": mas_corto, "delta_pr_auc_punto_mas_corto": float(corto["val_pr_auc_mean"] - final["val_pr_auc_mean"]),
        "delta_brecha_punto_mas_corto": float(corto["pr_auc_gap"] - final["pr_auc_gap"]),
        "folds_mejoran_75_a_100": mejora_folds,
    }
    frase_pr = (f"El máximo medio de PR-AUC se observó a {pr} árboles. Luego, desde {primer_deterioro}, "
                "apareció un punto con mayor PR-AUC de Train, menor PR-AUC de validación y mayor brecha."
                if primer_deterioro is not None else
                f"El máximo medio de PR-AUC se observó a {pr} árboles. La rejilla evaluada carece de un punto posterior "
                "que combine mayor PR-AUC de Train, menor PR-AUC de validación y mayor brecha frente a ese máximo.")
    maximos = ", ".join(f"fold {r.fold} a {r.arboles}" for r in maximos_fold.itertuples())
    intervalos = ", ".join(f"{int(arboles.index[arboles.index.get_loc(n) - 1])}–{n}" for n in tramo.index)
    tramos = (f"Por puntos consecutivos, la brecha aumentó con retroceso de validación en {intervalos} árboles."
              if len(tramo) else "Los puntos consecutivos mostraron una ganancia de validación cuando aumentó la brecha.")
    sens = referencia["sensibilidad"]
    inestable = ", ".join(f"`{x}`" for x in sens.loc[
        sens["metrica"].eq("Gap PR-AUC") & sens["top3_inestable"], "parametro"
    ])
    calibracion = "Los dos mínimos antecedieron al máximo de discriminación." if max(logloss, brier) < pr else (
        "Uno de los mínimos antecedió al máximo de discriminación." if min(logloss, brier) < pr else
        "Los mínimos se situaron al mismo nivel de árboles que el máximo de discriminación o después."
    )
    lectura_datos = ("El último tramo sigue mejorando y deja abierta la posibilidad de ganar con más datos reales."
                     if aumento_final > 0 else
                     "El último incremento de tamaño dejó una ganancia no positiva en estos subconjuntos.")
    lectura_arboles = (f"La mayor discriminación se obtuvo con los {total} árboles históricos. La ventaja tardía de PR-AUC "
                       "coexistió con el deterioro de Log Loss, lo que justifica estudiar Early Stopping con una "
                       "partición interna de monitorización."
                       if pr == total else
                       "El máximo de PR-AUC se adelantó al total histórico. El patrón justifica estudiar Early Stopping "
                       "con una partición interna de monitorización.")
    conclusiones = [
        f"**Cantidad de árboles.** {frase_pr} Allí la PR-AUC de validación fue {pico['val_pr_auc_mean']:.6f}, "
        f"con Δ {datos['delta_pr_auc_max_vs_historico']:+.6f} frente al valor histórico. La brecha máxima fue "
        f"{datos['brecha_max']:.6f} ({maxima_brecha} árboles), la del máximo predictivo fue "
        f"{pico['pr_auc_gap']:.6f} y la final fue {final['pr_auc_gap']:.6f}. El mejor F2 medio ocurrió a {f2} árboles. "
        f"{tramos} El mejor punto anterior al total, {mas_corto} árboles, cambió la PR-AUC en "
        f"{datos['delta_pr_auc_punto_mas_corto']:+.6f} y la brecha en {datos['delta_brecha_punto_mas_corto']:+.6f} "
        f"frente al total de {total}.",
        f"**Probabilidades.** Los mínimos de Log Loss y Brier en validación aparecieron a {logloss} y {brier} árboles. "
        f"{calibracion} Desde su mínimo hasta {total} árboles, Log Loss cambió "
        f"{final['val_log_loss_mean'] - arboles.at[logloss, 'val_log_loss_mean']:+.7f} y Brier cambió "
        f"{final['val_brier_score_mean'] - arboles.at[brier, 'val_brier_score_mean']:+.7f}.",
        f"**Variabilidad.** Los máximos individuales ocurrieron en {maximos}. El desvío de PR-AUC de validación "
        f"fue {pico['val_pr_auc_std']:.6f} en el máximo medio y {final['val_pr_auc_std']:.6f} al final.",
        f"**Datos reales.** Entre el 10 % y el 100 %, la PR-AUC de validación pasó de {ini['val_pr_auc_mean']:.6f} "
        f"a {fin['val_pr_auc_mean']:.6f}. La brecha pasó de {ini['pr_auc_gap']:.6f} a {fin['pr_auc_gap']:.6f} "
        f"y el desvío de validación pasó de {ini['val_pr_auc_std']:.6f} a {fin['val_pr_auc_std']:.6f}. "
        f"Del 75 % al 100 %, la PR-AUC cambió {datos['delta_pr_auc_validacion_75_a_100']:+.6f} en validación "
        f"y {datos['delta_pr_auc_train_75_a_100']:+.6f} en Train, con mejoras en validación en {mejora_folds}/5 folds. Log Loss cambió "
        f"{fin['val_log_loss_mean'] - ante['val_log_loss_mean']:+.7f} y Brier cambió "
        f"{fin['val_brier_score_mean'] - ante['val_brier_score_mean']:+.7f} en ese tramo. La ganancia de validación "
        f"del 50 % al 75 % fue {aumento_anterior:+.6f} y la del 75 % al 100 % fue {aumento_final:+.6f}. "
        f"Entre los extremos, F2 cambió {fin['val_f2_score_mean'] - ini['val_f2_score_mean']:+.6f}. "
        f"Los FP y FN medios por fold cambiaron {fin['val_fp_mean'] - ini['val_fp_mean']:+.1f} y "
        f"{fin['val_fn_mean'] - ini['val_fn_mean']:+.1f}. {lectura_datos}",
        f"**Antecedentes de fANOVA.** Discriminación destacó {top['PR-AUC validación']}. Brecha destacó "
        f"{top['Gap PR-AUC']}, con {otras_brecha:.1%} en el resto. Estabilidad destacó "
        f"{top['Desvío PR-AUC']}. Estas asociaciones dependen de la búsqueda de Optuna."
        + (f" En el Top 3 de la brecha, {inestable} variaron entre semillas del evaluador." if inestable else ""),
        f"**Diagnóstico.** {lectura_arboles} En las primeras 10 rondas, el F2 de validación a 0,50 permaneció en cero "
        "mientras ambas PR-AUC estaban por debajo de sus niveles finales. La brecha residual con todos los datos "
        "justifica investigar después la complejidad mediante `max_depth` y el muestreo de filas mediante `subsample`. "
        "`gamma` queda como hipótesis secundaria por la sensibilidad de su importancia. Las curvas por sí solas "
        "dejan abierta la contribución causal de cada parámetro. Los resultados están condicionados a estos cinco folds.",
    ]
    return datos, maximos_fold, "\n\n".join(conclusiones)


def _buscar_run(cliente, experimento, identidad):
    run = _buscar(cliente, experimento, f"tags.`mlflow.runName` = '{NOMBRE_RUN}'")
    esperados = TAGS | {"diagnostic_identity": identidad}
    if run is not None and any(run.data.tags.get(k) != v for k, v in esperados.items()):
        raise RuntimeError("Existe un run de diagnóstico con otra identidad.")
    return run


def recuperar_o_ejecutar(cliente, experimento, referencia, catalogo, contexto, carpeta, identidad, diseno, progreso=print):
    run = _buscar_run(cliente, experimento, identidad)
    if run is not None and run.info.status == "FINISHED":
        with TemporaryDirectory(prefix="fraude_set5_recuperar_") as tmp:
            informe = _descargar(cliente, run.info.run_id, "diagnostico", tmp)
            if _leer_json(informe / "diseno.json") != diseno:
                raise RuntimeError("El diseño recuperado difiere de la especificación actual.")
            return {k: pd.read_csv(informe / f"{k}.csv", float_precision="round_trip") for k in (
                "arboles_folds", "aprendizaje_folds", "remuestreo", "reproduccion",
            )}
    return ejecutar_diagnostico(referencia, catalogo, contexto, carpeta, diseno, progreso)


def publicar_diagnostico(cliente, experimento, carpeta, identidad, diseno, datos, arboles, aprendizaje, referencia,
                         analisis, maximos, conclusiones):
    carpeta.mkdir(parents=True, exist_ok=True)
    with bloquear(carpeta / "registro.lock"):
        run = _buscar_run(cliente, experimento, identidad)
        if run is not None and run.info.status == "FINISHED":
            with TemporaryDirectory(prefix="fraude_set5_registrado_") as tmp:
                _descargar(cliente, run.info.run_id, "diagnostico", tmp)
            return run.info.run_id
        if run is None:
            run = cliente.create_run(experimento, run_name=NOMBRE_RUN, tags=TAGS | {"diagnostic_identity": identidad})
        run_id = run.info.run_id
        with TemporaryDirectory(prefix="fraude_set5_informe_") as tmp:
            informe = Path(tmp)
            _escribir_json(informe / "diseno.json", diseno)
            _escribir_json(informe / "analisis.json", analisis)
            _escribir_json(informe / "metricas_historicas_trial035.json", referencia["metricas"])
            tablas = datos | {"arboles_resumen": arboles, "aprendizaje_resumen": aprendizaje,
                              "maximos_por_fold": maximos, "importancia_fanova": referencia["importancia"],
                              "sensibilidad_fanova": referencia["sensibilidad"]}
            for nombre, tabla in tablas.items():
                tabla.to_csv(informe / f"{nombre}.csv", index=tabla.index.name is not None)
            for i, (_, tabla) in enumerate(matrices(arboles, aprendizaje), 1):
                tabla.to_csv(informe / f"matriz_{i}.csv")
            (informe / "conclusiones.md").write_text(conclusiones, encoding="utf-8")
            for nombre, tabla, por_arboles in (("arboles", arboles, True), ("aprendizaje", aprendizaje, False)):
                fig = figuras(tabla, por_arboles, datos["arboles_folds"], analisis["arboles_historicos"])
                fig.savefig(informe / f"curvas_{nombre}.png", dpi=150)
                plt.close(fig)
            publicar_archivos(cliente, run_id, "diagnostico", informe)
        parametros = {"referencia": TAGS["reference_run_id"], "puntos_arboles": str(diseno["arboles"]),
                      "proporciones": str(diseno["proporciones"]), "atol_metricas": diseno["atol_metricas"],
                      "atol_probabilidades": diseno["atol_probabilidades"], "fold_ajustes": len(datos["aprendizaje_folds"])}
        pendientes = [Param(k, str(v)) for k, v in parametros.items() if k not in run.data.params]
        tiempo = time_ns() // 1_000_000
        cliente.log_batch(run_id, params=pendientes, metrics=[
            Metric(k, float(v), tiempo, 0) for k, v in analisis.items() if v is not None and k not in run.data.metrics
        ])
        cliente.set_terminated(run_id, status="FINISHED")
        verificado = cliente.get_run(run_id)
        if verificado.info.status != "FINISHED" or verificado.data.tags["diagnostic_identity"] != identidad:
            raise RuntimeError("No se pudo verificar el cierre del diagnóstico.")
        return run_id
