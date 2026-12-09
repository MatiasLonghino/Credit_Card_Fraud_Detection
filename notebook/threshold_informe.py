"""Figuras, análisis operativo y registro inmutable del SET 8."""

from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from time import time_ns

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display
from mlflow.entities import Metric, Param
from sklearn.metrics import precision_recall_curve

from experimentos import figura_confusiones_oof
from optuna_registro import _buscar, _descargar, publicar_archivos
from optuna_xgboost import bloquear
from registro_mlflow import _escribir_json, _leer_json, sha_archivo
from threshold_xgboost import NOMBRE_RUN, RECUENTOS, TAGS


GRUPO = "set8"
ARCHIVO_FIJO = "thresholds_seleccionados.json"
COLORES = dict(zip(("TH-01", "TH-02", "TH-03", "TH-04", "TH-05"),
                   ("#454b52", "#386fa4", "#d47924", "#25836b", "#995b86"), strict=True))
MATRICES = (
    ("Rendimiento predictivo OOF", {
        "threshold": "Threshold", "precision": "Precision", "recall": "Recall", "specificity": "Specificity",
        "f1": "F1", "f2": "F2", "mcc": "MCC", "balanced_accuracy": "Balanced Accuracy", "accuracy": "Accuracy",
    }),
    ("Detección y errores OOF", {
        "threshold": "Threshold", "tp": "TP", "tn": "TN", "fp": "FP", "fn": "FN", "fpr": "FPR", "fnr": "FNR",
    }),
    ("Impacto operativo OOF", {
        "threshold": "Threshold", "alertas": "Alertas", "fraccion_alertada": "Transacciones alertadas",
        "fp_por_1000_legitimas": "FP por 1.000 legítimas", "fp_por_fraude_detectado": "FP por fraude detectado",
        "fraudes_no_detectados": "Fraudes no detectados", "delta_tp": "Fraudes adicionales vs. TH-01",
        "delta_fp": "Falsas alertas adicionales vs. TH-01",
    }),
    ("Estabilidad descriptiva entre folds", {
        "threshold": "Threshold", "precision_mean": "Precision media", "precision_std": "Desvío Precision",
        "recall_mean": "Recall medio", "recall_std": "Desvío Recall", "f2_mean": "F2 medio", "f2_std": "Desvío F2",
        "mcc_mean": "MCC medio", "mcc_std": "Desvío MCC", "fp_mean": "FP medios", "fp_std": "Desvío FP",
    }),
)


def mostrar_matrices(tabla):
    porcentajes = {"precision", "recall", "specificity", "fpr", "fnr", "fraccion_alertada", "precision_mean",
                   "precision_std", "recall_mean", "recall_std"}
    enteros = {"alertas", "fraudes_no_detectados", "delta_tp", "delta_fp"}
    for titulo, columnas in MATRICES:
        datos = tabla[list(columnas)].T
        texto = datos.map(lambda x: "—" if np.isnan(x) else f"{x:.6f}")
        estilos = datos.astype(str).map(lambda _: "")
        for k in datos.index:
            if k in RECUENTOS:
                n = 394 if k in {"tp", "fn"} else 227451
                texto.loc[k] = datos.loc[k].map(lambda x: f"{x:,.0f} ({x/n:.2%})")
            elif k in porcentajes:
                texto.loc[k] = datos.loc[k].map(lambda x: f"{x:.4%}")
            elif k in enteros:
                texto.loc[k] = datos.loc[k].map(lambda x: f"{x:,.0f}")
            elif k == "threshold":
                texto.loc[k] = datos.loc[k].map(lambda x: f"{x:.9g}")
        estilos["TH-02"] = "background-color: #e4eef7; color: #102d45"
        display(texto.rename(index=columnas).style.apply(
            lambda _: estilos.rename(index=columnas), axis=None,
        ).set_caption(titulo))


def _grupos(puntos):
    for _, grupo in puntos.groupby(RECUENTOS, sort=False):
        nombres = " / ".join(grupo.index)
        yield nombres, grupo.iloc[0], COLORES[grupo.index[0]], grupo


def _marcar_eje(ax, puntos, x, y):
    for nombres, r, color, _ in _grupos(puntos):
        ax.scatter(r[x], r[y], color=color, label=nombres, marker="o", s=31, zorder=4)


def _lineas_threshold(ax, barrido, puntos, metricas, y_label):
    for nombre, etiqueta, color in metricas:
        ax.plot(barrido["threshold"], barrido[nombre], label=etiqueta, lw=1.45, color=color)
    for nombres, r, color, grupo in _grupos(puntos):
        for i, t in enumerate(grupo["threshold"].unique()):
            ax.axvline(t, label=nombres if i == 0 else None, lw=.85, ls=":", color=color, alpha=.9)
    ax.set(xlabel="Threshold", ylabel=y_label, xlim=(0, 1))
    ax.grid(alpha=.15)


def _series_threshold(barrido, puntos, metricas, titulo, eje):
    bajos = puntos.loc[puntos["threshold"].between(0, .15), "threshold"]
    ampliar = len(bajos) >= 2
    fig, axes = plt.subplots(1, 2 if ampliar else 1, figsize=(11.4, 4.05) if ampliar else (8.5, 4.05),
                             layout="constrained", squeeze=False)
    ax = axes[0, 0]
    _lineas_threshold(ax, barrido, puntos, metricas, eje)
    ax.set_title(titulo)
    ax.legend(fontsize=7, ncol=2)
    if ampliar:
        limite = max(.005, np.ceil(bajos.max() * 1250) / 1000)
        zoom = axes[0, 1]
        _lineas_threshold(zoom, barrido, puntos, metricas, eje)
        zoom.set(xlim=(0, limite), title=f"Ampliación · threshold de 0 a {limite:g}")
    return fig


def _figura_confusion(puntos):
    figuras = []
    for nombres, r, _, grupo in _grupos(puntos):
        ts = " / ".join(f"{t:.8g}" for t in grupo["threshold"].unique())
        criterios = " · ".join(grupo["criterio"])
        etiqueta = (f"{nombres} · threshold {ts}\n{criterios}\n"
                    f"Precision {r['precision']:.2%} · Recall {r['recall']:.2%} · F2 {r['f2']:.4f}")
        figuras.append({"algoritmo": etiqueta, **{f"oof_{c}": int(r[c]) for c in RECUENTOS}})
    return figura_confusiones_oof(pd.DataFrame(figuras), por_fila=3, etiquetas=("Legítima", "Fraudulenta"))


def figuras(barrido, puntos, detalle, oof):
    yield "precision_recall_por_threshold", _series_threshold(
        barrido, puntos, (("precision", "Precision", "#386fa4"), ("recall", "Recall", "#d47924")),
        "Precision y Recall según threshold", "Proporción",
    )
    yield "f1_f2_mcc_por_threshold", _series_threshold(
        barrido, puntos, (("f1", "F1", "#386fa4"), ("f2", "F2", "#d47924"), ("mcc", "MCC", "#25836b")),
        "F1, F2 y MCC según threshold", "Métrica",
    )
    fig, axs = plt.subplots(1, 2, figsize=(10.9, 3.8), layout="constrained")
    for ax, metrica, titulo in zip(axs, ("fp", "fn"), ("Falsos positivos", "Falsos negativos"), strict=True):
        _lineas_threshold(ax, barrido, puntos, ((metrica, titulo, "#386fa4"),), "Transacciones")
        _marcar_eje(ax, puntos, "threshold", metrica)
        ax.set_title(titulo)
    axs[0].set_yscale("symlog", linthresh=1)
    yield "errores_por_threshold", fig
    fig, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    p, r, _ = precision_recall_curve(oof["clase_real"], oof["probabilidad_fraude"], drop_intermediate=True)
    ax.plot(r, p, lw=1.6, color="#667787", label="Trial_035")
    ax.axhline(oof["clase_real"].mean(), color="gray", ls=":", label="Prevalencia OOF")
    _marcar_eje(ax, puntos, "recall", "precision")
    ax.set(title="Curva Precision–Recall OOF", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(fontsize=8, ncol=2)
    yield "precision_recall_oof", fig
    fig, ax = plt.subplots(figsize=(8.5, 4.3), layout="constrained")
    ax.plot(barrido["recall"][::-1], barrido["fp"][::-1], color="#667787", lw=1.1, label="Puntos alcanzables")
    _marcar_eje(ax, puntos.loc[["TH-03", "TH-04", "TH-05"]], "recall", "fp")
    ax.set(title="Falsas alertas por nivel de Recall", xlabel="Recall efectivo", ylabel="Falsos positivos", xlim=(0, 1))
    ax.set_yscale("symlog", linthresh=1)
    ax.legend(fontsize=8)
    ax.grid(alpha=.15)
    yield "falsas_alertas_segun_recall", fig
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 6.6), layout="constrained", sharex=True)
    for ax, (clave, titulo) in zip(axs.flat, (("precision", "Precision"), ("recall", "Recall"),
                                             ("f2", "F2"), ("fp", "Falsos positivos")), strict=True):
        for nombres, r, color, _ in _grupos(puntos):
            d = detalle.loc[detalle["id"].eq(r.name)]
            ax.plot(d["fold"], d[clave], "-o", label=nombres, color=color, lw=1.5, ms=3)
        ax.set(title=titulo, xlabel="Fold", xticks=range(1, 6))
        ax.grid(alpha=.15)
    axs[0, 0].legend(fontsize=8, ncol=2)
    axs[1, 1].set_yscale("symlog", linthresh=1)
    fig.suptitle("Estabilidad por fold con umbrales globales")
    yield "estabilidad_por_fold", fig
    yield "confusiones_oof", _figura_confusion(puntos)


def mostrar_impacto(detalle, resumen, incrementos):
    resumen = resumen[["folds_alcanzan_recall", *[f"{k}_{s}" for k in ("precision", "recall", "f2", "fp")
                for s in ("min", "max")], *[f"fold_{k}_{s}" for k in ("precision", "recall", "f2", "fp")
                for s in ("min", "max")]]]
    for nombre, tabla in (("Deltas y falsas alertas por fraude adicional", incrementos),
                           ("Mejores y peores resultados por fold", resumen), ("Métricas por fold", detalle)):
        display(HTML(f"<details><summary>{nombre}</summary>"
                     + tabla.to_html(float_format=lambda x: f"{x:.8g}", na_rep="—") + "</details>"))


def concluir(puntos, resumen, incrementos):
    base, principal = puntos.loc["TH-01"], puntos.loc["TH-02"]
    p = float(principal["threshold"])
    costo = incrementos.loc[incrementos["desde"].eq("TH-01") & incrementos["hasta"].eq("TH-02"),
                             "fp_por_fraude_adicional"].item()
    partes = [
        f"**Referencia histórica.** TH-01 (0,50) detectó {int(base['tp'])} de 394 fraudes, con "
        f"{int(base['fp'])} falsas alertas, Precision {base['precision']:.2%} y Recall {base['recall']:.2%}. "
        f"Es un punto de alta Precision y bajo volumen de alertas. Quedó a "
        f"{int(puntos.at['TH-03', 'tp_minimos'] - base['tp'])} fraude del mínimo para un Recall del 80 %.",
        f"**Punto principal.** TH-02 maximiza F2 OOF con threshold exacto `{p!r}` y F2 "
        f"{principal['f2']:.6f}. Detectó {int(principal['tp'])} fraudes y generó {int(principal['fp'])} falsas alertas. "
        f"Frente a TH-01, los cambios fueron {int(principal['delta_tp']):+d} fraudes y "
        f"{int(principal['delta_fp']):+d} falsas alertas, con Precision {principal['precision']:.2%} "
        f"y Recall {principal['recall']:.2%}. El cambio supuso {costo:.2f} falsas alertas adicionales por fraude detectado.",
    ]
    for clave in ("TH-03", "TH-04", "TH-05"):
        r = puntos.loc[clave]
        alcanzan = int(resumen.at[clave, "folds_alcanzan_recall"])
        partes.append(f"- **{clave}** · Recall nominal {r['objetivo_recall']:.0%} y efectivo {r['recall']:.2%}. "
                      f"Se detectaron {int(r['tp'])} fraudes y quedaron {int(r['fn'])} sin detectar. "
                      f"Precision {r['precision']:.2%}, {int(r['fp']):,} falsas alertas y {alcanzan}/5 folds en el objetivo.")
    incrementos_recall = incrementos.loc[incrementos["desde"].isin(["TH-03", "TH-04"])]
    partes.append("**Impacto incremental.** " + " ".join(
        f"De {r.desde} a {r.hasta} se detectaron {r.delta_tp:+d} fraudes con {r.delta_fp:+,d} falsas alertas "
        f"({r.fp_por_fraude_adicional:.2f} falsas alertas por fraude adicional)."
        for r in incrementos_recall.itertuples()
    ) + " La relación representa volumen operativo.")
    mejor_f2, mejor_recall, mejor_precision, mejor_fp = (resumen[f"{k}_std"].idxmin() for k in ("f2", "recall", "precision", "fp"))
    partes.append(
        f"**Estabilidad.** {mejor_f2} tuvo el menor desvío de F2 ({resumen.at[mejor_f2, 'f2_std']:.4f}). "
        f"Los menores desvíos de Recall, Precision y falsas alertas correspondieron a {mejor_recall}, "
        f"{mejor_precision} y {mejor_fp}, respectivamente. En TH-02, el F2 por fold varió de "
        f"{resumen.at['TH-02', 'f2_min']:.4f} (fold {int(resumen.at['TH-02', 'fold_f2_min'])}) a "
        f"{resumen.at['TH-02', 'f2_max']:.4f} (fold {int(resumen.at['TH-02', 'fold_f2_max'])}). "
        "La estabilidad se describe en los mismos folds usados para seleccionar el umbral."
    )
    iguales = [nombres for nombres, _, _, grupo in _grupos(puntos) if len(grupo) > 1]
    if iguales:
        partes.append("**Coincidencias operativas.** " + ", ".join(iguales) +
                      " comparten los recuentos y la matriz de confusión. El JSON conserva todos los criterios.")
    partes.append(
        "**Evaluación posterior.** TH-02 queda como punto principal. TH-01, TH-03, TH-04 y TH-05 quedan como escenarios "
        "secundarios. El umbral cambia la decisión binaria y su volumen de alertas. La discriminación, la calidad "
        "probabilística y los indicios de sobreajuste corresponden al mismo conjunto de probabilidades. Los niveles "
        "de Precision y Recall pueden variar al aplicar los umbrales al modelo definitivo."
    )
    return "\n\n".join(partes)


def _verificar_congelado(carpeta, fijo):
    archivo = carpeta / ARCHIVO_FIJO
    digest = sha_archivo(archivo)
    if _leer_json(archivo) != fijo or (carpeta / "thresholds_seleccionados.sha256").read_text(encoding="ascii").split()[0] != digest:
        raise RuntimeError("El JSON congelado o su hash difieren de la selección verificada.")
    return digest


def publicar(cliente, experimento, identidad, diseno, referencia, fijo, oof, barrido, puntos, detalle, resumen,
             incrementos, conclusiones):
    trabajo = Path(gettempdir()) / f"fraude-set8-{identidad[:16]}"
    trabajo.mkdir(parents=True, exist_ok=True)
    with bloquear(trabajo / "publicacion.lock"):
        run = _buscar(cliente, experimento, f"tags.`mlflow.runName` = '{NOMBRE_RUN}'")
        tags = TAGS | {"experiment_identity": identidad, "oof_csv_sha256": diseno["oof"]["csv_sha256"]}
        if run and any(run.data.tags.get(k) != v for k, v in tags.items()):
            raise RuntimeError("Existe un run del SET 8 con una identidad diferente.")
        if run and (run.info.status == "FINISHED" or run.data.tags.get("thresholds_frozen") == "true"):
            with TemporaryDirectory(prefix="fraude_set8_recuperar_") as tmp:
                carpeta = _descargar(cliente, run.info.run_id, GRUPO, tmp)
                digest = _verificar_congelado(carpeta, fijo)
            if run.data.tags.get("thresholds_frozen") != "true" or run.data.tags.get("thresholds_sha256") != digest:
                raise RuntimeError("El estado registrado del congelamiento difiere del artefacto.")
            if run.info.status != "FINISHED":
                cliente.set_terminated(run.info.run_id, status="FINISHED")
            return run.info.run_id, digest
        if run is None:
            run = cliente.create_run(experimento, run_name=NOMBRE_RUN, tags=tags)
        run_id = run.info.run_id
        with TemporaryDirectory(prefix="fraude_set8_informe_") as tmp:
            carpeta = Path(tmp)
            _escribir_json(carpeta / ARCHIVO_FIJO, fijo)
            digest = sha_archivo(carpeta / ARCHIVO_FIJO)
            (carpeta / "thresholds_seleccionados.sha256").write_text(f"{digest}  {ARCHIVO_FIJO}\n", encoding="ascii")
            _escribir_json(carpeta / "diseno.json", diseno)
            _escribir_json(carpeta / "metricas_historicas_trial035.json", referencia)
            barrido.to_csv(carpeta / "barrido_thresholds.zip", index=False, compression={
                "method": "zip", "archive_name": "barrido_thresholds.csv",
            })
            tabla = puntos.join(resumen, validate="one_to_one")
            for nombre, df in (("puntos_operativos", tabla), ("detalle_folds", detalle),
                               ("resumen_folds", resumen), ("impacto_incremental", incrementos)):
                df.to_csv(carpeta / f"{nombre}.csv", index=df.index.name is not None)
            for i, (_, cols) in enumerate(MATRICES, 1):
                tabla[list(cols)].rename(columns=cols).to_csv(carpeta / f"matriz_{i}.csv")
            conteos = []
            for clave, r in puntos.iterrows():
                for real, pred, m, denominador in (("Legítima", "Legítima", "tn", 227451),
                    ("Legítima", "Fraudulenta", "fp", 227451), ("Fraudulenta", "Legítima", "fn", 394),
                    ("Fraudulenta", "Fraudulenta", "tp", 394)):
                    conteos.append({"id": clave, "threshold": r["threshold"], "clase_real": real, "prediccion": pred,
                                    "recuento": int(r[m]), "porcentaje_por_clase": 100 * r[m] / denominador})
            pd.DataFrame(conteos).to_csv(carpeta / "confusiones_oof.csv", index=False)
            (carpeta / "conclusiones.md").write_text(conclusiones, encoding="utf-8")
            for nombre, fig in figuras(barrido, puntos, detalle, oof):
                fig.savefig(carpeta / f"{nombre}.png", dpi=145)
                plt.close(fig)
            publicar_archivos(cliente, run_id, GRUPO, carpeta, verificar=lambda ruta: _verificar_congelado(ruta, fijo))
        parametros = {"threshold_principal": fijo["principal"], "regla": fijo["regla"],
                      "thresholds_sha256": digest, "n_thresholds_barrido": str(len(barrido))}
        ahora = time_ns() // 1_000_000
        metricas = {f"{clave.replace('-', '_')}_{m}": float(r[m]) for clave, r in puntos.iterrows()
                    for m in ("threshold", "precision", "recall", "f2", "mcc", *RECUENTOS)}
        cliente.log_batch(run_id, params=[Param(k, v) for k, v in parametros.items() if k not in run.data.params],
                          metrics=[Metric(k, v, ahora, 0) for k, v in metricas.items() if k not in run.data.metrics])
        remoto = cliente.get_run(run_id)
        for k, esperado in metricas.items():
            np.testing.assert_allclose(remoto.data.metrics[k], esperado, rtol=1e-12, atol=1e-12, err_msg=k)
        if any(remoto.data.params.get(k) != v for k,v in parametros.items()):
            raise RuntimeError("MLflow no confirma los parámetros del congelamiento.")
        cliente.set_tag(run_id, "thresholds_sha256", digest)
        cliente.set_tag(run_id, "thresholds_frozen", "true")
        cliente.set_terminated(run_id, status="FINISHED")
        remoto = cliente.get_run(run_id)
        if remoto.info.status != "FINISHED" or remoto.data.tags.get("thresholds_frozen") != "true":
            raise RuntimeError("No se verificó el congelamiento en MLflow.")
        return run_id, digest
