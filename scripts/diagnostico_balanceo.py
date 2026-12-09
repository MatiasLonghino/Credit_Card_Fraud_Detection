"""Diagnóstico de balanceo sobre el protocolo histórico de validación."""

import hashlib
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display
from sklearn.metrics import precision_recall_curve
from threadpoolctl import threadpool_limits

from experimentos import (calcular_metricas, configuracion_efectiva, entrenar_modelo, figura_confusiones_oof,
                          json_canonico, probabilidad_positiva, sha_archivo, validar_modelo)
from registro_mlflow import ARTEFACTOS, _leer_json
from remuestreo import medir_remuestreo


ESTRATEGIAS = ("Baseline", "RUS 0.10", "RUS 1.00", "SMOTE 0.50", "SMOTE 1.00", "SMOTE 0.05 + RUS 1.00")
RECALL_OBJETIVO = (.75, .80, .85, .90, .95)
PRECISION_OBJETIVO = (.70, .80, .90, .95)


def _estrategia(config):
    balanceo = config["balanceo"]
    metodo, params = balanceo["metodo"], balanceo["params"]
    if metodo == "none":
        return ESTRATEGIAS[0]
    if metodo == "smote_rus":
        smote, rus = (p["params"]["sampling_strategy"] for p in params["pasos"])
        return f"SMOTE {smote:.2f} + RUS {rus:.2f}"
    nombre = "SMOTE" if metodo == "smote" else "RUS"
    return f"{nombre} {params['sampling_strategy']:.2f}"


def consolidar_diagnostico(evidencia, catalogo, contexto):
    esperados = {f"EXP-{i:02}" for i in range(1, 49)}
    if set(evidencia) != esperados or len({r["run_id"] for r in evidencia.values()}) != len(esperados):
        raise ValueError(f"Faltan runs únicos para {sorted(esperados - evidencia.keys())}.")
    bases = {r["configuracion"]["algorithm"]: r["configuracion"] for r in evidencia.values()
             if r["configuracion"]["balanceo"]["metodo"] == "none"}
    comparables = ("constructor", "hiperparametros", "preprocesamiento", "versiones", "datos",
                   "opciones", "code_sha256", "feature_selection", "tuning")
    y = contexto["y"]
    legitimas, fraudes = int(y.eq(0).sum()), int(y.eq(1).sum())
    filas, folds = [], []
    for exp, r in evidencia.items():
        cfg, medidas, auditoria = (r[k] for k in ("configuracion", "metricas", "auditoria"))
        modelo = cfg["algorithm"]
        if any(json_canonico(cfg[k]) != json_canonico(bases[modelo][k]) for k in comparables):
            raise ValueError(f"{exp} difiere de su Baseline en el protocolo o en el estimador.")
        if r["folds"]["fold"].tolist() != list(range(1, len(contexto["folds"]) + 1)):
            raise ValueError(f"Folds ausentes o fuera de orden en {exp}.")
        if (medidas["oof_tn"] + medidas["oof_fp"], medidas["oof_tp"] + medidas["oof_fn"]) != (legitimas, fraudes):
            raise ValueError(f"{exp} no cubre las clases originales en OOF.")
        estrategia = _estrategia(cfg)
        if auditoria is None:
            if estrategia != "Baseline":
                raise ValueError(f"Falta la auditoría de {exp}.")
            conservadas, reales, sinteticas = legitimas, fraudes, 0
        else:
            refit = auditoria.loc[auditoria["fold"].eq("refit")].iloc[-1]
            conservadas = int(refit["legitimas_despues"])
            reales = int(refit.get("fraudes_reales", refit["fraudes_despues"]))
            sinteticas = int(refit.get("fraudes_sinteticos", 0))
        nombre = catalogo[modelo]["nombre"]
        filas.append({
            "experiment_id": exp, "run_id": r["run_id"], "Modelo": nombre, "Estrategia": estrategia,
            "legitimas_originales": legitimas, "legitimas_retenidas": conservadas,
            "legitimas_eliminadas_pct": 100 * (legitimas - conservadas) / legitimas,
            "fraudes_reales": reales, "fraudes_sinteticos": sinteticas, "reales": conservadas + reales,
            "sinteticos_pct": 100 * sinteticas / (reales + sinteticas), "sinteticos_por_real": sinteticas / reales,
            "filas_refit": conservadas + reales + sinteticas, "fpr": medidas["oof_fp"] / legitimas,
            "fnr": medidas["oof_fn"] / fraudes, **medidas,
        })
        folds.append(r["folds"].assign(experiment_id=exp, Modelo=nombre, Estrategia=estrategia))
    tabla = pd.DataFrame(filas).sort_values(["val_pr_auc_mean", "experiment_id"], ascending=[False, True])
    if not tabla.groupby("Modelo")["Estrategia"].agg(set).map(lambda x: x == set(ESTRATEGIAS)).all():
        raise ValueError("Cobertura incompleta por algoritmo.")
    return tabla.reset_index(drop=True), pd.concat(folds, ignore_index=True)


def recuperar_evidencia(cliente, experimentos, contexto):
    """Lee artefactos pequeños, verifica sus huellas y conserva una ficha por run."""
    evidencia = {}
    for exp, id_run in experimentos.items():
        try:
            evidencia[exp] = _recuperar_run(cliente, exp, id_run, contexto)
        except Exception as error:
            raise RuntimeError(f"Evidencia histórica incompleta o incompatible en {exp}.") from error
        print(f"{exp} · evidencia histórica verificada", flush=True)
    return evidencia


def _recuperar_run(cliente, exp, id_run, contexto):
    run = cliente.get_run(id_run)
    if run.info.status != "FINISHED" or run.data.tags.get("test_evaluado") != "false":
        raise ValueError("Se esperaba un run finalizado y evaluado sobre Train.")
    with TemporaryDirectory(prefix="fraude_evidencia_") as tmp:
        def descargar(nombre):
            return Path(cliente.download_artifacts(id_run, f"{ARTEFACTOS}/{nombre}", dst_path=tmp))

        manifiesto = _leer_json(descargar("sha256.json"))

        def verificar(nombre):
            ruta = descargar(nombre)
            if sha_archivo(ruta) != manifiesto[nombre]:
                raise ValueError(f"Falló la verificación SHA-256 de {nombre}.")
            return ruta

        configuracion = _leer_json(verificar("configuracion.json"))
        identidad = hashlib.sha256(json_canonico(configuracion).encode()).hexdigest()
        if (configuracion["experiment_id"] != exp or identidad != run.data.tags["experiment_identity"]
                or json_canonico(configuracion["datos"]) != json_canonico(contexto["metadatos"])
                or json_canonico(configuracion["opciones"]) != json_canonico(contexto["opciones"])):
            raise ValueError("Datos, folds o configuración distintos del protocolo histórico.")
        registro = _leer_json(verificar("registro.json"))
        metricas = registro["metricas"]
        if registro["parametros"] != run.data.params or metricas.keys() != run.data.metrics.keys():
            raise ValueError("El registro y el artefacto difieren.")
        np.testing.assert_allclose(list(metricas.values()), [run.data.metrics[k] for k in metricas],
                                   rtol=1e-12, atol=1e-12)
        folds = pd.read_csv(verificar("folds.csv"))
        matriz = pd.read_csv(verificar("confusion_oof.csv"), index_col=0).to_numpy()
        np.testing.assert_array_equal(
            matriz, [[metricas["oof_tn"], metricas["oof_fp"]], [metricas["oof_fn"], metricas["oof_tp"]]],
        )
        auditoria = pd.read_csv(verificar("remuestreo.csv"), dtype={"fold": str}) if "remuestreo.csv" in manifiesto else None
        archivos_oof = [nombre for nombre in manifiesto
                        if "oof" in nombre.lower() and any(t in nombre.lower() for t in ("prob", "pred"))
                        and Path(nombre).suffix.lower() not in (".png", ".svg", ".jpg")]
        probabilidades = None
        if "probabilidades_oof.npy" in archivos_oof:
            probabilidades = np.load(verificar("probabilidades_oof.npy"), allow_pickle=False)
            verificar_oof(probabilidades, metricas, contexto)
        return {
            "run_id": id_run, "configuracion": configuracion, "metricas": metricas, "folds": folds,
            "auditoria": auditoria, "archivos_oof": archivos_oof, "probabilidades": probabilidades,
        }


def verificar_oof(probabilidades, metricas, contexto):
    opciones = contexto["opciones"]
    calculadas = calcular_metricas(contexto["y"], probabilidades, opciones["umbral"], opciones["beta"])
    for clave, valor in calculadas.items():
        atol = 0 if clave in {"tp", "tn", "fp", "fn"} else 1e-10
        np.testing.assert_allclose(valor, metricas[f"oof_{clave}"], rtol=0, atol=atol, err_msg=f"OOF {clave}")


def reconstruir_oof(config, catalogo, contexto, historico):
    efectiva = configuracion_efectiva(config, catalogo, contexto)
    if any(json_canonico(valor) != json_canonico(historico["configuracion"].get(clave))
           for clave, valor in efectiva.items()):
        raise ValueError(f"{config['id']} tiene una configuración o versión distinta de la registrada.")
    folds, oof, _ = validar_modelo(config, catalogo, contexto)
    columnas = [c for c in folds if not c.endswith("_time")]
    np.testing.assert_allclose(folds[columnas], historico["folds"][columnas], rtol=0, atol=1e-10,
                               err_msg=f"Folds históricos de {config['id']}")
    verificar_oof(oof, historico["metricas"], contexto)
    return oof


def _mostrar(figura):
    display(figura)
    plt.close(figura)


def _paneles(titulo, filas=4, columnas=2, alto=3.1, **kwargs):
    figura, ejes = plt.subplots(filas, columnas, figsize=(15, filas * alto), layout="constrained", **kwargs)
    figura.suptitle(titulo)
    return figura, ejes.flat


def graficar_generalizacion(tabla, folds):
    grupos = list(tabla.groupby("Modelo"))
    orden_fold = {n: v for n, v in enumerate(np.linspace(-.065, .065, 5), start=1)}
    for metrica, etiqueta in (("pr_auc", "PR-AUC"), ("f2_score", "F2")):
        fig, ejes = _paneles(f"{etiqueta} de Train y validación por fold · puntos individuales y medias", sharey=True)
        for ax, (modelo, grupo) in zip(ejes, grupos, strict=True):
            medios = grupo.set_index("Estrategia").loc[list(ESTRATEGIAS)]
            observados = folds.loc[folds["Modelo"].eq(modelo)]
            x = np.arange(len(ESTRATEGIAS))
            for particion, color, offset in (("train", "tab:blue", -.13), ("val", "tab:orange", .13)):
                puntos = observados["Estrategia"].map(dict(zip(ESTRATEGIAS, x, strict=True)))
                ax.scatter(puntos + offset + observados["fold"].map(orden_fold),
                           observados[f"{particion}_{metrica}"], alpha=.45, s=17, color=color)
                ax.plot(x + offset, medios[f"{particion}_{metrica}_mean"], "o-", color=color,
                        label="Train" if particion == "train" else "Validación")
            ax.set(title=modelo, ylim=(0, 1.03), xticks=x, xticklabels=["Base", "RUS .10", "RUS 1", "SMOTE .50",
                                                                       "SMOTE 1", "Híbrido"])
            ax.grid(alpha=.2)
        figura_eje = fig.axes[0]
        figura_eje.legend(loc="lower left", fontsize=8)
        _mostrar(fig)
    fig, ejes = _paneles("Brechas Train − validación por estrategia", sharey=True)
    for ax, (modelo, grupo) in zip(ejes, grupos, strict=True):
        g = grupo.set_index("Estrategia").loc[list(ESTRATEGIAS)]
        g[["pr_auc_gap", "f2_score_gap"]].rename(columns={"pr_auc_gap": "PR-AUC", "f2_score_gap": "F2"}).plot.bar(
            ax=ax, legend=ax is fig.axes[0], rot=20, width=.75,
        )
        ax.axhline(0, color="gray", lw=.8)
        ax.set(title=modelo, xlabel="")
    _mostrar(fig)


def graficar_remuestreo(tabla):
    analisis = [
        ("RUS · legítimas conservadas", 100 * tabla["legitimas_retenidas"] / tabla["legitimas_originales"],
         (ESTRATEGIAS[0], ESTRATEGIAS[1], ESTRATEGIAS[2], ESTRATEGIAS[5]),
         {"val_pr_auc_mean": "PR-AUC validación", "oof_fp": "FP OOF", "oof_precision": "Precision OOF",
          "oof_recall": "Recall OOF", "pr_auc_gap": "Gap PR-AUC", "f2_score_gap": "Gap F2"},
         "Legítimas conservadas (%)"),
        ("SMOTE · composición de la clase fraudulenta", tabla["sinteticos_pct"],
         (ESTRATEGIAS[0], *ESTRATEGIAS[3:]),
         {"val_pr_auc_mean": "PR-AUC validación", "val_f2_score_mean": "F2 validación", "pr_auc_gap": "Gap PR-AUC",
          "f2_score_gap": "Gap F2", "oof_fp": "FP OOF", "oof_fn": "FN OOF"},
         "Fraudes sintéticos (%)"),
    ]
    for titulo, x, estrategias, metricas, etiqueta in analisis:
        fig, ejes = _paneles(titulo, filas=2, columnas=3, alto=3.6)
        for ax, (columna, nombre) in zip(ejes, metricas.items(), strict=True):
            for modelo, grupo in tabla.loc[tabla["Estrategia"].isin(estrategias)].groupby("Modelo"):
                g = grupo.assign(x=x.loc[grupo.index]).sort_values("x")
                ax.plot(g["x"], g[columna], "o-", ms=3, lw=1, label=modelo)
            ax.set(title=nombre, xlabel=etiqueta)
            ax.grid(alpha=.2)
        fig.axes[0].legend(fontsize=7)
        _mostrar(fig)


def puntos_operativos(y, probabilidades, umbrales=None):
    """Evalúa cortes con la regla probabilidad >= umbral, sin separar empates."""
    y, prob = np.asarray(y, dtype=int), np.asarray(probabilidades, dtype=float)
    valores = np.unique(np.r_[0., .5, 1., prob] if umbrales is None else np.asarray(umbrales, dtype=float))
    orden = np.argsort(prob, kind="stable")[::-1]
    scores = prob[orden]
    finales = np.r_[np.flatnonzero(scores[1:] != scores[:-1]) + 1, len(scores)] if len(scores) else np.empty(0, dtype=int)
    grupos = np.searchsorted(-scores[finales - 1], -valores, side="right")
    tp = np.r_[0, np.cumsum(y[orden])[finales - 1]][grupos]
    fp = np.r_[0, finales][grupos] - tp
    fn, tn = int(y.sum()) - tp, len(y) - int(y.sum()) - fp

    def cociente(a, b):
        return np.divide(a, b, out=np.zeros(len(valores)), where=b != 0)

    precision = cociente(tp, tp + fp)
    recall, especificidad = cociente(tp, tp + fn), cociente(tn, tn + fp)
    return pd.DataFrame({
        "threshold": valores, "tp": tp, "tn": tn, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
        "specificity": especificidad, "f1": cociente(2 * tp, 2 * tp + fp + fn),
        "f2": cociente(5 * tp, 5 * tp + fp + 4 * fn),
        "mcc": cociente(tp * tn - fp * fn, np.sqrt((tp + fp).astype(float) * (tp + fn) * (tn + fp) * (tn + fn))),
        "balanced_accuracy": (recall + especificidad) / 2, "fpr": 1 - especificidad, "fnr": 1 - recall,
    })


def _igualar(puntos, metrica, objetivos):
    recall = metrica == "recall"
    criterios = ["fp", "tp", "threshold"] if recall else ["tp", "fp", "threshold"]
    orden = puntos.loc[puntos["tp"].add(puntos["fp"]).gt(0)].sort_values(
        criterios, ascending=[recall, not recall, False],
    )
    filas = []
    for objetivo in objetivos:
        viables = orden.loc[orden[metrica].ge(objetivo)]
        fila = viables.iloc[0].to_dict() if not viables.empty else {}
        filas.append({"criterio": metrica, "objetivo": objetivo, **fila})
    return filas


def analizar_probabilidades(tabla, y, probabilidades):
    resumen, equivalencias, detalles = [], [], {}
    y = np.asarray(y, dtype=int)
    prevalencia = y.mean()
    for r in tabla.itertuples(index=False):
        exp = r.experiment_id
        if exp not in probabilidades:
            continue
        prob = probabilidades[exp]
        puntos = puntos_operativos(y, prob)
        rec = _igualar(puntos, "recall", RECALL_OBJETIVO)
        pre = _igualar(puntos, "precision", PRECISION_OBJETIVO)
        equivalencias.extend({"experiment_id": exp, **fila} for fila in [*rec, *pre])
        operacion = puntos.loc[puntos["threshold"].eq(.5)].iloc[0]
        np.testing.assert_array_equal(operacion[["tn", "fp", "fn", "tp"]], [r.oof_tn, r.oof_fp, r.oof_fn, r.oof_tp])
        resumen.append({"experiment_id": exp, "brier": np.mean((prob - y) ** 2), "prob_media": prob.mean(),
                        "prob_media_legitimas": prob[y == 0].mean(), "prob_media_fraudes": prob[y == 1].mean(),
                        "sesgo_medio": prob.mean() - prevalencia})
        precision, recall, _ = precision_recall_curve(y, prob, drop_intermediate=True)
        bordes = np.unique(np.quantile(prob, np.linspace(0, 1, 11)))
        bins = np.searchsorted(bordes[1:-1], prob, side="right")
        calibracion = pd.DataFrame({"bin": bins, "p": prob, "y": y}).groupby("bin").agg(
            media=("p", "mean"), frecuencia=("y", "mean"), cantidad=("p", "size"), fraudes=("y", "sum"),
        )
        umbrales = np.arange(201) / 200
        visual = np.searchsorted(puntos["threshold"].to_numpy(), umbrales, side="left")
        curva_umbrales = puntos.iloc[visual].assign(threshold=umbrales)
        detalles[exp] = {"pr": (recall, precision), "calibracion": calibracion, "umbrales": curva_umbrales,
                         "hist": np.histogram(prob, bins=np.linspace(0, 1, 21))[0],
                         "hist_legitimas": np.histogram(prob[y == 0], bins=np.linspace(0, 1, 21))[0],
                         "hist_fraudes": np.histogram(prob[y == 1], bins=np.linspace(0, 1, 21))[0]}
    cols_resumen = ["experiment_id", "brier", "prob_media", "prob_media_legitimas", "prob_media_fraudes", "sesgo_medio"]
    cols_puntos = ["experiment_id", "criterio", "objetivo", "threshold", "precision", "recall", "tp", "tn",
                   "fp", "fn", "f1", "f2", "mcc", "specificity", "balanced_accuracy", "fpr", "fnr"]
    return pd.DataFrame(resumen, columns=cols_resumen), pd.DataFrame(equivalencias, columns=cols_puntos), detalles


def _series_por_modelo(tabla, detalles):
    colores = dict(zip(ESTRATEGIAS, plt.get_cmap("tab10").colors[:6], strict=True))
    for modelo, grupo in tabla.groupby("Modelo"):
        filas = grupo.set_index("Estrategia").loc[list(ESTRATEGIAS)].reset_index()
        yield modelo, [(r, detalles[r.experiment_id], colores[r.Estrategia]) for r in filas.itertuples(index=False)
                       if r.experiment_id in detalles]


def graficar_probabilidades(tabla, detalles, prevalencia):
    fig, ejes = _paneles("Curvas Precision–Recall OOF · punto operativo en 0,50", sharex=True, sharey=True)
    for ax, (modelo, series) in zip(ejes, _series_por_modelo(tabla, detalles), strict=True):
        ax.axhline(prevalencia, ls=":", color="gray", label="Prevalencia observada")
        for r, datos, color in series:
            ax.plot(*datos["pr"], color=color, lw=1.35,
                    label=f"{r.Estrategia} · PR-AUC {r.oof_pr_auc:.3f} · AP {r.oof_average_precision:.3f}")
            ax.scatter(r.oof_recall, r.oof_precision, color=color, s=22, zorder=4)
        ax.set(title=modelo, xlabel="Recall", ylabel="Precision", xlim=(0, 1.01), ylim=(0, 1.02))
        ax.legend(fontsize=6, loc="lower left")
    _mostrar(fig)

    fig, ejes = _paneles("Calibración OOF por cuantiles · la diagonal indica coincidencia", sharex=True, sharey=True)
    notas = []
    for ax, (modelo, series) in zip(ejes, _series_por_modelo(tabla, detalles), strict=True):
        ax.plot([0, 1], [0, 1], color="gray", ls=":")
        ax.scatter(prevalencia, prevalencia, marker="x", color="black", s=25)
        for r, datos, color in series:
            c = datos["calibracion"]
            ax.plot(c["media"], c["frecuencia"], "o-", color=color, ms=3, label=r.Estrategia)
            detalle = " · ".join(f"q{i + 1} media {v.media:.4f}, frecuencia {v.frecuencia:.4f}, "
                                 f"n={v.cantidad}, fraudes={v.fraudes}" for i, v in enumerate(c.itertuples()))
            notas.append(f"<li>{escape(modelo)} · {escape(r.Estrategia)} · {escape(detalle)}</li>")
        ax.set(title=modelo, xlabel="Probabilidad media", ylabel="Frecuencia observada",
               xlim=(0, 1.01), ylim=(0, 1.01))
        ax.set_xscale("symlog", linthresh=.001)
        ax.set_yscale("symlog", linthresh=.001)
    if detalles:
        fig.axes[0].legend(fontsize=7)
    _mostrar(fig)
    if notas:
        display(HTML("<details><summary>Observaciones y fraudes por intervalo de calibración</summary>"
                     f"<ul>{''.join(notas)}</ul></details>"))

    bordes = np.linspace(0, 1, 21)
    for clave, etiqueta in (("hist", "Todas las transacciones"), ("hist_legitimas", "Legítimas"), ("hist_fraudes", "Fraudes")):
        fig, ejes = _paneles(f"Distribución OOF de probabilidades · {etiqueta}", sharex=True, sharey=True)
        for ax, (modelo, series) in zip(ejes, _series_por_modelo(tabla, detalles), strict=True):
            for r, datos, color in series:
                ax.stairs(datos[clave] / datos[clave].sum(), bordes, lw=1.2, color=color, label=r.Estrategia)
            ax.set(title=modelo, xlabel="Probabilidad de fraude", ylabel="Proporción por intervalo",
                   xlim=(0, 1), ylim=(0, 1))
            ax.set_yscale("symlog", linthresh=.001)
        if detalles:
            fig.axes[0].legend(fontsize=7)
        _mostrar(fig)

    fig, ejes = _paneles("Probabilidad asignada a fraudes · promedio frente a frecuencia real", sharey=True)
    for ax, (modelo, series) in zip(ejes, _series_por_modelo(tabla, detalles), strict=True):
        ax.axhline(prevalencia, color="black", ls=":", label="Prevalencia real")
        for r, _, color in series:
            ax.scatter(ESTRATEGIAS.index(r.Estrategia), r.prob_media, color=color, label=r.Estrategia)
        ax.set(title=modelo, ylabel="Probabilidad media", xticks=np.arange(6),
               xticklabels=["Base", "RUS .10", "RUS 1", "SMOTE .50", "SMOTE 1", "Híbrido"])
        ax.set_yscale("symlog", linthresh=.001)
    _mostrar(fig)


def graficar_umbrales(tabla, detalles, equivalencias):
    for variables, nombre, cuenta in [
        (("precision", "recall"), "Precision y Recall", False), (("f1", "f2"), "F1 y F2", False),
        (("mcc",), "MCC", False), (("fp", "fn"), "Falsos positivos y falsos negativos", True),
    ]:
        fig, ejes = _paneles(f"Umbrales OOF · {nombre} · línea punteada en 0,50", sharex=True, sharey=True)
        for ax, (modelo, series) in zip(ejes, _series_por_modelo(tabla, detalles), strict=True):
            ax.axvline(.5, color="gray", ls=":")
            for r, datos, color in series:
                puntos = datos["umbrales"]
                for i, variable in enumerate(variables):
                    ax.plot(puntos["threshold"], puntos[variable], color=color, ls="-" if i == 0 else "--",
                            lw=1.15, label=r.Estrategia if i == 0 else None)
            ax.set(title=modelo, xlabel="Threshold", ylabel=variables[0] if len(variables) == 1 else
                   f"{variables[0]} continua / {variables[1]} discontinua")
            if cuenta:
                ax.set_yscale("symlog")
        if detalles:
            fig.axes[0].legend(fontsize=7)
        _mostrar(fig)

    for criterio, respuesta, objetivos in (("recall", "fp", RECALL_OBJETIVO), ("precision", "tp", PRECISION_OBJETIVO)):
        fig, ejes = _paneles(f"Comparación al mismo {criterio} mínimo · {respuesta.upper()} alcanzables",
                             sharex=True, sharey=True)
        for ax, (modelo, series) in zip(ejes, _series_por_modelo(tabla, detalles), strict=True):
            for r, _, color in series:
                puntos = equivalencias.loc[equivalencias["experiment_id"].eq(r.experiment_id)
                                            & equivalencias["criterio"].eq(criterio)]
                ax.plot(100 * puntos["objetivo"], puntos[respuesta], "o-", color=color, ms=3, label=r.Estrategia)
            ax.set(title=modelo, xticks=100 * np.array(objetivos), xlabel=f"{criterio} objetivo (%)",
                   ylabel=respuesta.upper())
            if respuesta == "fp":
                ax.set_yscale("symlog")
        if detalles:
            fig.axes[0].legend(fontsize=7)
        _mostrar(fig)

    comparaciones = []
    for exp in ("EXP-09", "EXP-10", "EXP-15", "EXP-32"):
        if exp not in detalles:
            continue
        r = tabla.loc[tabla["experiment_id"].eq(exp)].iloc[0]
        comparaciones.append({"algoritmo": f"{exp} · 0,50", **{f"oof_{k}": r[f"oof_{k}"] for k in ("tn", "fp", "fn", "tp")}})
        alternativa = equivalencias.loc[equivalencias["experiment_id"].eq(exp)
                                        & equivalencias["criterio"].eq("recall") & equivalencias["objetivo"].eq(.8)]
        if not alternativa.empty and pd.notna(alternativa.iloc[0]["threshold"]):
            alternativa = alternativa.iloc[0]
            comparaciones.append({"algoritmo": f"{exp} · Recall ≥80 %\n{alternativa['threshold']:.6g}",
                                  **{f"oof_{k}": alternativa[k] for k in ("tn", "fp", "fn", "tp")}})
    if comparaciones:
        _mostrar(figura_confusiones_oof(pd.DataFrame(comparaciones), por_fila=2))
    notas = []
    for exp, filas in equivalencias.groupby("experiment_id", sort=False):
        puntos = []
        for p in filas.itertuples(index=False):
            objetivo = f"{p.criterio} ≥ {p.objetivo:.0%}"
            if pd.isna(p.threshold):
                puntos.append(f"<li>{objetivo} · No alcanzable</li>")
                continue
            puntos.append(
                f"<li>{objetivo} · umbral {p.threshold:.12g} · Precision {p.precision:.2%} · Recall {p.recall:.2%} · "
                f"TP {p.tp:.0f} · FP {p.fp:.0f} · FN {p.fn:.0f} · F2 {p.f2:.4f} · MCC {p.mcc:.4f}</li>",
            )
        notas.append(f"<details><summary>{escape(exp)}</summary><ul>{''.join(puntos)}</ul></details>")
    if notas:
        display(HTML("<details><summary>Detalle de los puntos operativos alcanzables</summary>"
                     f"{''.join(notas)}</details>"))


APRENDIZAJE_IDS = ("EXP-01", "EXP-15", "EXP-09", "EXP-07", "EXP-05", "EXP-19", "EXP-27", "EXP-35", "EXP-32")
TAMANOS = (.10, .25, .50, .75, 1.)


def curva_aprendizaje(config, catalogo, contexto, historico):
    X, y = contexto["X"], contexto["y"]
    opciones = contexto["opciones"]
    semilla, hilos, umbral, beta = (opciones[k] for k in ("semilla", "hilos", "umbral", "beta"))
    medidas = ("pr_auc", "f2_score")
    filas = []
    for fold, (train, val) in enumerate(contexto["folds"], start=1):
        rng = np.random.default_rng([semilla, fold])
        clases = [rng.permutation(train[y.iloc[train].to_numpy() == clase]) for clase in (0, 1)]
        for fraccion in TAMANOS:
            elegidas = np.sort(np.concatenate([c[:max(1, round(len(c) * fraccion))] for c in clases]))
            fila = {"experiment_id": config["id"], "fold": fold, "fraccion": fraccion, "filas_reales": len(elegidas)}
            if fraccion == 1:
                historicas = historico["folds"].set_index("fold").loc[fold]
                auditoria = historico["auditoria"]
                fila["filas_efectivas"] = len(train)
                if auditoria is not None:
                    etapa = auditoria.loc[auditoria["fold"].eq(str(fold))].iloc[-1]
                    fila["filas_efectivas"] = int(etapa["legitimas_despues"] + etapa["fraudes_despues"])
                fila.update({f"{p}_{m}": historicas[f"{p}_{m}"] for p in ("train", "val") for m in medidas})
            else:
                balanceo = config.get("balanceo")
                etapas = balanceo if isinstance(balanceo, (list, tuple)) else [balanceo]
                for etapa in etapas:
                    if etapa and etapa["metodo"] == "smote":
                        if y.iloc[elegidas].sum() <= etapa["params"]["k_neighbors"]:
                            raise ValueError(f"{config['id']} fold {fold} tiene pocos fraudes para SMOTE.")
                print(f"{config['id']} · aprendizaje · fold {fold} · {fraccion:.0%}", flush=True)
                with medir_remuestreo() as registros:
                    modelo, _ = entrenar_modelo(config, catalogo, X.iloc[elegidas], y.iloc[elegidas], hilos)
                fila["filas_efectivas"] = (registros[-1]["legitimas_despues"] + registros[-1]["fraudes_despues"]
                                         if registros else len(elegidas))
                with threadpool_limits(limits=hilos):
                    for nombre, indices in (("train", elegidas), ("val", val)):
                        prob = probabilidad_positiva(modelo, X.iloc[indices])
                        metricas = calcular_metricas(y.iloc[indices], prob, umbral, beta)
                        fila.update({f"{nombre}_{m}": metricas[m] for m in medidas})
            filas.append(fila)
    return pd.DataFrame(filas)


def graficar_aprendizaje(aprendizaje, tabla):
    for metrica, etiqueta in (("pr_auc", "PR-AUC"), ("f2_score", "F2")):
        fig, ejes = _paneles(f"Curvas de aprendizaje · {etiqueta} · media y desvío", filas=3, columnas=3, sharey=True)
        for ax, exp in zip(ejes, APRENDIZAJE_IDS, strict=True):
            g = aprendizaje.loc[aprendizaje["experiment_id"].eq(exp)]
            r = tabla.loc[tabla["experiment_id"].eq(exp)].iloc[0]
            etiqueta_x = "Filas originales"
            if not g.empty:
                campos = ["filas_reales", "filas_efectivas", f"train_{metrica}", f"val_{metrica}"]
                agregado = g.groupby("fraccion")[campos].agg(["mean", "std"])
                x = agregado["filas_reales"]["mean"]
                for particion, nombre in (("train", "Train"), ("val", "Validación")):
                    m = agregado[f"{particion}_{metrica}"]
                    ax.plot(x, m["mean"], "o-", label=nombre)
                    ax.fill_between(x, m["mean"] - m["std"], m["mean"] + m["std"], alpha=.18)
                efectivos = " / ".join(f"{v:,.0f}".replace(",", ".") for v in agregado["filas_efectivas"]["mean"])
                etiqueta_x += f"\nFilas efectivas medias {efectivos}"
            else:
                ax.text(.5, .5, "Sin ajustes verificados", ha="center", transform=ax.transAxes)
            ax.set(title=f"{exp} · {r['Modelo']}\n{r['Estrategia']}", xlabel=etiqueta_x, ylim=(0, 1.05))
            ax.xaxis.label.set_size(8)
        if fig.axes[0].lines:
            fig.axes[0].legend(fontsize=8)
        _mostrar(fig)
