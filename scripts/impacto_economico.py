"""Impacto económico descriptivo de Trial_035 en las predicciones del SET 9."""

from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from time import time_ns

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlflow.entities import Metric, Param
from matplotlib.ticker import PercentFormatter

from evaluacion_final_xgboost import RUN_TRIAL, SHA_THRESHOLDS, UMBRAL
from experimentos import calcular_metricas, huella_indices
from optuna_registro import _buscar, _descargar, publicar_archivos
from optuna_xgboost import bloquear, huella
from overfitting_xgboost import _archivos_verificados
from registro_mlflow import _escribir_json, _leer_json, sha_archivo


RUN_SET9 = "25a6c0e0c5e645ada55e3f1c49311e57"
NOMBRE_RUN = "Economic_Impact_Trial035_TH02"
FUENTE = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
GRUPO = "impacto_economico"
UM = "u. m."
COLORES = {"TP": "#386fa4", "FN": "#d47924", "TN": "#6c839b", "FP": "#995b86"}


def recuperar_test(cliente, experimento, ruta_csv):
    run = cliente.get_run(RUN_SET9)
    tags = run.data.tags
    esperados = {"reference_run_id": RUN_TRIAL, "primary_threshold": "TH-02", "test_evaluado": "true",
                 "final_evaluation": "true", "thresholds_frozen": "true", "thresholds_sha256": SHA_THRESHOLDS}
    if (run.info.experiment_id != experimento or run.info.status != "FINISHED"
            or any(tags.get(k) != v for k, v in esperados.items())):
        raise RuntimeError("El run de origen no coincide con la evaluación definitiva de Trial_035.")
    with TemporaryDirectory(prefix="fraude_impacto_referencia_") as tmp:
        nombres = ("test_predictions.csv", "thresholds_seleccionados.json", "configuracion_final.json")
        archivos = _archivos_verificados(cliente, RUN_SET9, "set9", nombres, Path(tmp) / "set9")
        fijo_ruta = archivos["thresholds_seleccionados.json"]
        fijo = _leer_json(fijo_ruta)
        umbral = next(x["threshold"] for x in fijo["thresholds"] if x["id"] == "TH-02")
        if (sha_archivo(fijo_ruta) != SHA_THRESHOLDS or fijo["principal"] != "TH-02" or umbral != UMBRAL
                or fijo["run_id_trial"] != RUN_TRIAL):
            raise RuntimeError("El artefacto de umbrales congelados difiere de TH-02.")
        ruta_pred = archivos["test_predictions.csv"]
        digest_pred = sha_archivo(ruta_pred)
        pred = pd.read_csv(ruta_pred, float_precision="round_trip")
        meta = _leer_json(archivos["configuracion_final.json"])["modelo_congelado"]["datos"]
    if list(pred) != ["observacion", "clase_real", "probabilidad_fraude"] or len(pred) != meta["filas_test"]:
        raise RuntimeError("El CSV no tiene el esquema o tamaño de Test.")
    obs = pred["observacion"]
    p = pred["probabilidad_fraude"]
    if (not pd.api.types.is_integer_dtype(obs) or not obs.is_unique or huella_indices(obs) != meta["test_sha256"]
            or not np.isfinite(p).all() or not p.between(0, 1).all()):
        raise RuntimeError("Los índices o probabilidades de Test no coinciden con el registro.")
    if sha_archivo(ruta_csv) != meta["dataset_sha256"]:
        raise RuntimeError("El CSV original cambió respecto del dataset de la evaluación definitiva.")
    origen = pd.read_csv(ruta_csv, usecols=["Time", "Amount", "Class"], float_precision="round_trip")
    datos = pred.join(origen, on="observacion", validate="one_to_one")
    if (not np.array_equal(datos["clase_real"], datos.pop("Class")) or not np.isfinite(datos[["Time", "Amount"]]).all().all()
            or datos["Amount"].lt(0).any() or datos["clase_real"].value_counts().to_dict() != {0: 56864, 1: 98}):
        raise RuntimeError("El cruce con Time, Amount y Class originales no superó la validación.")
    y, p = datos["clase_real"], datos["probabilidad_fraude"]
    m = calcular_metricas(y, p, umbral, 2)
    np.testing.assert_array_equal([m[k] for k in ("tp", "tn", "fp", "fn")], [83, 56846, 18, 15])
    for local, registrado in (("precision", "test_TH02_precision"), ("recall", "test_TH02_recall"),
                              ("f2_score", "test_TH02_f2"), ("pr_auc", "test_pr_auc"), ("roc_auc", "test_roc_auc")):
        np.testing.assert_allclose(m[local], run.data.metrics[registrado], rtol=0, atol=1e-12, err_msg=registrado)
    datos["clase_predicha"] = p.ge(umbral).astype(int)
    datos["categoria"] = np.select([y.eq(1) & p.ge(umbral), y.eq(1), p.ge(umbral)], ["TP", "FN", "FP"], default="TN")
    referencia = {"modelo": "Trial_035", "run_id_modelo": RUN_TRIAL, "run_id_set9": RUN_SET9, "umbral_id": "TH-02",
                  "threshold": umbral, "predicciones": "set9/test_predictions.csv", "predicciones_sha256": digest_pred,
                  "thresholds_sha256": SHA_THRESHOLDS, "dataset_sha256": meta["dataset_sha256"],
                  "test_sha256": meta["test_sha256"], "fuente_moneda": FUENTE, "unidad": "unidades monetarias"}
    return datos[["observacion", "Time", "Amount", "clase_real", "probabilidad_fraude", "clase_predicha", "categoria"]], m, referencia


def _ratio(a, b):
    return float(a / b) if b else np.nan


def analizar(datos, metricas):
    grupos = datos.groupby("categoria")["Amount"]
    montos = grupos.sum()
    tp, tn, fp, fn = (float(montos[k]) for k in ("TP", "TN", "FP", "FN"))
    matriz = pd.DataFrame([[tn, fp], [fn, tp]], index=pd.Index(["Legítima", "Fraudulenta"], name="clase_real"),
                          columns=pd.Index(["Legítima", "Fraudulenta"], name="prediccion"))
    normalizada = matriz.div(matriz.sum(axis=1), axis=0)
    np.testing.assert_allclose(matriz.to_numpy().sum(), datos["Amount"].sum(), rtol=0, atol=1e-7)
    contexto = datos.groupby("clase_real")["Amount"].agg(["size", "sum", "mean", "median", "min", "max"])
    contexto.index = ["Legítima", "Fraudulenta"]
    contexto.columns = ["Transacciones", "Importe", "Promedio", "Mediana", "Mínimo", "Máximo"]
    orden = ["Fraudes detectados", "Fraudes no detectados", "Alertas correctas", "Falsas alertas", "Clasificación correcta"]
    comparacion = pd.DataFrame({
        "Por transacciones": [metricas["recall"], metricas["fn"]/(metricas["fn"]+metricas["tp"]), metricas["precision"],
                              metricas["fp"]/(metricas["fp"]+metricas["tn"]), metricas["accuracy"]],
        "Por importe monetario": [_ratio(tp,tp+fn), _ratio(fn,tp+fn), _ratio(tp,tp+fp), _ratio(fp,tn+fp),
                                  _ratio(tn+tp,tn+tp+fp+fn)],
    }, index=orden)
    alertas = metricas["tp"] + metricas["fp"]
    indicadores = {
        "Importe total analizado": tp+tn+fp+fn, "Importe legítimo total": tn+fp, "Importe fraudulento total": tp+fn,
        "Proporción del importe asociada a fraude": _ratio(tp+fn,tp+tn+fp+fn), "Importe potencialmente protegido": tp,
        "Importe fraudulento no detectado": fn, "Recall monetario": _ratio(tp,tp+fn),
        "Precision monetaria": _ratio(tp,tp+fp), "Tasa de pérdida residual": _ratio(fn,tp+fn),
        "Importe legítimo incorrectamente alertado": fp, "Importe promedio por falsa alerta": grupos.mean()["FP"],
        "Importe máximo de una falsa alerta": grupos.max()["FP"], "Proporción del importe legítimo alertado": _ratio(fp,tn+fp),
        "Falsas alertas por fraude detectado": _ratio(metricas["fp"],metricas["tp"]),
        "Importe fraudulento detectado por alerta": _ratio(tp,alertas), "Importe fraudulento detectado por falsa alerta": _ratio(tp,metricas["fp"]),
        "Importe promedio de fraude detectado": grupos.mean()["TP"], "Importe promedio de fraude no detectado": grupos.mean()["FN"],
        "Relación importe detectado / no detectado": _ratio(tp,fn),
        "Exposición sin intervención": tp+fn, "Exposición residual hipotética": fn,
        "Reducción potencial de exposición": tp, "Proporción de reducción potencial de exposición": _ratio(tp,tp+fn),
        "Costo máximo teórico de revisión por alerta": _ratio(tp,alertas),
    }
    fraude = datos.loc[datos["clase_real"].eq(1)].copy()
    mayores = fraude.sort_values(["Amount", "observacion"], ascending=[False, True]).head(10)
    mayores_tp = mayores["categoria"].eq("TP")
    indicadores["Detecciones entre los diez mayores fraudes"] = int(mayores_tp.sum())
    indicadores["Proporción cubierta del importe de los diez mayores fraudes"] = _ratio(
        mayores.loc[mayores_tp, "Amount"].sum(), mayores["Amount"].sum(),
    )
    rangos, cortes = pd.qcut(fraude["Amount"], 3, labels=False, retbins=True, duplicates="drop")
    if len(cortes) != 4:
        raise RuntimeError("No se pudieron obtener tres rangos de importe distintos.")
    fraude["segmento"] = rangos.map({0:"Bajo", 1:"Medio", 2:"Alto"})
    fraude["detectado"] = fraude["categoria"].eq("TP")
    fraude["protegido"] = fraude["Amount"].where(fraude["detectado"], 0)
    segmentos = fraude.groupby("segmento", sort=False).agg(
        Fraudes=("detectado","size"), Detectados=("detectado","sum"), Total=("Amount","sum"), Protegido=("protegido","sum"),
    ).loc[["Bajo","Medio","Alto"]]
    segmentos.insert(0, "Desde", cortes[:-1])
    segmentos.insert(1, "Hasta", cortes[1:])
    segmentos["No detectados"] = segmentos["Fraudes"] - segmentos["Detectados"]
    segmentos["Expuesto"] = segmentos["Total"] - segmentos["Protegido"]
    segmentos["Recall"] = segmentos["Detectados"] / segmentos["Fraudes"]
    segmentos["Recall monetario"] = segmentos["Protegido"] / segmentos["Total"].replace(0,np.nan)
    omisiones = fraude.loc[~fraude["detectado"], datos.columns].sort_values(["Amount","observacion"], ascending=[False,True])
    omisiones = omisiones.reset_index(drop=True).rename_axis("Puesto")
    omisiones.index += 1
    omisiones["Proporción residual acumulada"] = omisiones["Amount"].cumsum() / fn
    for n in (3,5):
        indicadores[f"Proporción residual concentrada en los {n} mayores FN"] = _ratio(omisiones["Amount"].head(n).sum(),fn)
    pareto = pd.DataFrame([{"Puestos por importe": f"{a}–{b}", "Importe": omisiones.iloc[a-1:b]["Amount"].sum()}
                           for a,b in ((1,3),(4,5),(6,10),(11,15))]).set_index("Puestos por importe")
    pareto["Proporción acumulada"] = pareto["Importe"].cumsum()/fn
    ejecutivo = pd.Series(indicadores, name="Resultado").to_frame()
    return {"indicadores": indicadores, "ejecutivo": ejecutivo, "contexto": contexto, "matriz": matriz,
            "normalizada": normalizada, "comparacion": comparacion, "segmentos": segmentos, "omisiones": omisiones, "pareto": pareto}


def conclusiones(a):
    i, s = a["indicadores"], a["segmentos"]
    c = a["comparacion"]
    diferencia = 100*(i["Recall monetario"] - c.at["Fraudes detectados", "Por transacciones"])
    mayor = s.loc["Alto"]
    peor = s["Recall monetario"].idxmin().lower()
    return "\n\n".join([
        f"**Cobertura económica.** De {i['Importe fraudulento total']:,.2f} u. m. fraudulentas, TH-02 detectó "
        f"{i['Importe potencialmente protegido']:,.2f} u. m. y dejó expuestas {i['Importe fraudulento no detectado']:,.2f} u. m. "
        f"El Recall monetario fue {i['Recall monetario']:.2%}, frente a {c.at['Fraudes detectados', 'Por transacciones']:.2%} "
        f"por operaciones ({diferencia:+.2f} puntos porcentuales). La exposición residual fue {i['Tasa de pérdida residual']:.2%}.",
        f"**Importe y concentración.** El fraude detectado promedió {i['Importe promedio de fraude detectado']:,.2f} u. m. "
        f"y el omitido {i['Importe promedio de fraude no detectado']:,.2f} u. m. En el tercil alto, el modelo detectó "
        f"{int(mayor['Detectados'])} de {int(mayor['Fraudes'])} operaciones y cubrió {mayor['Recall monetario']:.2%} del importe. "
        f"Detectó {i['Detecciones entre los diez mayores fraudes']} de los diez fraudes de mayor importe, que representan el "
        f"{i['Proporción cubierta del importe de los diez mayores fraudes']:.2%} del dinero de ese grupo. "
        f"El rango {peor} tuvo el menor Recall monetario. Los tres y cinco FN más altos concentraron "
        f"{i['Proporción residual concentrada en los 3 mayores FN']:.2%} y "
        f"{i['Proporción residual concentrada en los 5 mayores FN']:.2%} de la exposición residual.",
        f"**Alertas y clientes legítimos.** Las 18 falsas alertas abarcaron {i['Importe legítimo incorrectamente alertado']:,.2f} u. m. "
        f"({i['Proporción del importe legítimo alertado']:.4%} del importe legítimo). La Precision monetaria fue "
        f"{i['Precision monetaria']:.2%}, frente a {c.at['Alertas correctas', 'Por transacciones']:.2%} por operaciones. "
        f"Cada alerta representó {i['Importe fraudulento detectado por alerta']:,.2f} u. m. detectadas. "
        "El importe legítimo alertado mide el volumen sometido a revisión.",
        f"**Valor potencial y límites.** Con prevención completa de los fraudes detectados, el costo de revisión de equilibrio "
        f"sería {i['Costo máximo teórico de revisión por alerta']:,.2f} u. m. por alerta, bajo el supuesto de que la revisión "
        "sea el único costo. El beneficio neto requeriría medir prevención efectiva, costo por alerta, fricción de los falsos "
        "positivos, implementación y mantenimiento. Las cifras describen solo la muestra reservada y cuantifican exposición "
        "potencial. La moneda de Amount queda sin confirmar.",
    ])


def figuras(datos, a):
    fig, ax = plt.subplots(figsize=(6.9, 4.3), layout="constrained")
    ax.imshow(a["normalizada"], cmap="Blues", vmin=0, vmax=1)
    for fila, col in np.ndindex((2, 2)):
        valor = a["normalizada"].iat[fila, col]
        ax.text(col, fila, f"{a['matriz'].iat[fila,col]:,.2f} {UM}\n{valor:.2%}", ha="center", va="center",
                color="white" if valor > .6 else "#15314c")
    ax.set(xticks=[0,1], xticklabels=a["matriz"].columns, yticks=[0,1], yticklabels=a["matriz"].index,
           xlabel="Predicción", ylabel="Clase real", title="Confusión monetaria · importe y porcentaje por clase real")
    yield "confusion_monetaria", fig

    i = a["indicadores"]
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.1), layout="constrained")
    for ax, tit, labels, valores in (
        (axs[0], "Importe fraudulento en Test", ["Detectado", "No detectado"],
         [i["Importe potencialmente protegido"], i["Importe fraudulento no detectado"]]),
        (axs[1], "Exposición en el escenario teórico", ["Sin intervención", "Residual"],
         [i["Exposición sin intervención"], i["Exposición residual hipotética"]]),
    ):
        barras = ax.bar(labels, valores, color=[COLORES["TP"],COLORES["FN"]])
        ax.bar_label(barras, fmt="%.2f", padding=3)
        ax.set(title=tit, ylabel=UM, ylim=(0,max(valores)*1.16))
        ax.grid(axis="y", alpha=.15)
    yield "deteccion_y_exposicion", fig

    fig, axs = plt.subplots(1, 2, figsize=(10.6, 3.8), layout="constrained")
    c = a["comparacion"]
    for ax, etiqueta, titulo in zip(axs, ["Fraudes detectados","Alertas correctas"], ["Recall","Precision"], strict=True):
        barras = ax.bar(["Por operaciones","Por importe"], c.loc[etiqueta], color=["#6c839b",COLORES["TP"]])
        ax.bar_label(barras, labels=[f"{x:.2%}" for x in c.loc[etiqueta]],padding=3)
        ax.set(title=titulo,ylim=(0,1.08))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    yield "rendimiento_monetario_vs_operaciones", fig

    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.2), layout="constrained")
    b = axs[0].boxplot([datos.loc[datos["categoria"].eq(k),"Amount"] for k in ("TP","FN")],
                       tick_labels=["Detectados","No detectados"], showfliers=False, patch_artist=True)
    for caja,k in zip(b["boxes"],["TP","FN"],strict=True):
        caja.set_facecolor(COLORES[k])
        caja.set_alpha(.45)
    axs[0].set(title="Distribución de importes fraudulentos", ylabel=UM)
    axs[0].set_yscale("symlog",linthresh=1)
    s = a["segmentos"]
    x = np.arange(len(s))
    axs[1].bar(x-.18,s["Recall"],.36,color="#6c839b",label="Por operaciones")
    axs[1].bar(x+.18,s["Recall monetario"],.36,color=COLORES["TP"],label="Por importe")
    axs[1].set(title="Recall por tercil de importe",xticks=x,xticklabels=s.index,ylim=(0,1.07))
    axs[1].yaxis.set_major_formatter(PercentFormatter(1))
    axs[1].legend(fontsize=8)
    yield "importes_y_segmentos", fig

    fig, ax = plt.subplots(figsize=(8.0, 4.3), layout="constrained")
    z = a["pareto"]
    ax.bar(z.index,z["Importe"],color=COLORES["FN"])
    ax.set(title="Pareto agrupado de la exposición residual",xlabel="Puestos del ranking de FN",ylabel=f"Importe · {UM}")
    ax2 = ax.twinx()
    ax2.plot(z.index,z["Proporción acumulada"],"-o",color=COLORES["TP"])
    ax2.set(ylim=(0,1.08),ylabel="Participación acumulada")
    ax2.yaxis.set_major_formatter(PercentFormatter(1))
    yield "pareto_residual", fig


def publicar(cliente, experimento, referencia, a, datos, texto):
    identidad = huella({"version": 1, "referencia": referencia, "segmentacion": "terciles con empates juntos"})
    carpeta = Path(gettempdir()) / f"fraude-impacto-{identidad[:16]}"
    carpeta.mkdir(parents=True, exist_ok=True)
    tags = {"stage": "economic_impact", "reference_trial": "Trial_035", "reference_run_id": RUN_SET9,
            "model_run_id": RUN_TRIAL, "primary_threshold": "TH-02", "experiment_identity": identidad,
            "test_predictions_sha256": referencia["predicciones_sha256"]}
    with bloquear(carpeta / "publicacion.lock"):
        run = _buscar(cliente, experimento, f"tags.`mlflow.runName` = '{NOMBRE_RUN}'")
        if run and any(run.data.tags.get(k) != v for k,v in tags.items()):
            raise RuntimeError("Existe un run de impacto económico con otra identidad.")
        if run and run.info.status == "FINISHED":
            with TemporaryDirectory(prefix="fraude_impacto_verificar_") as tmp:
                copia = _descargar(cliente,run.info.run_id,GRUPO,tmp)
                if _leer_json(copia/"referencia.json") != referencia or _leer_json(copia/"indicadores.json") != a["indicadores"]:
                    raise RuntimeError("El informe registrado difiere de las referencias o los indicadores calculados.")
            return run.info.run_id
        if run is None:
            run = cliente.create_run(experimento,run_name=NOMBRE_RUN,tags=tags)
        rid = run.info.run_id
        with TemporaryDirectory(prefix="fraude_impacto_informe_") as tmp:
            salida = Path(tmp)
            _escribir_json(salida/"referencia.json",referencia)
            _escribir_json(salida/"indicadores.json",a["indicadores"])
            (salida/"conclusiones.md").write_text(texto,encoding="utf-8")
            for nombre in ("ejecutivo","contexto","matriz","normalizada","comparacion","segmentos","pareto"):
                a[nombre].to_csv(salida/f"{nombre}.csv")
            for nombre, fig in figuras(datos,a):
                fig.savefig(salida/f"{nombre}.png",dpi=140)
                plt.close(fig)
            publicar_archivos(cliente,rid,GRUPO,salida)
        ahora = time_ns()//1_000_000
        claves = {"fraude_total":"Importe fraudulento total", "importe_protegido":"Importe potencialmente protegido",
                  "importe_residual":"Importe fraudulento no detectado", "recall_monetario":"Recall monetario",
                  "precision_monetaria":"Precision monetaria", "tasa_residual":"Tasa de pérdida residual",
                  "importe_legitimo_alertado":"Importe legítimo incorrectamente alertado",
                  "costo_maximo_teorico_alerta":"Costo máximo teórico de revisión por alerta"}
        cliente.log_batch(rid,params=[Param(k,v) for k,v in {"threshold":repr(UMBRAL),"unidad":referencia["unidad"]}.items()],
                          metrics=[Metric(k,float(a["indicadores"][v]),ahora,0) for k,v in claves.items()])
        remoto = cliente.get_run(rid)
        for k,v in claves.items():
            np.testing.assert_allclose(remoto.data.metrics[k],a["indicadores"][v],rtol=1e-12,atol=1e-12)
        cliente.set_terminated(rid,status="FINISHED")
        if cliente.get_run(rid).info.status != "FINISHED":
            raise RuntimeError("El informe económico no quedó verificado.")
        return rid
