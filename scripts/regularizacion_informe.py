"""Análisis pareado, interacción y figuras del SET 7."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display
from sklearn.metrics import precision_recall_curve

from early_stopping_informe import operativos_oof
from experimentos import figura_confusiones_oof
from overfitting_xgboost import TRIAL
from regularizacion_xgboost import ESTRUCTURA, MARGEN, PROFUNDIDADES, SUBSAMPLES, SUBSTAGE


ETAPAS = {"max_depth": "SET 7A", "subsample": "SET 7B", "combined": "SET 7C", "referencia": "Trial_035"}
COLORES = {"max_depth": "#386fa4", "subsample": "#da802d", "combined": "#26866a", "referencia": "#444444"}
COL_FOLD = ("train_pr_auc", "val_pr_auc", "pr_auc_gap", "val_f2_score", "val_mcc", "val_log_loss", "val_brier_score")
COL_INTERACCION = ("val_pr_auc_mean", "pr_auc_gap", "oof_f2_score", "oof_log_loss", "oof_brier_score")
COL_DELTAS = ("train_pr_auc_mean", "val_pr_auc_mean", "oof_pr_auc", "val_pr_auc_std", "oof_f2_score", "oof_mcc",
              "oof_log_loss", "oof_brier_score")
CRITERIOS = {
    "principal": "Brecha menor en media y mayoría de folds, PR-AUC media al menos igual, PR-AUC OOF dentro de 0,001 "
                 "y sin deterioro simultáneo de F2 y MCC ni de Log Loss y Brier.",
    "secundario": "PR-AUC media dentro de 0,001, brecha menor en media y mayoría de folds, desvío igual o menor, "
                  "Log Loss y Brier OOF inferiores.",
    "combinacion_principal": "Priorizar elegibilidad, luego brecha menor y mayor PR-AUC en cada barrido independiente.",
    "combinacion_alternativa": "Cambiar un solo factor si su ablación queda dentro de 0,001 de la elegida "
                              "y ofrece una mejora de brecha, dispersión o calidad probabilística.",
}


def _folds(ficha):
    d = ficha["folds"]
    if "fold" in d:
        d = d.set_index("fold")
    return d.assign(pr_auc_gap=d["train_pr_auc"] - d["val_pr_auc"])[list(COL_FOLD)]


def comparar(resultados, referencia, contexto, incluir_operativos=True):
    origen = referencia["config"]["hiperparametros"]
    ref = referencia["metricas"]
    base = _folds(referencia)
    filas = [{"experimento": TRIAL, "etapa": "referencia", "max_depth": origen["max_depth"], "subsample": origen["subsample"],
              **ref, "origen": "MLflow histórico", "estructura_disponible": False}]
    probabilidades = {TRIAL: referencia["oof"]}
    pares, resumen_folds = {}, []
    for exp, ficha in resultados.items():
        ef = ficha["efectiva"]["hiperparametros"]
        estructura = ficha["estructura"]
        info = {}
        if not estructura.empty:
            info = estructura[ESTRUCTURA].mean().to_dict() | estructura[ESTRUCTURA].std(ddof=1).add_suffix("_std").to_dict()
            info["profundidad_maxima_entre_folds"] = int(estructura["profundidad_maxima"].max())
        filas.append({"experimento": exp, "etapa": SUBSTAGE[exp], "max_depth": ef["max_depth"], "subsample": ef["subsample"],
                      **ficha["metricas"], **info, "origen": ficha["origen"], "estructura_disponible": not estructura.empty})
        probabilidades[exp] = ficha["oof"]
        delta = _folds(ficha) - base
        pares[exp] = delta
        brecha = delta["pr_auc_gap"].lt(0)
        pr = delta["val_pr_auc"].gt(0)
        mejor = delta["val_pr_auc"].idxmax()
        calibracion = delta["val_log_loss"].lt(0) & delta["val_brier_score"].lt(0)
        resumen_folds.append({
            "experimento": exp, "folds_brecha_menor": int(brecha.sum()), "folds_pr_auc_mayor": int(pr.sum()),
            "folds_pr_y_brecha_mejores": int((pr & brecha).sum()), "folds_probabilidades_mejores": int(calibracion.sum()),
            "folds_log_loss_mejor": int(delta["val_log_loss"].lt(0).sum()),
            "folds_brier_mejor": int(delta["val_brier_score"].lt(0).sum()),
            "fold_mas_favorable": int(mejor), **delta.mean().add_prefix("delta_").to_dict(),
            **delta.drop(mejor).mean().add_prefix("sin_fold_favorable_").to_dict(),
        })
    tabla = pd.DataFrame(filas).set_index("experimento")
    assert (tabla["oof_tn"] + tabla["oof_fp"]).eq(227451).all()
    assert (tabla["oof_tp"] + tabla["oof_fn"]).eq(394).all()
    tabla["reduccion_gap"] = ref["pr_auc_gap"] - tabla["pr_auc_gap"]
    tabla["reduccion_relativa_gap"] = tabla["reduccion_gap"] / ref["pr_auc_gap"]
    for clave in COL_DELTAS:
        tabla[f"delta_{clave}"] = tabla[clave] - ref[clave]
    medios = pd.DataFrame(resumen_folds).set_index("experimento")
    tabla = tabla.join(medios[["folds_brecha_menor", "folds_pr_auc_mayor"]], validate="one_to_one")
    menos_brecha = tabla["reduccion_gap"].gt(0) & tabla["folds_brecha_menor"].ge(3)
    deteccion = tabla["delta_oof_f2_score"].ge(0) | tabla["delta_oof_mcc"].ge(0)
    calibracion = tabla["delta_oof_log_loss"].le(0) | tabla["delta_oof_brier_score"].le(0)
    tabla["principal"] = (menos_brecha & tabla["delta_val_pr_auc_mean"].ge(0) &
                          tabla["delta_oof_pr_auc"].ge(-MARGEN) & deteccion & calibracion)
    tabla["secundario"] = (menos_brecha & tabla["delta_val_pr_auc_mean"].ge(-MARGEN) &
                           tabla["delta_val_pr_auc_std"].le(0) & tabla["delta_oof_log_loss"].lt(0) &
                           tabla["delta_oof_brier_score"].lt(0))
    tabla["escenario"] = np.select(
        [tabla["reduccion_gap"].gt(0) & tabla["delta_val_pr_auc_mean"].ge(0),
         tabla["reduccion_gap"].gt(0) & tabla["delta_val_pr_auc_mean"].lt(0),
         tabla["delta_val_pr_auc_mean"].gt(0)], ["A", "B", "D"], default="—",
    )
    operativos = pd.DataFrame()
    if incluir_operativos:
        operativos = operativos_oof(probabilidades, contexto["y"])
        tabla = tabla.join(operativos.pivot(index="experimento", columns="punto", values="recuento"),
                           validate="one_to_one")
    return tabla, probabilidades, operativos, pd.concat(pares, names=["experimento", "fold"]), medios


def _orden(tabla):
    return tabla.assign(brecha_menor=tabla["reduccion_gap"].gt(0)).sort_values(
        ["principal", "secundario", "brecha_menor", "val_pr_auc_mean", "oof_pr_auc", "reduccion_gap"],
        ascending=False, kind="stable",
    )


def elegir_combinaciones(tabla):
    ref = tabla.loc[TRIAL]
    depth = _orden(tabla.loc[list(PROFUNDIDADES)])
    sub = _orden(tabla.loc[list(SUBSAMPLES)])
    primera = (depth.index[0], sub.index[0])
    a, b = (tabla.loc[k] for k in primera)
    seleccion = {"EXP-72": {"max_depth": int(a["max_depth"]), "subsample": float(b["subsample"])}}
    justificacion = {"EXP-72": {"individuales": list(primera),
                     "motivo": "Combina las dos ablaciones mejor situadas para medir el efecto conjunto.",
                     "exploratoria": not bool((a["principal"] or a["secundario"]) and (b["principal"] or b["secundario"]))}}
    candidatas = []
    for eje, orden, otro in (("max_depth", depth, primera[1]), ("subsample", sub, primera[0])):
        base = orden.iloc[0]
        for exp, alternativa in orden.iloc[1:].iterrows():
            d = alternativa["val_pr_auc_mean"] - base["val_pr_auc_mean"]
            ventajas = [
                nombre for clave, nombre in (("pr_auc_gap", "brecha"), ("val_pr_auc_std", "variabilidad"),
                                              ("oof_log_loss", "Log Loss"), ("oof_brier_score", "Brier"))
                if alternativa[clave] < base[clave]
            ]
            if d >= -MARGEN and ventajas:
                pares = (exp, otro) if eje == "max_depth" else (otro, exp)
                candidatas.append((exp, pares, eje, d, ventajas))
    if candidatas:
        indices = [r[0] for r in candidatas]
        id_alt = _orden(tabla.loc[indices]).index[0]
        _, pares, eje, d, ventajas = next(r for r in candidatas if r[0] == id_alt)
        a, b = (tabla.loc[k] for k in pares)
        seleccion["EXP-73"] = {"max_depth": int(a["max_depth"]), "subsample": float(b["subsample"])}
        justificacion["EXP-73"] = {"individuales": list(pares), "exploratoria": True,
            "motivo": f"Cambia solo {eje}. Su ablación quedó a {d:+.6f} de PR-AUC y mejoró " + ", ".join(ventajas) + "."}
    else:
        justificacion["omitido"] = "Las alternativas individuales no ofrecieron un contraste dentro del margen y con una ventaja medible."
    pares_vistos = {tuple(p.items()) for p in seleccion.values()}
    assert len(pares_vistos) == len(seleccion)
    assert all(v["max_depth"] != ref["max_depth"] and v["subsample"] != ref["subsample"] for v in seleccion.values())
    return seleccion, justificacion


def contrastar(tabla, elecciones):
    registros = []
    for exp, decision in elecciones.items():
        if exp == "omitido":
            continue
        d, s = decision["individuales"]
        claves = list(COL_INTERACCION)
        base = tabla.loc[TRIAL, claves].astype(float)
        profundidad = tabla.loc[d, claves].astype(float)
        subsample = tabla.loc[s, claves].astype(float)
        conjunta = tabla.loc[exp, claves].astype(float)
        for clave, valor in (conjunta - profundidad - subsample + base).items():
            registros.append({"experimento": exp, "base_depth": d, "base_subsample": s, "metrica": clave,
                              "conjunta": conjunta[clave], "delta_vs_referencia": conjunta[clave] - base[clave],
                              "delta_vs_depth": conjunta[clave] - profundidad[clave],
                              "delta_vs_subsample": conjunta[clave] - subsample[clave], "interaccion": valor})
    return pd.DataFrame(registros)


def seleccionar(tabla):
    t = tabla.drop(index=TRIAL)
    aplicables = t.loc[t["principal"]] if t["principal"].any() else t.loc[t["secundario"]]
    elegido = _orden(aplicables).index[0] if len(aplicables) else TRIAL
    finalistas = [elegido] if elegido != TRIAL else []
    for eje in ("max_depth", "subsample", "combined"):
        etapa = t.loc[t["etapa"].eq(eje)]
        if len(etapa):
            finalistas.extend(_orden(etapa).index[:1])
    return elegido, list(dict.fromkeys([TRIAL, *finalistas]))


def concluir(tabla, medias, interacciones, elecciones, referencia, elegido):
    ref = tabla.loc[TRIAL]
    depth = tabla.loc[list(PROFUNDIDADES)]
    subsample = tabla.loc[list(SUBSAMPLES)]
    md, ms = (_orden(t).iloc[0] for t in (depth, subsample))
    pmin = depth.sort_values("max_depth").iloc[0]
    dprob = int((subsample["delta_oof_log_loss"].lt(0) & subsample["delta_oof_brier_score"].lt(0)).sum())
    desvio_sub = int(subsample["delta_val_pr_auc_std"].lt(0).sum())
    lvs = depth.sort_values("max_depth")["hojas_medias"].dropna()
    complejidad = (f"Las hojas medias por árbol fueron {lvs.iloc[0]:.2f} con profundidad 2 y {lvs.iloc[-1]:.2f} con profundidad 5."
                   if len(lvs) == len(depth) else "Las estadísticas de complejidad se muestran para los modelos por fold disponibles.")
    nonmono = subsample.sort_values("subsample")["val_pr_auc_mean"]
    monotona = nonmono.is_monotonic_increasing or nonmono.is_monotonic_decreasing
    mod_sub = "menos restrictivo" if ms["subsample"] > ref["subsample"] else "más restrictivo"
    principal = tabla.loc[elegido]
    set6 = referencia["set6"].drop(index=TRIAL)
    lider_es = set6.sort_values("val_pr_auc_mean", ascending=False).iloc[0]
    dentro = tabla.drop(index=TRIAL)["delta_val_pr_auc_mean"].ge(-MARGEN).sum()
    partes = [
        f"**Profundidad.** La brecha bajó en {int(depth['reduccion_gap'].gt(0).sum())}/4 configuraciones y la PR-AUC media "
        f"alcanzó o superó la referencia en {int(depth['delta_val_pr_auc_mean'].ge(0).sum())}/4. "
        f"{md.name} (profundidad {int(md['max_depth'])}) obtuvo PR-AUC {md['val_pr_auc_mean']:.6f} y brecha "
        f"{md['pr_auc_gap']:.6f}. {complejidad} En el extremo de profundidad 2, Train cambió "
        f"{pmin['delta_train_pr_auc_mean']:+.6f} y validación {pmin['delta_val_pr_auc_mean']:+.6f}. "
        + ("La caída de ambas es compatible con capacidad insuficiente en ese extremo."
           if pmin["delta_train_pr_auc_mean"] < 0 and pmin["delta_val_pr_auc_mean"] < -MARGEN else
           "La evaluación de ese extremo se interpreta junto con la detección OOF."),
        f"**Muestreo por ronda.** {ms.name}, subsample {ms['subsample']:.2f}, fue el mejor situado para combinar. "
        f"Es un muestreo {mod_sub} que el original de {ref['subsample']:.6f}. Su PR-AUC media fue "
        f"{ms['val_pr_auc_mean']:.6f}, su brecha {ms['pr_auc_gap']:.6f} y registró {int(ms['oof_tp'])} TP "
        f"y {int(ms['oof_fp'])} FP a 0,50. {desvio_sub}/4 configuraciones redujeron el desvío de PR-AUC y "
        f"{dprob}/4 mejoraron Log Loss y Brier OOF simultáneamente. "
        + ("La PR-AUC mostró una relación no monótona con subsample." if not monotona else
           "La relación observada entre subsample y PR-AUC fue monótona dentro de los valores probados."),
    ]
    for exp, decision in elecciones.items():
        if exp == "omitido":
            partes.append(f"**Combinación adicional.** {decision}")
            continue
        fila = tabla.loc[exp]
        p = medias.loc[exp]
        i = interacciones.loc[interacciones["experimento"].eq(exp)].set_index("metrica")
        d, s = decision["individuales"]
        contrastes = ", ".join(f"{nombre} {i.at[k, 'interaccion']:+.6f}" for k, nombre in (
            ("val_pr_auc_mean", "PR-AUC"), ("pr_auc_gap", "brecha"), ("oof_f2_score", "F2 OOF"),
            ("oof_log_loss", "Log Loss OOF"), ("oof_brier_score", "Brier OOF"),
        ))
        partes.append(
            f"- **{exp}** · profundidad {int(fila['max_depth'])} y subsample {fila['subsample']:.2f} "
            f"a partir de {d} y {s}. {decision['motivo']} La PR-AUC fue {fila['val_pr_auc_mean']:.6f} "
            f"y la brecha {fila['pr_auc_gap']:.6f}. Frente a las ablaciones, los Δ de PR-AUC fueron "
            f"{i.at['val_pr_auc_mean', 'delta_vs_depth']:+.6f} y {i.at['val_pr_auc_mean', 'delta_vs_subsample']:+.6f}. "
            f"Los contrastes de interacción fueron {contrastes}. La brecha bajó en {int(p['folds_brecha_menor'])}/5 folds "
            f"y, al retirar el más favorable, el Δ medio de PR-AUC fue {p['sin_fold_favorable_val_pr_auc']:+.6f}."
        )
    ganas = tabla.loc[tabla["reduccion_gap"].gt(0) & tabla["delta_val_pr_auc_mean"].ge(0)]
    texto_ganancia = (f"{ganas['reduccion_gap'].idxmax()} logró la mayor reducción con PR-AUC media al menos igual."
                      if not ganas.empty else "Las reducciones de brecha observadas coincidieron con pérdidas de PR-AUC media.")
    mejores = tabla.drop(index=TRIAL).sort_values("val_pr_auc_mean", ascending=False)
    mejor = mejores.iloc[0]
    partes.extend([
        f"**Decisión.** Se conserva **{elegido}** para la siguiente comparación. {dentro} configuraciones quedaron "
        f"dentro de la pérdida descriptiva máxima de {MARGEN:.3f}. {texto_ganancia} "
        f"El mejor resultado nuevo por PR-AUC media fue {mejor.name} ({mejor['val_pr_auc_mean']:.6f}), frente a "
        f"{lider_es.name} ({lider_es['val_pr_auc_mean']:.6f}) en Early Stopping. "
        f"La brecha del elegido fue {principal['pr_auc_gap']:.6f}.",
        f"**Detección y próximos contrastes.** {elegido} registró {int(principal['oof_tp'])} TP y {int(principal['oof_fp'])} FP "
        f"a 0,50. Sus diferencias de FP frente a Trial_035 a Recall ≥ 80 %, 90 % y 95 % fueron "
        + ", ".join(f"{principal[k] - ref[k]:+,.0f}" for k in ("recall80", "recall90", "recall95"))
        + ". La brecha residual permite plantear una evaluación dirigida de `gamma`, `min_child_weight`, "
        "`reg_alpha` o `reg_lambda`. fANOVA orientó el diseño y los contrastes de interacción describen "
        "estas particiones. Reutilizar los mismos folds para elegir configuraciones puede introducir sesgo de selección.",
    ])
    return "\n\n".join(partes)


MATRICES = (
    ("Discriminación y generalización", {
        "max_depth": "Profundidad configurada", "subsample": "Subsample", "train_pr_auc_mean": "Train PR-AUC",
        "val_pr_auc_mean": "Validación PR-AUC", "oof_pr_auc": "PR-AUC OOF", "val_average_precision_mean": "Average Precision media",
        "pr_auc_gap": "Brecha PR-AUC", "reduccion_relativa_gap": "Reducción relativa", "val_pr_auc_std": "Desvío PR-AUC",
    }, ("pr_auc_gap", "val_pr_auc_std")),
    ("Rendimiento y detección de fraudes · OOF", {
        "oof_roc_auc": "ROC-AUC", "oof_precision": "Precision", "oof_recall": "Recall", "oof_specificity": "Specificity",
        "oof_f1_score": "F1", "oof_f2_score": "F2", "oof_mcc": "MCC", "oof_balanced_accuracy": "Balanced Accuracy",
        "oof_tp": "TP", "oof_tn": "TN", "oof_fp": "FP", "oof_fn": "FN",
    }, ("oof_fp", "oof_fn")),
    ("Generalización operativa y probabilidades", {
        "recall80": "FP a Recall ≥ 80 %", "recall90": "FP a Recall ≥ 90 %", "recall95": "FP a Recall ≥ 95 %",
        "precision80": "TP a Precision ≥ 80 %", "precision90": "TP a Precision ≥ 90 %",
        "oof_log_loss": "Log Loss OOF", "oof_brier_score": "Brier OOF", "oof_probabilidad_media": "Probabilidad media OOF",
    }, ("recall80", "recall90", "recall95", "oof_log_loss", "oof_brier_score")),
    ("Complejidad y estabilidad", {
        "max_depth": "Profundidad configurada", "profundidad_maxima_entre_folds": "Profundidad efectiva máxima",
        "hojas_medias": "Hojas promedio por árbol", "nodos_medios": "Nodos promedio por árbol",
        "train_f2_score_mean": "Train F2", "val_f2_score_mean": "Validación F2", "f2_score_gap": "Brecha F2",
        "val_f2_score_std": "Desvío F2", "val_mcc_std": "Desvío MCC",
    }, ("hojas_medias", "nodos_medios", "f2_score_gap", "val_f2_score_std", "val_mcc_std")),
)


def panel_individual(tabla, clave):
    d = tabla.loc[tabla["etapa"].isin([clave, "referencia"])].sort_values(clave)
    x = d[clave].to_numpy()
    ref = tabla.at[TRIAL, clave]
    fig, ax = plt.subplots(1, 4, figsize=(15.1, 3.7), layout="constrained")
    ax[0].plot(x, d["train_pr_auc_mean"], "-o", label="Train", color="#386fa4")
    v, s = d["val_pr_auc_mean"].to_numpy(), d["val_pr_auc_std"].to_numpy()
    ax[0].plot(x, v, "-o", label="Validación", color="#da802d")
    ax[0].fill_between(x, v-s, v+s, color="#da802d", alpha=.15)
    ax[0].set_title("PR-AUC · media ± 1 desvío")
    ax[0].legend(fontsize=8)
    for a, c, titulo, escala in zip(ax[1:], ("pr_auc_gap", "reduccion_relativa_gap", "val_pr_auc_std"),
                                    ("Brecha PR-AUC", "Reducción relativa (%)", "Desvío de validación"),
                                    (1, 100, 1), strict=True):
        a.plot(x, d[c]*escala, "-o", color=COLORES[clave])
        a.set_title(titulo)
    for a in ax:
        a.axvline(ref, color="#555", ls=":", lw=.9)
        a.set_xlabel(clave)
        a.grid(alpha=.15)
    return fig


def panel_complejidad(tabla):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    d = tabla.loc[tabla["estructura_disponible"].eq(True)]
    for i, (exp, fila) in enumerate(d.iterrows()):
        for ax, metrica in zip(axes, ("pr_auc_gap", "val_pr_auc_mean"), strict=True):
            ax.scatter(fila["hojas_medias"], fila[metrica], color=COLORES[fila["etapa"]],
                       s=26+10*fila["profundidad_arbol_media"], alpha=.8)
            ax.annotate(exp, (fila["hojas_medias"], fila[metrica]), xytext=(4, (i % 3-1)*8),
                        textcoords="offset points", fontsize=8)
    for ax, titulo in zip(axes, ("Brecha PR-AUC", "Validación PR-AUC"), strict=True):
        ax.set(title=titulo, xlabel="Hojas promedio por árbol", ylabel=titulo)
        ax.margins(x=.16)
        ax.grid(alpha=.15)
    fig.suptitle("Complejidad efectiva · tamaño del punto según profundidad media por árbol")
    return fig


def curva_pr(probabilidades, y, nombres):
    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    for exp in nombres:
        precision, recall, _ = precision_recall_curve(y, probabilidades[exp], drop_intermediate=True)
        ax.plot(recall, precision, label=exp, lw=1.6)
    ax.axhline(y.mean(), color="gray", ls=":", label="Prevalencia")
    ax.set(title="Curvas Precision–Recall OOF", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(fontsize=8)
    return fig


def panel_resultados(tabla, probabilidades, y, finalistas):
    fig, ax = plt.subplots(figsize=(9.4, 4.7), layout="constrained")
    ref = tabla.loc[TRIAL]
    for etapa, d in tabla.groupby("etapa", sort=False):
        ax.scatter(d["pr_auc_gap"], d["val_pr_auc_mean"], color=COLORES[etapa], label=ETAPAS[etapa])
        for i, (exp, fila) in enumerate(d.iterrows()):
            ax.annotate(exp, (fila["pr_auc_gap"], fila["val_pr_auc_mean"]), xytext=(3,(i%3-1)*9),
                        textcoords="offset points", fontsize=8)
    ax.axvline(ref["pr_auc_gap"], color="#555", ls=":")
    ax.axhline(ref["val_pr_auc_mean"], color="#555", ls=":")
    ax.axhline(ref["val_pr_auc_mean"]-MARGEN, color="#987536", ls="--", label="Margen descriptivo")
    ax.axvspan(tabla["pr_auc_gap"].min()*.95, ref["pr_auc_gap"], color="#dcefdc", alpha=.22, zorder=-1)
    ax.set(title="Discriminación frente a brecha", xlabel="Brecha PR-AUC", ylabel="PR-AUC media de validación")
    ax.legend(fontsize=8, ncol=2)
    yield "discriminacion_frente_brecha", fig
    fig, axes = plt.subplots(1, 2, figsize=(12.1, 4), layout="constrained")
    for ax, c, titulo in zip(axes, ("oof_log_loss", "oof_brier_score"), ("Log Loss OOF", "Brier OOF"), strict=True):
        ax.bar(tabla.index, tabla[c], color=tabla["etapa"].map(COLORES))
        ax.set_title(titulo)
        ax.tick_params(axis="x", labelrotation=38)
    yield "calidad_probabilistica", fig
    yield "precision_recall_finalistas", curva_pr(probabilidades, y, finalistas)
    yield "confusiones_finalistas", figura_confusiones_oof(tabla.loc[finalistas].rename_axis("algoritmo").reset_index(), por_fila=4)


def mostrar_detalles(operativos, medias, contrastes):
    cols = ["experimento", "criterio", "objetivo", "threshold", "precision", "recall", "tp", "fp", "fn"]
    for etiqueta, t in (("Puntos operativos efectivos", operativos[cols]),
                        ("Análisis pareado y exclusión del fold más favorable", medias),
                        ("Contrastes descriptivos de interacción", contrastes)):
        display(HTML(f"<details><summary>{etiqueta}</summary>" + t.to_html(float_format=lambda x: f"{x:.6g}",
                                                                          na_rep="Inalcanzable") + "</details>"))
