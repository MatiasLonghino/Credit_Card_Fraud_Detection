"""Comparaciones, figuras y conclusiones del Test reservado."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display
from sklearn.metrics import precision_recall_curve, roc_curve

from evaluacion_final_xgboost import BINARIAS, SCORES, UMBRAL
from experimentos import figura_confusiones_oof


TRES = ["Train completo", "OOF", "Test"]
COLORES = {"Train completo": "#8894a0", "OOF": "#386fa4", "Test": "#c56524"}
SCORES_ES = dict(zip(SCORES, ["PR-AUC", "Average Precision", "ROC-AUC", "Log Loss", "Brier", "Probabilidad media",
                            "Prevalencia real", "Sesgo medio"], strict=True))
BINARIAS_ES = dict(zip(BINARIAS, ["Precision", "Recall", "Specificity", "Accuracy", "Balanced Accuracy", "F1", "F2",
                                "MCC", "FPR", "FNR"], strict=True))


def calibracion(y, prob):
    d = pd.DataFrame({"clase": np.asarray(y), "probabilidad": prob})
    d["intervalo"] = pd.qcut(d["probabilidad"], q=20, duplicates="drop")
    return (d.groupby("intervalo", observed=True)
            .agg(observaciones=("clase", "size"), fraudes=("clase", "sum"), probabilidad_media=("probabilidad", "mean"),
                 proporcion_real=("clase", "mean"), score_min=("probabilidad", "min"), score_max=("probabilidad", "max"))
            .reset_index())


def errores(particiones, p):
    y = np.asarray(particiones["y_test"], dtype=int)
    base = particiones["X_test"][["Amount", "Time"]].copy()
    base["probabilidad"] = p
    base["grupo"] = np.select([(y == 1) & (p >= UMBRAL), y == 1, p >= UMBRAL], ["TP", "FN", "FP"], default="TN")
    filas = []
    orden = ["TP", "TN", "FP", "FN"]
    for grupo, datos in base.groupby("grupo"):
        for campo in ("probabilidad", "Amount", "Time"):
            s = datos[campo]
            filas.append({"grupo": grupo, "variable": campo, "n": len(s), "min": s.min(), "p25": s.quantile(.25),
                          "mediana": s.median(), "p75": s.quantile(.75), "max": s.max(), "media": s.mean(),
                          "suma": s.sum() if campo == "Amount" else np.nan})
    tp, fn, fp = (base.loc[base["grupo"].eq(k)] for k in ("TP", "FN", "FP"))
    zonas = {"fn_proximos": int(fn["probabilidad"].ge(.9*UMBRAL).sum()),
             "fn_muy_bajos": int(fn["probabilidad"].le(.5*UMBRAL).sum()),
             "fp_proximos": int(fp["probabilidad"].lt(1.1*UMBRAL).sum()),
             "fp_confianza_alta": int(fp["probabilidad"].ge(.9).sum()),
             "monto_tp": float(tp["Amount"].sum()), "monto_fn": float(fn["Amount"].sum()),
             "monto_total_fraudes": float(base.loc[y == 1, "Amount"].sum()),
             "fraccion_fraudes_menos_001": float((p[y == 1] < .01).mean())}
    return base, pd.DataFrame(filas).assign(grupo=lambda d: pd.Categorical(d["grupo"], orden, ordered=True)
                                           ).sort_values("grupo", kind="stable"), zonas


def impacto(tabla, ref):
    anterior = ref["antecedentes"]["set8"]["impacto_incremental.csv"]
    filas = []
    for r in anterior.itertuples():
        a, b = tabla.loc[r.desde], tabla.loc[r.hasta]
        dt, df = int(b["tp"]-a["tp"]), int(b["fp"]-a["fp"])
        filas.append({"desde": r.desde, "hasta": r.hasta, "delta_tp_test": dt, "delta_fp_test": df,
                      "delta_alertas_test": int(b["alertas"]-a["alertas"]), "fp_por_fraude_adicional_test": df/dt if dt > 0 else np.nan,
                      "fp_por_fraude_adicional_oof": r.fp_por_fraude_adicional})
    return pd.DataFrame(filas)


def evolucion(ref, general):
    filas = []
    for etiqueta, id_ in (("XGBoost inicial", "EXP-15"), ("Escalado completo · SMOTE 0,50", "EXP-50"),
                          ("SMOTE 0,005 · k=5", "EXP-51"), ("Trial_035 · SET 4–8", "Trial_035")):
        m = ref["metricas"] if id_ == "Trial_035" else ref["anteriores"][id_]["metricas"]
        filas.append({"hito": etiqueta, "experimento": id_, "val_pr_auc": m.get("val_pr_auc_mean"),
                      "pr_auc_gap": m.get("pr_auc_gap"), "oof_pr_auc": m.get("oof_pr_auc"),
                      "oof_log_loss": m.get("oof_log_loss"), "oof_brier_score": m.get("oof_brier_score")})
    filas.append({"hito": "Test definitivo", "experimento": "Trial_035", "test_pr_auc": general.at["Test", "pr_auc"],
                  "test_log_loss": general.at["Test", "log_loss"], "test_brier_score": general.at["Test", "brier_score"]})
    return pd.DataFrame(filas)


def matrices(general, test, ci):
    test_keys = {"threshold": "Threshold", **{k: BINARIAS_ES[k] for k in ("precision", "recall", "f1", "f2", "mcc")},
                 "tp": "TP", "tn": "TN", "fp": "FP", "fn": "FN", "alertas": "Alertas", "fraccion_alertada": "% alertado"}
    principal = ci.loc[ci["id"].isin(["TH-02", "Scores"])].set_index("metrica").drop(columns="id")
    principal = principal.rename(index=SCORES_ES | BINARIAS_ES)
    return [
        ("Discriminación y calidad probabilística", general[SCORES].rename(columns=SCORES_ES).T),
        ("Operación con TH-02", general[BINARIAS].rename(columns=BINARIAS_ES).T),
        ("Umbrales congelados en Test", test[list(test_keys)].rename(columns=test_keys).T),
        ("Bootstrap estratificado de Test", principal.rename(columns={"puntual": "Puntual", "media_bootstrap": "Media Bootstrap",
            "std_bootstrap": "Desvío", "inferior_95": "Límite 2,5 %", "superior_95": "Límite 97,5 %", "amplitud": "Amplitud"})),
    ]


def mostrar_matrices(pares):
    for titulo, tabla in pares:
        formato = tabla.map(lambda x: "—" if pd.isna(x) else f"{x:.6f}")
        for k in tabla.index.intersection(["TP", "TN", "FP", "FN"]):
            n = 98 if k in {"TP", "FN"} else 56864
            formato.loc[k] = tabla.loc[k].map(lambda v: f"{v:,.0f} ({v/n:.2%})")
        if "Threshold" in tabla.index:
            formato.loc["Threshold"] = tabla.loc["Threshold"].map(lambda x: f"{x:.9g}")
            formato.loc["Alertas"] = tabla.loc["Alertas"].map(lambda x: f"{x:,.0f}")
            formato.loc["% alertado"] = tabla.loc["% alertado"].map(lambda x: f"{x:.4%}")
        s = formato.style.set_caption(titulo)
        if "TH-02" in formato:
            s = s.set_properties(subset=["TH-02"], **{"background-color": "#e4eef7"})
        display(s)


def detalles(impactos, cal, error_res, zonas):
    for nombre, datos in (("Impacto incremental OOF y Test", impactos), ("Intervalos de calibración", cal),
                          ("Errores por grupo, probabilidad, Amount y Time", error_res),
                          ("Proximidad al umbral y montos de fraude", pd.Series(zonas).to_frame("valor"))):
        display(HTML(f"<details><summary>{nombre}</summary>" + datos.to_html(float_format=lambda v: f"{v:.8g}",
                                                                            na_rep="—") + "</details>"))


def _confusiones(tabla, oof):
    casos = [{**{f"oof_{k}": r[k] for k in ("tp", "tn", "fp", "fn")},
              "algoritmo": f"{i} · Test" + (" · principal" if i == "TH-02" else "")} for i, r in tabla.iterrows()]
    figura = figura_confusiones_oof(pd.DataFrame(casos), por_fila=3, etiquetas=("Legítima", "Fraudulenta"))
    for ax in figura.axes:
        if "principal" in ax.get_title():
            ax.title.set_color("#285d93")
            ax.title.set_fontweight("bold")
    figura.suptitle("Test · recuentos y porcentajes por clase real")
    r = oof.loc["TH-02"]
    antes = {f"oof_{k}": r[k] for k in ("tp", "tn", "fp", "fn")} | {"algoritmo": "TH-02 · OOF"}
    comparacion = figura_confusiones_oof(pd.DataFrame([antes, casos[1]]), por_fila=2, etiquetas=("Legítima", "Fraudulenta"))
    comparacion.suptitle("TH-02 · OOF y Test con el mismo umbral")
    return figura, comparacion


def figuras(ref, general, tablas, brechas, probs, particiones, ci, cal, error_base, historia):
    t, oof = tablas["Test"], tablas["OOF"]
    y = {"Train completo": particiones["y"], "Test": particiones["y_test"], "OOF": ref["oof"]["clase_real"]}
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.2), layout="constrained")
    axs[0].bar(general.index, general["pr_auc"], color=["#8894a0", "#386fa4", "#386fa4", "#8894a0", "#c56524"])
    axs[0].set(title="PR-AUC · gris in-sample y color fuera de muestra", ylim=(0, 1.06))
    axs[0].tick_params(axis="x", rotation=24)
    q = brechas.loc[brechas["metrica"].eq("pr_auc")]
    axs[1].barh(q["desde"] + " → " + q["hasta"], q["deterioro"], color="#386fa4")
    axs[1].axvline(0, color="gray", lw=.8)
    axs[1].set(title="Brechas de PR-AUC", xlabel="Origen menos destino")
    yield "generalizacion", fig
    fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    for k in TRES:
        fpr, tpr, _ = roc_curve(y[k], probs[k])
        ax.plot(fpr, tpr, color=COLORES[k], label=f"{k} · {general.at[k,'roc_auc']:.5f}")
    ax.plot([0, 1], [0, 1], ":", color="gray", label="Azar")
    ax.scatter(t.at["TH-02", "fpr"], t.at["TH-02", "recall"], color=COLORES["Test"], marker="D", label="TH-02 · Test")
    ax.set(title="ROC", xlabel="Tasa de falsos positivos", ylabel="Recall", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(fontsize=8)
    yield "roc", fig
    fig, ax = plt.subplots(figsize=(8.9, 4.8), layout="constrained")
    for k in TRES:
        p, r, _ = precision_recall_curve(y[k], probs[k], drop_intermediate=True)
        ax.plot(r, p, color=COLORES[k], label=f"{k} · PR-AUC {general.at[k,'pr_auc']:.4f} · AP {general.at[k,'average_precision']:.4f}")
    ax.axhline(y["Test"].mean(), color="gray", ls=":", label="Prevalencia Test")
    for i, (nombre, a) in enumerate(t.iterrows()):
        ax.scatter(a["recall"], a["precision"], marker="D" if nombre == "TH-02" else "o", color=COLORES["Test"], zorder=3)
        ax.annotate(nombre, (a["recall"], a["precision"]), xytext=(5, (i%3-1)*13), textcoords="offset points", fontsize=8)
    ax.set(title="Precision–Recall con los umbrales congelados de Test", xlabel="Recall", ylabel="Precision",
           xlim=(0, 1.03), ylim=(0, 1.02))
    ax.legend(fontsize=8)
    yield "precision_recall", fig
    fc, fco = _confusiones(t, oof)
    yield "confusiones_test", fc
    yield "confusion_th02_oof_test", fco
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4), layout="constrained")
    axs[0].bar(t.index, t["tp"], label="Detectados", color="#386fa4")
    axs[0].bar(t.index, t["fn"], bottom=t["tp"], label="Sin detectar", color="#d9874b")
    x = np.arange(len(t))
    axs[1].bar(x-.18, t["fp"], .36, label="Falsas alertas", color="#d9874b")
    axs[1].bar(x+.18, t["alertas"], .36, label="Alertas totales", color="#386fa4")
    axs[0].set(title="98 fraudes reales", ylabel="Cantidad")
    axs[1].set(title="Volumen de revisión", xticks=x, xticklabels=t.index, ylabel="Cantidad", yscale="symlog")
    for ax in axs:
        ax.legend(fontsize=8)
    yield "operacion_test", fig
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4), layout="constrained", sharey=True)
    for k, ax in zip(("precision", "recall", "f2"), axs, strict=True):
        ax.plot(t.index, oof[k], "-o", color=COLORES["OOF"], label="OOF")
        ax.plot(t.index, t[k], "-o", color=COLORES["Test"], label="Test")
        interv = ci.loc[ci["metrica"].eq(k) & ci["id"].isin(t.index)].set_index("id").loc[t.index]
        ax.vlines(x, interv["inferior_95"], interv["superior_95"], color=COLORES["Test"], alpha=.65, label="IC 95 % de Test")
        ax.set(title=BINARIAS_ES[k], ylim=(0, 1.04))
    axs[0].legend(fontsize=8)
    yield "metricas_umbrales_oof_test", fig
    fig, (ax, ecdf) = plt.subplots(1, 2, figsize=(11.6, 4.5), layout="constrained")
    lim = max(cal["probabilidad_media"].max(), cal["proporcion_real"].max())*1.12
    ax.plot([0, lim], [0, lim], ":", color="gray")
    ax.plot(cal["probabilidad_media"], cal["proporcion_real"], "-o", color="#386fa4", ms=4)
    ax.set(title="Calibración · cuantiles de Test", xlabel="Probabilidad media", ylabel="Proporción de fraudes",
           xscale="symlog", yscale="symlog", xlim=(0, lim), ylim=(0, lim))
    ax.set_xscale("symlog", linthresh=1e-5)
    ax.set_yscale("symlog", linthresh=1e-5)
    for c, nombre in ((0, "Legítima"), (1, "Fraudulenta")):
        v = np.sort(probs["Test"][np.asarray(y["Test"]) == c])
        ecdf.step(v, np.arange(1, len(v)+1)/len(v), where="post", label=nombre)
    ecdf.axvline(UMBRAL, color="gray", ls=":", label="TH-02")
    ecdf.set(title="Distribución acumulada por clase", xlabel="Probabilidad de fraude", ylabel="Fracción acumulada")
    ecdf.set_xscale("symlog", linthresh=1e-6)
    ecdf.legend(fontsize=8)
    yield "calidad_probabilistica", fig
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4), layout="constrained")
    for ax, k in zip(axs, ("probabilidad", "Amount", "Time"), strict=True):
        grupos = ["TP", "TN", "FP", "FN"]
        series = [error_base.loc[error_base["grupo"].eq(g), k] for g in grupos]
        ax.boxplot(series, tick_labels=grupos, showfliers=False)
        ax.set(title=k)
        if k != "Time":
            ax.set_yscale("symlog", linthresh=1e-4 if k == "probabilidad" else 1)
    yield "errores_th02", fig
    fig, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    sel = ci.loc[ci["id"].isin(["Scores", "TH-02"]) & ci["metrica"].isin([
        "pr_auc", "average_precision", "roc_auc", "precision", "recall", "f2", "mcc",
    ])].reset_index(drop=True)
    yy = np.arange(len(sel))
    ax.hlines(yy, sel["inferior_95"], sel["superior_95"], color="#386fa4", lw=2)
    ax.scatter(sel["puntual"], yy, color="#c56524", label="Estimación puntual")
    ax.set(yticks=yy, yticklabels=sel["metrica"].map(SCORES_ES | BINARIAS_ES), title="Test · IC percentiles al 95 %")
    ax.invert_yaxis()
    ax.legend(fontsize=8)
    yield "intervalos_principales", fig
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.4), layout="constrained", sharex=True)
    h = np.arange(len(historia))
    for ax, claves, titulo in zip(axs.flat, (("val_pr_auc", "oof_pr_auc", "test_pr_auc"), ("pr_auc_gap",),
                           ("oof_log_loss", "test_log_loss"), ("oof_brier_score", "test_brier_score")),
                          ("Discriminación", "Brecha histórica", "Log Loss", "Brier"), strict=True):
        for k in claves:
            if k.startswith("test_"):
                ax.scatter(h[-1], historia.iloc[-1][k], marker="D", color=COLORES["Test"], label="Test")
            else:
                ax.plot(h, historia[k], "-o", label=k.replace("_", " "))
        ax.set_title(titulo)
        ax.legend(fontsize=8)
    for ax in axs[-1]:
        ax.set_xticks(h, historia["hito"], rotation=16, ha="right", fontsize=8)
    yield "evolucion", fig


def concluir(ref, general, tablas, brechas, ci, zonas, impactos):
    t, o = tablas["Test"], tablas["OOF"]
    a, b = t.loc["TH-02"], o.loc["TH-02"]
    s = general.loc["Test"]
    cv, of, train = (general.loc[k] for k in ("Validation CV", "OOF", "Train completo"))
    intervalos = ci.set_index(["id", "metrica"])
    pr = intervalos.loc[("Scores", "pr_auc")]
    f2 = intervalos.loc[("TH-02", "f2")]
    prec, rec = (intervalos.loc[("TH-02", k)] for k in ("precision", "recall"))
    gap_cv = general.at["Train CV", "pr_auc"]-cv["pr_auc"]
    tendencia = "por encima" if s["pr_auc"] >= cv["pr_auc"] else "por debajo"
    liderazgo = t["f2"].idxmax()
    altos = impactos.loc[impactos["desde"].eq("TH-04") & impactos["hasta"].eq("TH-05")].iloc[0]
    medios = impactos.loc[impactos["desde"].eq("TH-03") & impactos["hasta"].eq("TH-04")].iloc[0]
    impulso = impactos.loc[impactos["desde"].eq("TH-01") & impactos["hasta"].eq("TH-02")].iloc[0]
    ratio = impulso["fp_por_fraude_adicional_test"]
    puntos = []
    for k, r in t.iterrows():
        objetivo = ref["umbrales"].at[k, "objetivo_recall"]
        extra = f" Objetivo OOF {objetivo:.0%}, {'alcanzado' if r['cumple_objetivo_recall'] else 'por encima del Recall observado'} en Test." if pd.notna(objetivo) else ""
        puntos.append(f"- **{k}** · {int(r['tp'])} fraudes detectados, {int(r['fn'])} sin detectar, {int(r['fp']):,} FP y "
                      f"{int(r['alertas']):,} alertas. Precision {r['precision']:.2%}, Recall {r['recall']:.2%}.{extra}")
    decision = (f"{liderazgo} obtuvo el mayor F2 entre los cinco puntos de Test. TH-02 conserva el rol principal "
                "acordado antes de la evaluación." if liderazgo != "TH-02" else
                "TH-02 también obtuvo el mayor F2 entre los cinco puntos congelados de Test.")
    return "\n\n".join([
        f"**Discriminación.** Test obtuvo PR-AUC {s['pr_auc']:.6f} (IC 95 % {pr['inferior_95']:.6f}–{pr['superior_95']:.6f}), "
        f"Average Precision {s['average_precision']:.6f} y ROC-AUC {s['roc_auc']:.6f}. La PR-AUC quedó {tendencia} "
        f"de Validation CV por {abs(s['pr_auc']-cv['pr_auc']):.6f}, con Δ Test − OOF de {s['pr_auc']-of['pr_auc']:+.6f}. "
        "Las diferencias son descriptivas y el intervalo de Test cuantifica su propia incertidumbre.",
        f"**Generalización.** La brecha histórica de PR-AUC fue {gap_cv:.6f}. Con Train completo fue "
        f"{train['pr_auc']-s['pr_auc']:.6f} (Train in-sample {train['pr_auc']:.6f}). "
        f"Para F2 y MCC a TH-02, Train completo menos Test fue {train['f2']-s['f2']:+.6f} y {train['mcc']-s['mcc']:+.6f}. "
        f"Log Loss y Brier cambiaron {s['log_loss']-train['log_loss']:+.7f} y {s['brier_score']-train['brier_score']:+.7f} "
        "al pasar de Train completo a Test. La brecha persiste junto al rendimiento reservado observado. El modelo definitivo "
        "utilizó más datos de ajuste que cada modelo de CV. Los resultados del SET 5 mostraron mejoras hasta el último tamaño evaluado.",
        f"**TH-02 congelado.** Detectó {int(a['tp'])} de 98 fraudes y generó {int(a['fp'])} falsas alertas. "
        f"Precision {a['precision']:.2%} (IC {prec['inferior_95']:.2%}–{prec['superior_95']:.2%}), Recall {a['recall']:.2%} "
        f"(IC {rec['inferior_95']:.2%}–{rec['superior_95']:.2%}) y F2 {a['f2']:.6f} "
        f"(IC {f2['inferior_95']:.6f}–{f2['superior_95']:.6f}). Frente a OOF, Precision cambió "
        f"{100*(a['precision']-b['precision']):+.2f} puntos porcentuales y Recall {100*(a['recall']-b['recall']):+.2f}. "
        f"Las falsas alertas por 1.000 legítimas pasaron de {b['fp_por_1000_legitimas']:.3f} a {a['fp_por_1000_legitimas']:.3f}. "
        f"{decision}",
        "\n".join(puntos),
        f"**Impacto operativo.** Pasar de TH-01 a TH-02 cambió la detección en {int(impulso['delta_tp_test']):+d} fraudes y "
        f"las falsas alertas en {int(impulso['delta_fp_test']):+d}."
        + (f" Fueron {ratio:.2f} falsas alertas por fraude adicional, frente a {impulso['fp_por_fraude_adicional_oof']:.2f} en OOF."
           if pd.notna(ratio) else " El cociente por fraude adicional queda indefinido para este cambio.")
        + f" De TH-03 a TH-04 hubo {int(medios['delta_tp_test']):+d} fraudes y {int(medios['delta_fp_test']):+,d} FP. "
        f"De TH-04 a TH-05 hubo {int(altos['delta_tp_test']):+d} fraudes y {int(altos['delta_fp_test']):+,d} FP "
        f"({altos['fp_por_fraude_adicional_test']:.2f} por fraude adicional, frente a "
        f"{altos['fp_por_fraude_adicional_oof']:.2f} en OOF). Los cocientes describen carga de revisión.",
        f"**Probabilidades y errores.** Log Loss fue {s['log_loss']:.7f} y Brier {s['brier_score']:.7f}. "
        f"El score medio fue {s['probabilidad_media']:.4%} frente a prevalencia {s['prevalencia']:.4%}, "
        f"una diferencia de {100*s['sesgo_medio']:+.4f} puntos porcentuales. La cercanía de la media a la prevalencia "
        f"puede coexistir con desajustes por rango y predicciones erróneas de alta confianza. "
        f"Un {zonas['fraccion_fraudes_menos_001']:.2%} de los fraudes recibió un score inferior a 0,01. "
        f"Hubo {zonas['fn_proximos']} FN dentro del 10 % inferior al umbral, {zonas['fn_muy_bajos']} con score "
        f"a lo sumo la mitad de TH-02 y {zonas['fp_confianza_alta']} FP con score ≥ 0,90. Los montos observados de fraudes "
        f"detectados y omitidos fueron {zonas['monto_tp']:,.2f} y {zonas['monto_fn']:,.2f} de un total de "
        f"{zonas['monto_total_fraudes']:,.2f}, en las unidades del dataset.",
        "**Cierre.** La comparación inicial llevó a XGBoost. El escalado completo y SMOTE 0,005 con cinco vecinos quedaron "
        "en la configuración que pasó a Optuna. Trial_035 mejoró la PR-AUC histórica de EXP-51. El diagnóstico encontró que "
        "más datos reales mejoraban la generalización. Early Stopping y la regularización estructural redujeron brechas en "
        "algunas configuraciones con pérdidas de PR-AUC fuera del criterio de selección. El SET 8 fijó el intercambio operativo "
        "antes de conocer Test. Con 98 fraudes, cada uno representa 1,0204 puntos de Recall. Los intervalos condicionan al "
        "modelo y a las clases observadas y suponen independencia dentro de cada clase. La dependencia temporal puede "
        "estrechar artificialmente los intervalos. La división aleatoria del mismo dataset, el desbalance y la ausencia de "
        "una función de costos delimitan el alcance de la evaluación. La experimentación queda cerrada.",
    ])
