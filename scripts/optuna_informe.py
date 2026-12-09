"""Comparaciones descriptivas y visualizaciones del SET 4 de XGBoost."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from IPython.display import HTML, display
from optuna.importance import FanovaImportanceEvaluator, get_param_importances
from sklearn.metrics import precision_recall_curve, roc_curve

from diagnostico_balanceo import _igualar, puntos_operativos
from experimentos import figura_confusiones_oof, mostrar_confusiones_oof
from optuna_registro import _descargar, _leer_cv, publicar_archivos
from optuna_xgboost import ESPACIO, INICIALES, PARAMETROS_ORIGINALES, PRESUPUESTO, copiar_sqlite
from registro_mlflow import _escribir_json, brier_validacion_por_fold


INTERACCIONES = (
    ("max_depth", "min_child_weight"), ("max_depth", "reg_lambda"), ("max_depth", "gamma"),
    ("reg_alpha", "reg_lambda"), ("learning_rate", "n_estimators"), ("subsample", "colsample_bytree"),
)
IMPORTANCIA = {
    "PR-AUC validación": "val_pr_auc_mean", "Gap PR-AUC": "pr_auc_gap",
    "Desvío PR-AUC": "val_pr_auc_std", "F2": "val_f2_score_mean", "MCC": "val_mcc_mean",
    "Brier OOF": "oof_brier_score", "Log Loss OOF": "oof_log_loss",
}
SEMILLAS_FANOVA = (42, 43, 44)


def historial_trials(estudio):
    mapa = estudio.user_attrs.get("runs_mlflow", {})
    refits = estudio.user_attrs.get("refit_times", {})
    return pd.DataFrame([
        {"trial": t.number, "estado": t.state.name, "etapa": "Inicial" if t.number < INICIALES else "TPE",
         "run_id": mapa.get(str(t.number)), "duracion_trial": t.user_attrs.get("duracion_trial"),
         "refit_time": refits.get(str(t.number)), "reutilizado": t.user_attrs.get("reutilizado"),
         "huella_cv": t.user_attrs.get("huella_cv"), "error": t.user_attrs.get("error"),
         **t.params, **t.user_attrs.get("metricas", {})}
        for t in estudio.trials
    ])


def _objetivo_secundario(clave):
    return lambda trial: trial.user_attrs["metricas"][clave]


def importancia_parametros(estudio):
    filas = []
    for semilla in SEMILLAS_FANOVA:
        for nombre, clave in IMPORTANCIA.items():
            importancias = get_param_importances(
                estudio, evaluator=FanovaImportanceEvaluator(seed=semilla), params=list(ESPACIO),
                target=_objetivo_secundario(clave),
            )
            filas.extend({"semilla": semilla, "metrica": nombre, "parametro": k, "fraccion": v, "puesto": i}
                         for i, (k, v) in enumerate(importancias.items(), 1))
    detalle = pd.DataFrame(filas)
    sensibilidad = detalle.groupby(["metrica", "parametro"]).agg(
        mejor_puesto=("puesto", "min"), peor_puesto=("puesto", "max"),
        minima=("fraccion", "min"), maxima=("fraccion", "max"),
    )
    sensibilidad["top3_inestable"] = sensibilidad["mejor_puesto"].le(3) & sensibilidad["peor_puesto"].gt(3)
    principal = detalle.loc[detalle["semilla"].eq(SEMILLAS_FANOVA[0])].copy()
    return principal, sensibilidad.reset_index()


def graficos_optuna(estudio, referencia):
    v = optuna.visualization
    historia = v.plot_optimization_history(estudio, target_name="PR-AUC media")
    historia.add_hline(y=referencia["val_pr_auc_mean"], line_dash="dot", annotation_text="EXP-51")
    historia.add_vrect(x0=-.5, x1=INICIALES-.5, fillcolor="#cadcef", opacity=.35,
                      annotation_text="Exploración inicial", layer="below", line_width=0)
    yield "historial", historia
    for clave, nombre in (("val_pr_auc_mean", "PR-AUC"), ("pr_auc_gap", "Gap PR-AUC"), ("val_f2_score_mean", "F2")):
        yield f"slice_{clave}", v.plot_slice(estudio, target=_objetivo_secundario(clave), target_name=nombre)
    for a, b in INTERACCIONES:
        figura = v.plot_contour(estudio, params=[a, b], target_name="PR-AUC media")
        figura.update_layout(title=f"PR-AUC observada · {a} y {b}")
        yield f"contour_{a}_{b}", figura
    yield "coordenadas_paralelas", v.plot_parallel_coordinate(estudio, target_name="PR-AUC media")
    edf = v.plot_edf(estudio, target_name="PR-AUC media")
    edf.add_vline(x=referencia["val_pr_auc_mean"], line_dash="dot", annotation_text="EXP-51")
    yield "edf", edf


def graficos_importancia(principal):
    columnas = list(IMPORTANCIA)[:3]
    figura, ejes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    for ax, metrica in zip(ejes, columnas, strict=True):
        t = principal.loc[principal["metrica"].eq(metrica)].sort_values("fraccion")
        ax.barh(t["parametro"], 100 * t["fraccion"], color="#386fa4")
        ax.set(title=metrica, xlabel="Importancia relativa (%)", xlim=(0, 100))
    yield "importancia_barras", figura
    datos = principal.pivot(index="parametro", columns="metrica", values="fraccion")[list(IMPORTANCIA)]
    figura, ax = plt.subplots(figsize=(11, 5.2), layout="constrained")
    mapa = ax.imshow(datos * 100, cmap="Blues", aspect="auto")
    ax.set(title="Importancia fANOVA por métrica · semilla 42",
           xticks=np.arange(len(datos.columns)), xticklabels=datos.columns,
           yticks=np.arange(len(datos.index)), yticklabels=datos.index)
    ax.tick_params(axis="x", rotation=20)
    figura.colorbar(mapa, ax=ax, label="Importancia (%)")
    yield "importancia_heatmap", figura


def consolidar_finalistas(estudio, finalistas, carpeta, referencia, contexto):
    registro = historial_trials(estudio).set_index("trial")
    filas = [{"experimento": "EXP-51", **referencia["metricas"]}]
    probabilidades = {"EXP-51": referencia["probabilidades_oof"]}
    folds = {"EXP-51": referencia["folds"]}
    parametros = [{"experimento": "EXP-51", **PARAMETROS_ORIGINALES}]
    for t in finalistas:
        nombre = f"Trial_{t.number:03d}"
        filas.append({"experimento": nombre, **registro.loc[t.number].to_dict()})
        cv = Path(carpeta) / "cv" / t.user_attrs["huella_cv"]
        probabilidades[nombre] = _leer_cv(cv, contexto, t.user_attrs["metricas"])
        folds[nombre] = pd.read_csv(cv / "folds.csv")
        parametros.append({"experimento": nombre, **t.params})
    tabla = pd.DataFrame(filas).set_index("experimento")
    assert (tabla["oof_tn"] + tabla["oof_fp"]).eq(227451).all()
    assert (tabla["oof_tp"] + tabla["oof_fn"]).eq(394).all()
    y = contexto["y"]
    operacion = []
    for nombre, prob in probabilidades.items():
        puntos = puntos_operativos(y, prob)
        for criterio, metas in (("recall", (.8, .9, .95)), ("precision", (.8, .9))):
            operacion.extend({"experimento": nombre, **r} for r in _igualar(puntos, criterio, metas))
        folds[nombre] = folds[nombre].assign(val_brier_score=brier_validacion_por_fold(contexto, prob)).set_index("fold")
    operacion = pd.DataFrame(operacion)
    operacion["punto"] = operacion["criterio"] + (operacion["objetivo"] * 100).astype(int).astype(str)
    operacion["recuento"] = operacion["fp"].where(operacion["criterio"].eq("recall"), operacion["tp"])
    tabla = tabla.join(operacion.pivot(index="experimento", columns="punto", values="recuento"), validate="one_to_one")
    columnas = ["val_pr_auc", "train_pr_auc", "val_average_precision", "val_f2_score",
                "val_mcc", "val_brier_score", "val_log_loss"]
    deltas = {nombre: (f[columnas] - folds["EXP-51"][columnas]) for nombre, f in folds.items() if nombre != "EXP-51"}
    return tabla, pd.DataFrame(parametros).set_index("experimento"), probabilidades, operacion, deltas


def graficos_finalistas(tabla, todos, probabilidades, y):
    fig, ax = plt.subplots(figsize=(8.2, 4.4), layout="constrained")
    ax.scatter(todos["pr_auc_gap"], todos["val_pr_auc_mean"], color="#8596a3", alpha=.7, label="Trials completos")
    for nombre, r in tabla.iterrows():
        ax.scatter(r["pr_auc_gap"], r["val_pr_auc_mean"], label=nombre)
    ax.set(title="PR-AUC de validación y brecha de generalización", xlabel="PR-AUC Train − validación", ylabel="PR-AUC validación")
    ax.legend(fontsize=8, ncol=2)
    yield "generalizacion_dispersion", fig

    fig, ax = plt.subplots(figsize=(9.1, 4), layout="constrained")
    x = np.arange(len(tabla))
    ax.bar(x - .18, tabla["train_pr_auc_mean"], width=.36, label="Train")
    ax.bar(x + .18, tabla["val_pr_auc_mean"], width=.36, yerr=tabla["val_pr_auc_std"], label="Validación")
    ax.set(title="PR-AUC de finalistas · media y desvío de validación", xticks=x, xticklabels=tabla.index, ylim=(0, 1.07))
    ax.legend()
    yield "comparacion_train_validacion", fig

    for nombre, titulo in (("roc", "Curvas ROC OOF"), ("pr", "Curvas Precision–Recall OOF")):
        fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
        for exp, prob in probabilidades.items():
            if nombre == "pr":
                p, r, _ = precision_recall_curve(y, prob, drop_intermediate=True)
                x, z = r, p
            else:
                x, z, _ = roc_curve(y, prob)
            ax.plot(x, z, label=exp, lw=2 if exp == "EXP-51" else 1.25)
        if nombre == "pr":
            ax.axhline(y.mean(), color="gray", ls=":", label="Prevalencia")
        else:
            ax.plot([0, 1], [0, 1], color="gray", ls=":")
        ax.set(title=titulo, xlabel="Recall" if nombre == "pr" else "Tasa de falsos positivos",
               ylabel="Precision" if nombre == "pr" else "Tasa de verdaderos positivos", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(fontsize=8)
        yield nombre, fig


def mostrar_plotly(figura):
    display({"application/vnd.plotly.v1+json": json.loads(figura.to_json()),
             "text/plain": figura.layout.title.text or "Gráfico de Optuna"}, raw=True)


MATRICES = (
    ("Rendimiento predictivo", {
        "val_pr_auc_mean": "PR-AUC media", "oof_pr_auc": "PR-AUC OOF", "val_average_precision_mean": "Average Precision media",
        "oof_roc_auc": "ROC-AUC OOF", "oof_accuracy": "Accuracy OOF", "oof_balanced_accuracy": "Balanced Accuracy OOF",
        "oof_f1_score": "F1 OOF", "oof_f2_score": "F2 OOF", "oof_mcc": "MCC OOF",
    }, ()),
    ("Generalización y estabilidad", {
        "train_pr_auc_mean": "PR-AUC Train", "val_pr_auc_mean": "PR-AUC validación", "pr_auc_gap": "Brecha PR-AUC",
        "val_pr_auc_std": "Desvío PR-AUC", "train_f2_score_mean": "F2 Train", "val_f2_score_mean": "F2 validación",
        "f2_score_gap": "Brecha F2", "val_f2_score_std": "Desvío F2",
    }, ("pr_auc_gap", "val_pr_auc_std", "f2_score_gap", "val_f2_score_std")),
    ("Detección de fraude", {
        "oof_precision": "Precision OOF", "oof_recall": "Recall OOF", "oof_specificity": "Specificity OOF",
        "oof_tp": "TP", "oof_tn": "TN", "oof_fp": "FP", "oof_fn": "FN",
        "recall80": "FP a Recall ≥ 80 %", "recall90": "FP a Recall ≥ 90 %", "recall95": "FP a Recall ≥ 95 %",
        "precision80": "TP a Precision ≥ 80 %", "precision90": "TP a Precision ≥ 90 %",
    }, ("oof_fp", "oof_fn", "recall80", "recall90", "recall95")),
    ("Calidad de probabilidades y eficiencia", {
        "oof_brier_score": "Brier Score OOF", "oof_log_loss": "Log Loss OOF",
        "oof_probabilidad_media": "Probabilidad media predicha", "oof_sesgo_medio": "Diferencia vs. prevalencia",
        "training_time_mean": "Entrenamiento medio (s)", "prediction_time_mean": "Predicción media (s)",
        "refit_time": "Refit (s)",
    }, ("oof_brier_score", "oof_log_loss", "training_time_mean", "prediction_time_mean", "refit_time")),
)


def mostrar_finalistas(tabla, parametros):
    display(parametros.style.format(precision=5).set_caption("Hiperparámetros efectivos"))
    for titulo, columnas, minimizar in MATRICES:
        datos = tabla[list(columnas)].T
        anotaciones = datos.map(lambda v: "—" if pd.isna(v) else f"{v:.5f}")
        for clave in ("oof_tp", "oof_tn", "oof_fp", "oof_fn"):
            if clave in datos.index:
                total = 394 if clave in {"oof_tp", "oof_fn"} else 227451
                anotaciones.loc[clave] = datos.loc[clave].map(lambda v: f"{v:,.0f} ({v / total:.2%})")
        for clave in ("recall80", "recall90", "recall95", "precision80", "precision90"):
            if clave in datos.index:
                anotaciones.loc[clave] = datos.loc[clave].map(lambda v: "—" if pd.isna(v) else f"{v:,.0f}")
        colores = pd.DataFrame("", index=datos.index, columns=datos.columns)
        for clave in datos.index.difference(["oof_probabilidad_media"]):
            valores = datos.loc[clave].abs() if clave in {"oof_sesgo_medio", "pr_auc_gap", "f2_score_gap"} else datos.loc[clave]
            menor = clave in minimizar or clave == "oof_sesgo_medio"
            color = valores.eq(valores.min() if menor else valores.max())
            colores.loc[clave, color] = "background-color: #dcefdc; color: #153317; font-weight: 600"
        display(anotaciones.rename(index=columnas).style.apply(
            lambda _: colores.rename(index=columnas), axis=None,
        ).set_caption(titulo))


def resumen_folds(deltas):
    filas = []
    for nombre, tabla in deltas.items():
        pr = tabla["val_pr_auc"]
        filas.append({"experimento": nombre, "folds_superados": int(pr.gt(0).sum()), "delta_pr_auc": pr.mean(),
                      "fold_mas_favorable": int(pr.idxmax()), "delta_sin_fold_mas_favorable": pr.drop(pr.idxmax()).mean(),
                      **{f"fold_{int(i)}": float(v) for i, v in pr.items()}})
    return pd.DataFrame(filas).set_index("experimento")


def mostrar_generalizacion(tabla, historial, probabilidades, operacion, deltas, y):
    mostrar_confusiones_oof(tabla.rename_axis("algoritmo").reset_index(), por_fila=3)
    for _, fig in graficos_finalistas(tabla, historial, probabilidades, y):
        display(fig)
        plt.close(fig)
    display(resumen_folds(deltas).style.format(precision=5).set_caption("Diferencias pareadas de PR-AUC frente a EXP-51"))
    columnas = ["experimento", "criterio", "objetivo", "threshold", "precision", "recall", "tp", "fp"]
    display(HTML("<details><summary>Puntos operativos y umbrales observados</summary>" +
                 operacion[columnas].to_html(index=False, float_format=lambda x: f"{x:.7g}") + "</details>"))
    comparaciones = pd.concat(deltas, names=["experimento", "fold"])
    display(HTML("<details><summary>Métricas pareadas por fold</summary>" +
                 comparaciones.to_html(float_format=lambda x: f"{x:+.5f}") + "</details>"))


def resumen_historial(historial, pr_referencia):
    completos = historial.loc[historial["estado"].eq("COMPLETE")].copy()
    completos["supera_exp51"] = completos["val_pr_auc_mean"].gt(pr_referencia)
    completos["mejor_acumulada"] = completos["val_pr_auc_mean"].cummax()
    etapas = completos.groupby("etapa", sort=False).agg(
        trials=("trial", "size"), supera_exp51=("supera_exp51", "sum"), minimo=("val_pr_auc_mean", "min"),
        mediana=("val_pr_auc_mean", "median"), maximo=("val_pr_auc_mean", "max"),
        desvio=("val_pr_auc_mean", "std"), mediana_desvio_folds=("val_pr_auc_std", "median"),
    )
    ranking = completos.sort_values(["val_pr_auc_mean", "trial"], ascending=[False, True])
    return etapas, ranking


def rangos_observados(ranking):
    competitivos = ranking.drop_duplicates(subset="huella_cv").head(10)
    inferiores = ranking.drop_duplicates(subset="huella_cv").tail(10)
    filas = []
    for clave, rango in ESPACIO.items():
        if clave == "reg_alpha":
            top = ", ".join(f"{v:g} ({n})" for v, n in competitivos[clave].value_counts().sort_index().items())
            bottom = ", ".join(f"{v:g} ({n})" for v, n in inferiores[clave].value_counts().sort_index().items())
            extremo = "Categorías con frecuencias"
        else:
            top = f"{competitivos[clave].min():.4g}–{competitivos[clave].max():.4g}"
            bottom = f"{inferiores[clave].min():.4g}–{inferiores[clave].max():.4g}"
            mejor = float(ranking.iloc[0][clave])
            if rango.log:
                distancia = (np.log(mejor) - np.log(rango.low)) / (np.log(rango.high) - np.log(rango.low))
            else:
                distancia = (mejor - rango.low) / (rango.high - rango.low)
            extremo = "Cerca del mínimo" if distancia <= .1 else "Cerca del máximo" if distancia >= .9 else "Interior"
        filas.append({"parámetro": clave, "10 mejores": top, "10 inferiores": bottom, "mejor trial": extremo})
    return pd.DataFrame(filas).set_index("parámetro")


def interacciones_observadas(ranking):
    mejores = ranking.drop_duplicates(subset="huella_cv").head(10)
    filas = []
    for x, y in INTERACCIONES:
        fila = {"parámetros": f"{x} × {y}"}
        for clave in (x, y):
            fila[clave] = (", ".join(f"{v:g}" for v in sorted(mejores[clave].unique())) if clave == "reg_alpha"
                           else f"{mejores[clave].min():.4g}–{mejores[clave].max():.4g}")
        valores = list(fila.values())[1:]
        filas.append({"parámetros": fila["parámetros"], "primer parámetro": valores[0], "segundo parámetro": valores[1]})
    return pd.DataFrame(filas).set_index("parámetros")


def celdas_interacciones(ranking):
    validos = ranking.drop_duplicates(subset="huella_cv")
    celdas = []
    for x, y in INTERACCIONES:
        cx, cy = validos[[x, y]].median()
        grupos = validos.assign(primero_alto=validos[x].gt(cx), segundo_alto=validos[y].gt(cy))
        estadisticas = grupos.groupby(["primero_alto", "segundo_alto"])["val_pr_auc_mean"].agg(["size", "median"])
        for (alto_x, alto_y), fila in estadisticas.iterrows():
            celdas.append({"x": x, "y": y, "mediana_x": cx, "mediana_y": cy, "x_sobre_mediana": alto_x,
                           "y_sobre_mediana": alto_y, "trials": int(fila["size"]), "pr_auc_mediana": fila["median"]})
    return pd.DataFrame(celdas)


def conclusiones_observadas(tabla, parametros, deltas, etapas, ranking, importancia, sensibilidad):
    ref = tabla.loc["EXP-51"]
    mejor = tabla.iloc[1]
    nombre = tabla.index[1]
    diferencias = resumen_folds(deltas)
    finalistas = tabla.iloc[1:]
    mayor_pr_menor_gap = finalistas.loc[finalistas["val_pr_auc_mean"].gt(ref["val_pr_auc_mean"]) &
                                        finalistas["pr_auc_gap"].lt(ref["pr_auc_gap"])]
    candidatos = mayor_pr_menor_gap.loc[mayor_pr_menor_gap["oof_pr_auc"].gt(ref["oof_pr_auc"]) &
                                       diferencias["folds_superados"].ge(3) &
                                       diferencias["delta_sin_fold_mas_favorable"].gt(0)]
    candidato = candidatos.index[0] if len(candidatos) else "EXP-51"
    principal = tabla.loc[candidato]
    r = ranking.iloc[0]
    categorias = list(IMPORTANCIA)[:3]
    tops = {m: list(importancia.loc[importancia["metrica"].eq(m)].nsmallest(3, "puesto").itertuples()) for m in categorias}
    compartidos = sorted({v.parametro for v in tops[categorias[0]]} & {v.parametro for v in tops[categorias[1]]})
    inestables = sensibilidad.loc[sensibilidad["top3_inestable"]].groupby("metrica")["parametro"].agg(", ".join)
    profundidad = parametros.iloc[1:]["max_depth"]
    n_superan = int(ranking["supera_exp51"].sum())
    ultimo = int(ranking["trial"].max())
    inicio = f"{etapas.loc['Inicial', 'maximo']:.6f}" if "Inicial" in etapas.index else "sin valores completos"
    tpe = f"{etapas.loc['TPE', 'maximo']:.6f}" if "TPE" in etapas.index else "sin valores completos"
    grupos = celdas_interacciones(ranking)
    interacciones = grupos.loc[grupos["trials"].ge(4)].groupby(["x", "y"])["pr_auc_mediana"].agg(["min", "max", "size"])
    interacciones = interacciones.loc[interacciones["size"].gt(1)].assign(
        amplitud=interacciones["max"] - interacciones["min"],
    ).nlargest(2, "amplitud")
    contrastes = ", ".join(f"`{x}` × `{y}` ({v.amplitud:.4f})" for (x, y), v in interacciones.iterrows())
    pasos = [
        f"**Historial.** {n_superan} de {len(ranking)} trials completos superaron la PR-AUC media de EXP-51 "
        f"({ref['val_pr_auc_mean']:.6f}). El máximo inicial fue {inicio} y el adaptativo fue {tpe}. "
        f"{nombre} alcanzó {mejor['val_pr_auc_mean']:.6f} ({mejor['val_pr_auc_mean'] - ref['val_pr_auc_mean']:+.6f}), "
        f"con PR-AUC OOF de {mejor['oof_pr_auc']:.6f} frente a {ref['oof_pr_auc']:.6f}. "
        f"El máximo apareció en el trial {int(r['trial']):03d}, a {ultimo - int(r['trial'])} trials del cierre.",
        "**Importancia fANOVA.** " + " ".join(
            f"{metrica} tuvo como tres primeros " + ", ".join(f"`{v.parametro}` ({v.fraccion:.1%})" for v in tops[metrica]) + "."
            for metrica in categorias
        ) + f" Discriminación y brecha compartieron {', '.join(compartidos) or 'cero parámetros'} en su Top 3. "
        + ("Cambios de composición del Top 3 entre semillas por métrica. "
           + ". ".join(f"{m} ({valores})" for m, valores in inestables.items()) + "." if len(inestables)
           else "Las tres semillas conservaron la composición de los Top 3."),
        f"**Profundidad, regularización e interacciones.** Los finalistas usaron profundidades "
        f"{', '.join(str(int(x)) for x in profundidad)} frente a {int(parametros.loc['EXP-51', 'max_depth'])} en EXP-51. "
        f"{len(mayor_pr_menor_gap)} finalistas combinaron mayor PR-AUC media y menor brecha. "
        f"En el líder, `gamma` fue {r['gamma']:.4g}, `reg_alpha` fue {r['reg_alpha']:.4g} y `reg_lambda` fue {r['reg_lambda']:.4g}. "
        f"Su brecha cambió {mejor['pr_auc_gap'] - ref['pr_auc_gap']:+.6f}. Entre las parejas estudiadas, los contrastes "
        f"mayores de medianas en grupos con cuatro o más observaciones fueron {contrastes}. La variación conjunta de los nueve parámetros "
        "permite describir asociaciones observadas. Los contornos interpolan entre trials, y los intervalos de los diez mejores "
        "delimitan la región con respaldo directo.",
    ]
    for exp, fila in finalistas.iterrows():
        d = diferencias.loc[exp]
        pasos.append(f"- **{exp}** · Δ PR-AUC media {fila['val_pr_auc_mean'] - ref['val_pr_auc_mean']:+.6f}, "
                     f"Δ brecha {fila['pr_auc_gap'] - ref['pr_auc_gap']:+.6f}, "
                     f"Δ desvío {fila['val_pr_auc_std'] - ref['val_pr_auc_std']:+.6f}, "
                     f"Δ F2 y MCC medios {fila['val_f2_score_mean'] - ref['val_f2_score_mean']:+.6f} y "
                     f"{fila['val_mcc_mean'] - ref['val_mcc_mean']:+.6f}, "
                     f"{int(d['folds_superados'])}/5 folds por encima, Δ sin el fold más favorable "
                     f"{d['delta_sin_fold_mas_favorable']:+.6f}, {int(fila['oof_tp'])} TP y {int(fila['oof_fp'])} FP a 0,50.")
    cambios_fp = ", ".join(f"{principal[k] - ref[k]:+,.0f}" for k in ("recall80", "recall90", "recall95"))
    pasos.extend((
        f"**Candidato provisional.** Se conserva **{candidato}**. El criterio exige mejora de PR-AUC media y OOF, menor brecha, "
        "mayoría de folds con mejora y Δ de PR-AUC positivo al retirar el fold más favorable. "
        f"El candidato obtuvo {int(principal['oof_tp'])} TP y {int(principal['oof_fp'])} FP frente a "
        f"{int(ref['oof_tp'])} y {int(ref['oof_fp'])} a 0,50. Las diferencias de falsas alertas a Recall ≥ 80 %, 90 % y 95 % "
        f"fueron {cambios_fp}. Brier cambió {principal['oof_brier_score'] - ref['oof_brier_score']:+.7f} "
        f"y Log Loss cambió {principal['oof_log_loss'] - ref['oof_log_loss']:+.7f}. "
        f"La menor brecha del Top 5 correspondió a {finalistas['pr_auc_gap'].idxmin()} y el menor desvío a "
        f"{finalistas['val_pr_auc_std'].idxmin()}.",
        "**Alcance.** El presupuesto ejecutado permite cerrar la comparación y llevar el candidato a validación de robustez. "
        "Un valor competitivo cerca del límite de búsqueda orienta una posible exploración posterior. Las estimaciones de "
        "importancia dependen de los rangos y de las configuraciones observadas. Los cinco folds se reutilizaron para elegir "
        "hiperparámetros, comparten entrenamiento y sus resultados inducen un sesgo de selección. Test queda reservado para "
        "la etapa final y los umbrales reportados describen puntos operativos.",
    ))
    return candidato, "\n\n".join(pasos)


def publicar_informe(cliente, parent, estudio, carpeta, referencia, contexto, finalistas, datos, principal, sensibilidad,
                     conclusiones):
    tabla, parametros, probabilidades, operacion, deltas = datos
    mapa = estudio.user_attrs["runs_mlflow"]
    assert len(mapa) == len(estudio.trials) == PRESUPUESTO
    destinos = {str(t.number): mapa[str(t.number)] for t in finalistas}
    remoto = cliente.get_run(parent)
    if remoto.info.status == "FINISHED":
        with TemporaryDirectory(prefix="fraude_optuna_informe_verificar_") as tmp:
            copia = _descargar(cliente, parent, "informe", tmp)
            if json.loads((copia / "finalistas.json").read_text(encoding="utf-8")) != destinos:
                raise RuntimeError("Los finalistas del informe remoto difieren del estudio.")
        return
    historial = historial_trials(estudio)
    etapas, ranking = resumen_historial(historial, referencia["metricas"]["val_pr_auc_mean"])
    with TemporaryDirectory(prefix="fraude_optuna_informe_") as tmp:
        salida = Path(tmp)
        for nombre, df, indice in (
            ("historial", historial, False), ("ranking", ranking, False), ("etapas", etapas, True),
            ("importancias", principal, False), ("sensibilidad_importancias", sensibilidad, False),
            ("comparacion_finalistas", tabla, True), ("hiperparametros_finalistas", parametros, True),
            ("rangos_observados", rangos_observados(ranking), True),
            ("interacciones_observadas", celdas_interacciones(ranking), False),
            ("puntos_operativos", operacion, False), ("resumen_pareado", resumen_folds(deltas), True),
            ("diferencias_por_fold", pd.concat(deltas, names=["experimento", "fold"]), True),
        ):
            df.to_csv(salida / f"{nombre}.csv", index=indice)
        _escribir_json(salida / "finalistas.json", destinos)
        _escribir_json(salida / "reanudaciones.json", estudio.user_attrs.get("reanudaciones", []))
        (salida / "conclusiones.md").write_text(conclusiones, encoding="utf-8")
        with (salida / "graficos_optuna.html").open("w", encoding="utf-8") as html:
            html.write('<!doctype html><html lang="es"><meta charset="utf-8"><title>SET 4 · Optuna</title><body>')
            for numero, (_, figura) in enumerate(graficos_optuna(estudio, referencia["metricas"])):
                html.write(figura.to_html(full_html=False, include_plotlyjs=numero == 0))
            html.write("</body></html>")
        figuras = list(graficos_importancia(principal)) + list(graficos_finalistas(tabla, ranking, probabilidades, contexto["y"]))
        figuras.append(("confusiones_oof", figura_confusiones_oof(tabla.rename_axis("algoritmo").reset_index(), por_fila=3)))
        for nombre, fig in figuras:
            fig.savefig(salida / f"{nombre}.png", dpi=140)
            plt.close(fig)
        publicar_archivos(cliente, parent, "informe", salida)
    with TemporaryDirectory(prefix="fraude_optuna_final_") as tmp:
        salida = Path(tmp)
        copiar_sqlite(carpeta / "estudio.sqlite3", salida / "estudio.sqlite3")
        _escribir_json(salida / "checkpoint.json", {"identidad": estudio.user_attrs["identidad"], "publicados": len(mapa)})
        publicar_archivos(cliente, parent, "checkpoints/050_final", salida)
    cliente.log_metric(parent, "best_validation_pr_auc", float(estudio.best_value))
    cliente.log_metric(parent, "reference_validation_pr_auc", float(referencia["metricas"]["val_pr_auc_mean"]))
    cliente.log_metric(parent, "trials_superan_exp51", int(ranking["supera_exp51"].sum()))
    cliente.set_tag(parent, "trials_verificados", str(PRESUPUESTO))
    cliente.set_tag(parent, "finalistas_verificados", str(len(destinos)))
    cliente.set_terminated(parent, status="FINISHED")
