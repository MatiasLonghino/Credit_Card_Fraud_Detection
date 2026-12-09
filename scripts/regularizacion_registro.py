"""Registro jerárquico y recuperación de artefactos del SET 7."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlflow.entities import Metric, Param

from experimentos import figura_confusiones_oof
from optuna_registro import _descargar, _leer_cv, publicar_archivos
from optuna_xgboost import bloquear
from overfitting_xgboost import TRIAL
from registro_mlflow import _escribir_json, _leer_json, _tabla_oof
from regularizacion_informe import CRITERIOS, MATRICES, curva_pr, panel_complejidad, panel_individual, panel_resultados
from regularizacion_xgboost import ESTRUCTURA, PARENT, RUN_NAMES, SUBSTAGE, TAGS, evaluar, identidad_hijo, verificar_identificadores


GRUPO_PADRE, GRUPO_HIJO = "set7", "resultados"


def _leer_ficha(cliente, run_id, contexto):
    with TemporaryDirectory(prefix="fraude_set7_recuperar_") as tmp:
        carpeta = _descargar(cliente, run_id, GRUPO_HIJO, tmp)
        meta = _leer_json(carpeta / "resultado.json")
        prob = _leer_cv(carpeta, contexto, meta["metricas"])
        tablas = {}
        for nombre in ("folds", "auditoria", "estructura", "distribucion"):
            archivo = carpeta / f"{nombre}.csv"
            tablas[nombre] = pd.read_csv(archivo, float_precision="round_trip") if archivo.exists() else pd.DataFrame()
        return tablas | {"oof": prob, "metricas": meta["metricas"], "origen": meta["origen"],
                         "efectiva": _leer_json(carpeta / "configuracion.json")}


def recuperar_o_evaluar(configuraciones, referencia, catalogo, contexto, carpeta, identidad, cliente, hijos, progreso=print):
    resultados, pendientes = {}, {}
    for exp, cambios in configuraciones.items():
        run = hijos[exp]
        if run is not None and run.data.tags["experiment_identity"] != identidad_hijo(identidad, exp, cambios):
            raise RuntimeError(f"Los hiperparámetros elegidos para {exp} difieren del run registrado.")
        if run is not None and run.info.status == "FINISHED":
            resultados[exp] = _leer_ficha(cliente, run.info.run_id, contexto)
            progreso(f"{exp} · artefactos recuperados")
        else:
            pendientes[exp] = cambios
    if pendientes:
        resultados.update(evaluar(pendientes, referencia, catalogo, contexto, carpeta, identidad, cliente, progreso))
    return {exp: resultados[exp] for exp in configuraciones}


def _guardar_figura(figura, archivo):
    figura.savefig(archivo, dpi=140)
    plt.close(figura)


def _preparar_hijo(salida, exp, ficha, tabla, operativos, contexto):
    salida.mkdir()
    metricas = ficha["metricas"]
    _escribir_json(salida / "configuracion.json", ficha["efectiva"])
    _escribir_json(salida / "resultado.json", {"metricas": metricas, "origen": ficha["origen"]})
    for k in ("folds", "auditoria", "estructura", "distribucion"):
        if not ficha[k].empty:
            ficha[k].to_csv(salida / f"{k}.csv", index=False)
    operativos.loc[operativos["experimento"].eq(exp)].to_csv(salida / "puntos_operativos.csv", index=False)
    _tabla_oof(contexto, ficha["oof"]).to_csv(salida / "probabilidades_oof.zip", index=False, compression={
        "method": "zip", "archive_name": "probabilidades_oof.csv",
    })
    _guardar_figura(figura_confusiones_oof(tabla.loc[[exp]].rename_axis("algoritmo").reset_index()),
                    salida / "confusion_oof.png")
    conteos = np.array([[metricas["oof_tn"], metricas["oof_fp"]], [metricas["oof_fn"], metricas["oof_tp"]]], dtype=int)
    filas = []
    for i, clase_real in enumerate(("Legítima", "Fraude")):
        for j, pred in enumerate(("Legítima", "Fraude")):
            filas.append({"clase_real": clase_real, "prediccion": pred, "recuento": int(conteos[i, j]),
                          "porcentaje_normalizado": float(100*conteos[i, j]/conteos[i].sum())})
    pd.DataFrame(filas).to_csv(salida / "confusion_oof.csv", index=False)
    _guardar_figura(curva_pr({exp: ficha["oof"]}, contexto["y"], [exp]), salida / "precision_recall_oof.png")


def _registrar_hijo(cliente, experimento, parent, run, exp, identidad, parametros, ficha, fila, tmp, contexto):
    tag = TAGS | {"mlflow.parentRunId": parent, "experiment_id": exp, "set7_identity": identidad,
                  "experiment_identity": identidad_hijo(identidad, exp, parametros), "substage": SUBSTAGE[exp]}
    if run is None:
        run = cliente.create_run(experimento, run_name=RUN_NAMES[exp], tags=tag)
    run_id = run.info.run_id
    metricas = ficha["metricas"] | {k: float(fila[k]) for k in (
        "reduccion_gap", "reduccion_relativa_gap", "folds_brecha_menor", "folds_pr_auc_mayor",
        *ESTRUCTURA, *[f"{c}_std" for c in ESTRUCTURA], "profundidad_maxima_entre_folds",
    ) if pd.notna(fila.get(k))}
    if run.info.status != "FINISHED":
        publicar_archivos(cliente, run_id, GRUPO_HIJO, tmp,
                          verificar=lambda c: np.testing.assert_array_equal(_leer_cv(c, contexto, metricas), ficha["oof"]))
        ahora = time_ns() // 1_000_000
        params = parametros | {"n_estimators": 500, "origen": ficha["origen"]}
        cliente.log_batch(run_id, params=[Param(k, str(v)) for k, v in params.items() if k not in run.data.params],
                          metrics=[Metric(k, float(v), ahora, 0) for k, v in metricas.items() if k not in run.data.metrics])
        cliente.set_terminated(run_id, status="FINISHED")
    else:
        recuperada = _leer_ficha(cliente, run_id, contexto)
        np.testing.assert_array_equal(recuperada["oof"], ficha["oof"])
    verificado = cliente.get_run(run_id)
    if verificado.info.status != "FINISHED" or any(verificado.data.tags.get(k) != v for k,v in tag.items()):
        raise RuntimeError(f"No pudo verificarse el estado de {exp}.")
    for k, v in metricas.items():
        np.testing.assert_allclose(verificado.data.metrics[k], v, rtol=1e-12, atol=1e-12, err_msg=f"{exp}/{k}")
    return run_id


def publicar(cliente, experimento, carpeta, identidad, diseno, configuraciones, elecciones, resultados, comparacion,
             contrastes, contexto, elegido, finalistas, conclusiones, progreso=print):
    tabla, probabilidades, operativos, pares, medias = comparacion
    carpeta.mkdir(parents=True, exist_ok=True)
    with bloquear(carpeta / "publicacion.lock"):
        parent, hijos = verificar_identificadores(cliente, experimento, identidad, configuraciones)
        if parent is not None and parent.info.status == "FINISHED":
            with TemporaryDirectory(prefix="fraude_set7_verificar_") as tmp:
                salida = _descargar(cliente, parent.info.run_id, GRUPO_PADRE, tmp)
                previa = _leer_json(salida / "decision.json")
                assert previa["candidato"] == elegido and previa["configuraciones"] == configuraciones
                assert all(hijos[exp] and hijos[exp].info.run_id == rid and hijos[exp].info.status == "FINISHED"
                           for exp, rid in previa["hijos"].items())
            return parent.info.run_id
        if parent is None:
            parent = cliente.create_run(experimento, run_name=PARENT,
                                       tags=TAGS | {"experiment_identity": identidad, "structural_role": "parent"})
        parent_id = parent.info.run_id
        progreso(f"Parent Run · {parent_id}")
        ids = {}
        with TemporaryDirectory(prefix="fraude_set7_publicar_") as tmp:
            raiz = Path(tmp)
            for exp, ficha in resultados.items():
                _preparar_hijo(raiz / exp, exp, ficha, tabla, operativos, contexto)
            with ThreadPoolExecutor(max_workers=4) as trabajadores:
                tareas = {trabajadores.submit(
                    _registrar_hijo, cliente, experimento, parent_id, hijos[exp], exp, identidad, configuraciones[exp], ficha,
                    tabla.loc[exp], raiz / exp, contexto,
                ): exp for exp, ficha in resultados.items()}
                for tarea in as_completed(tareas):
                    exp = tareas[tarea]
                    ids[exp] = tarea.result()
                    progreso(f"{exp} · OOF y métricas verificadas · {ids[exp]}")
            salida = raiz / "parent"
            salida.mkdir()
            _escribir_json(salida / "diseno.json", diseno)
            _escribir_json(salida / "criterios.json", CRITERIOS)
            _escribir_json(salida / "decision.json", {
                "candidato": elegido, "finalistas": finalistas, "configuraciones": configuraciones,
                "elecciones_conjuntas": elecciones, "hijos": ids,
            })
            (salida / "conclusiones.md").write_text(conclusiones, encoding="utf-8")
            for nombre, df in {"comparacion": tabla, "puntos_operativos": operativos, "diferencias_por_fold": pares,
                               "resumen_pareado": medias, "contrastes_interaccion": contrastes}.items():
                df.to_csv(salida / f"{nombre}.csv", index=any(n is not None for n in df.index.names))
            for clave in ("estructura", "distribucion"):
                disponible = [ficha[clave].assign(experimento=exp) for exp, ficha in resultados.items() if not ficha[clave].empty]
                if disponible:
                    pd.concat(disponible, ignore_index=True).to_csv(salida / f"{clave}_consolidada.csv", index=False)
            for i, (_, cols, _) in enumerate(MATRICES, 1):
                tabla[list(cols)].rename(columns=cols).to_csv(salida / f"matriz_{i}.csv")
            for nombre, figura in (
                ("profundidad", panel_individual(tabla, "max_depth")),
                ("subsample", panel_individual(tabla, "subsample")),
                ("complejidad", panel_complejidad(tabla)),
                *panel_resultados(tabla, probabilidades, contexto["y"], finalistas),
            ):
                _guardar_figura(figura, salida / f"{nombre}.png")
            publicar_archivos(cliente, parent_id, GRUPO_PADRE, salida)
        cliente.set_tag(parent_id, "selected_candidate", elegido)
        cliente.set_tag(parent_id, "verified_child_runs", str(len(ids)))
        cliente.set_tag(parent_id, "combined_runs", str(sum(SUBSTAGE[e] == "combined" for e in ids)))
        cliente.set_terminated(parent_id, status="FINISHED")
        verificado = cliente.get_run(parent_id)
        if verificado.info.status != "FINISHED" or verificado.data.tags.get("selected_candidate") != elegido:
            raise RuntimeError("No se pudo verificar el cierre del SET 7.")
        return parent_id
