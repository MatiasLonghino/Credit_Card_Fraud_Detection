"""Registro verificable de la evaluación final y de su referencia de inferencia."""

from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from time import time_ns

import matplotlib.pyplot as plt
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.entities import Metric, Param
from threadpoolctl import threadpool_limits

from evaluacion_final_informe import figuras, matrices
from evaluacion_final_xgboost import GRUPO, NOMBRE_RUN, RUN_SET8, SHA_THRESHOLDS, TAGS, inferir
from optuna_registro import _buscar, _descargar, publicar_archivos
from optuna_xgboost import bloquear
from registro_mlflow import _escribir_json, _huellas, _leer_json, _muestra_train, sha_archivo


def verificar_descarga(carpeta, predicciones, modelo_ref, particiones, ref):
    if sha_archivo(carpeta / "thresholds_seleccionados.json") != SHA_THRESHOLDS:
        raise RuntimeError("El SHA-256 de thresholds cambió en la publicación.")
    remoto = pd.read_csv(carpeta / "test_predictions.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(remoto, predicciones, check_dtype=False)
    if _leer_json(carpeta / "model_reference.json") != modelo_ref:
        raise RuntimeError("La referencia del pipeline definitivo cambió al registrar.")
    if modelo_ref["origen"] == "refit":
        directorio = carpeta / "modelo_refit"
        assert _huellas(directorio) == modelo_ref["archivos_sha256"]
        pipeline = mlflow.sklearn.load_model(str(directorio))
        muestra = _muestra_train(particiones)
        with threadpool_limits(limits=particiones["opciones"]["hilos"]):
            prob = inferir(pipeline, muestra, ref["config"]["datos"]["predictoras"])["probabilidad_fraude"]
        np.testing.assert_allclose(prob, _leer_json(carpeta / "control_refit.json"), atol=1e-12, rtol=1e-10)


def _metricas_mlflow(general, tablas, brechas):
    conjunto = {"Train CV": "train_cv", "Validation CV": "validation_cv", "OOF": "oof", "Train completo": "train_full", "Test": "test"}
    datos = {}
    for k, r in general.iterrows():
        for m, valor in r.items():
            if pd.notna(valor):
                nombre = f"{conjunto[k]}_{m}" if m in {"pr_auc", "average_precision", "roc_auc", "log_loss",
                                                        "brier_score", "probabilidad_media", "prevalencia", "sesgo_medio"} else f"{conjunto[k]}_TH02_{m}"
                datos[nombre] = float(valor)
    for k, tab in tablas.items():
        for id_, r in tab.iterrows():
            for m, v in r.items():
                if m != "cumple_objetivo_recall" and pd.notna(v):
                    datos[f"{conjunto[k]}_{id_.replace('-', '')}_{m}"] = float(v)
    for r in brechas.itertuples():
        if pd.notna(r.deterioro):
            datos[f"gap_{conjunto[r.desde]}_{conjunto[r.hasta]}_{r.metrica}"] = float(r.deterioro)
    return datos


def _confusiones_json(tablas):
    matriz = {}
    for etiqueta, tabla in (("test", tablas["Test"]), ("oof", tablas["OOF"].loc[["TH-02"]])):
        matriz[etiqueta] = {}
        for id_, r in tabla.iterrows():
            a = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]], dtype=int)
            matriz[etiqueta][id_] = {"recuentos": a.tolist(), "porcentaje_por_clase": (100*a/a.sum(axis=1, keepdims=True)).tolist()}
    return {"etiquetas": ["Legítima", "Fraudulenta"], "ejes": ["clase_real", "prediccion"], **matriz}


def publicar(cliente, experimento, temporal, identidad, diseno, ref, particiones, probs, auditoria, modelo_ref, general,
             tablas, brechas, ci, cal, error_base, error_res, zonas, impactos, historia, conclusiones):
    temporal.mkdir(parents=True, exist_ok=True)
    y_test = particiones["y_test"]
    predicciones = pd.DataFrame({"observacion": y_test.index, "clase_real": y_test.to_numpy(),
                                 "probabilidad_fraude": probs["Test"]})
    test = tablas["Test"]
    metricas = _metricas_mlflow(general, tablas, brechas)
    tags = TAGS | {"experiment_identity": identidad, "model_identity": modelo_ref["model_identity"],
                   "origen_pipeline": modelo_ref["origen"], "thresholds_sha256": SHA_THRESHOLDS}
    with bloquear(temporal / "publicacion.lock"):
        run = _buscar(cliente, experimento, f"tags.`mlflow.runName` = '{NOMBRE_RUN}'")
        if run is not None and any(run.data.tags.get(k) != v for k, v in tags.items()):
            raise RuntimeError("Existe una evaluación final con otra identidad.")
        if run is not None and (run.info.status == "FINISHED" or run.data.tags.get("final_evaluation") == "true"):
            with TemporaryDirectory(prefix="fraude_set9_verificar_") as tmp:
                carpeta = _descargar(cliente, run.info.run_id, GRUPO, tmp)
                verificar_descarga(carpeta, predicciones, modelo_ref, particiones, ref)
            if run.data.tags.get("test_evaluado") != "true" or run.data.tags.get("final_evaluation") != "true":
                raise RuntimeError("El run final carece de marcas de verificación.")
            if run.info.status != "FINISHED":
                cliente.set_terminated(run.info.run_id, status="FINISHED")
            return run.info.run_id
        if run is None:
            run = cliente.create_run(experimento, run_name=NOMBRE_RUN, tags=tags)
        run_id = run.info.run_id
        with TemporaryDirectory(prefix="fraude_set9_informe_") as tmp:
            carpeta = Path(tmp)
            _escribir_json(carpeta / "configuracion_final.json", diseno)
            _escribir_json(carpeta / "model_reference.json", modelo_ref)
            _escribir_json(carpeta / "metricas_finales.json", metricas)
            _escribir_json(carpeta / "metricas_historicas_trial035.json", ref["metricas"])
            _escribir_json(carpeta / "confusion_matrices.json", _confusiones_json(tablas))
            _escribir_json(carpeta / "zonas_errores.json", zonas)
            (carpeta / "thresholds_seleccionados.json").write_bytes(ref["bytes_thresholds"])
            (carpeta / "conclusiones_finales.md").write_text(conclusiones, encoding="utf-8")
            for nombre, df in {
                "comparacion_generalizacion": general, "brechas": brechas, "test_threshold_metrics": test,
                "train_full_threshold_metrics": tablas["Train completo"], "oof_threshold_metrics": tablas["OOF"],
                "test_predictions": predicciones, "bootstrap_confidence_intervals": ci, "calibracion_test": cal,
                "resumen_errores": error_res, "impacto_incremental": impactos, "evolucion_historica": historia,
                "auditoria_escalado_remuestreo": auditoria,
            }.items():
                df.to_csv(carpeta / f"{nombre}.csv", index=df.index.name is not None)
            for i, (_, tabla) in enumerate(matrices(general, test, ci), 1):
                tabla.to_csv(carpeta / f"matriz_{i}.csv")
            for nombre, fig in figuras(ref, general, tablas, brechas, probs, particiones, ci, cal, error_base, historia):
                fig.savefig(carpeta / f"{nombre}.png", dpi=145)
                plt.close(fig)
            if modelo_ref["origen"] == "refit":
                directorio = carpeta / "modelo_refit"
                copytree(temporal / "modelo_refit", directorio)
                pipeline = mlflow.sklearn.load_model(str(directorio))
                muestra = _muestra_train(particiones)
                control = inferir(pipeline, muestra, ref["config"]["datos"]["predictoras"])["probabilidad_fraude"]
                _escribir_json(carpeta / "control_refit.json", control.tolist())
            publicar_archivos(cliente, run_id, GRUPO, carpeta,
                              verificar=lambda r: verificar_descarga(r, predicciones, modelo_ref, particiones, ref))
        params = {"threshold_run_id": RUN_SET8, "thresholds_sha256": SHA_THRESHOLDS, "bootstrap_repeticiones": "2000",
                  "bootstrap_semilla": "42", "origen_pipeline": modelo_ref["origen"], "test_observaciones": "56962"}
        ahora = time_ns() // 1_000_000
        cliente.log_batch(run_id, params=[Param(k, v) for k, v in params.items() if k not in run.data.params],
                          metrics=[Metric(k, v, ahora, 0) for k, v in metricas.items() if k not in run.data.metrics])
        remoto = cliente.get_run(run_id)
        for k, v in metricas.items():
            np.testing.assert_allclose(remoto.data.metrics[k], v, rtol=1e-12, atol=1e-12, err_msg=k)
        if any(remoto.data.params.get(k) != v for k, v in params.items()):
            raise RuntimeError("No se verificaron los parámetros del run definitivo.")
        cliente.set_tag(run_id, "test_evaluado", "true")
        cliente.set_tag(run_id, "final_evaluation", "true")
        cliente.set_terminated(run_id, status="FINISHED")
        remoto = cliente.get_run(run_id)
        if remoto.info.status != "FINISHED" or any(remoto.data.tags.get(f) != "true" for f in ("test_evaluado", "final_evaluation")):
            raise RuntimeError("El run definitivo no quedó verificado.")
        return run_id
