"""Registro en DagsHub y verificación de los experimentos de clasificación."""

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from dotenv import dotenv_values
from imblearn.under_sampling import RandomUnderSampler
from joblib import parallel_config
from mlflow.entities import Metric, Param
from threadpoolctl import threadpool_limits

from experimentos import (
    calcular_metricas, configuracion_efectiva, entrenar_modelo, figura_confusiones_oof, generar_artefactos, json_canonico,
    huella_indices, probabilidad_positiva, sha_archivo, usa_smote_en_pipeline, validar_modelo,
)
import remuestreo
import smote_audit
import escalado_audit


REPOSITORIO = "https://dagshub.com/matiasgastonlonghino/Credit_Card_Fraud_Detection"
TRACKING_URI = f"{REPOSITORIO}.mlflow"
EXPERIMENTO = "Credit_Card_Fraud_Detection"
ARTEFACTOS = "experimento"


def conectar_mlflow(raiz):
    raiz = Path(raiz).resolve()
    env = raiz / ".env"
    cmd = ["git", "-C", str(raiz)]
    versionado = subprocess.check_output([*cmd, "ls-files", "--", ".env"], text=True)
    ignorado = subprocess.run([*cmd, "check-ignore", "-q", "--", ".env"], check=False).returncode == 0
    if not env.is_file() or versionado or not ignorado:
        raise RuntimeError("Se requiere el archivo .env local, ignorado por Git.")
    valores = dotenv_values(env)
    claves = ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD")
    if not all(valores.get(k) for k in claves):
        raise RuntimeError("Faltan las credenciales de MLflow en .env.")
    os.environ.update({k: valores[k] for k in claves})
    mlflow.set_tracking_uri(TRACKING_URI)
    cliente = mlflow.MlflowClient(tracking_uri=TRACKING_URI)
    if cliente.tracking_uri != mlflow.get_tracking_uri():
        raise RuntimeError("Los URI del cliente y de MLflow deben coincidir.")
    try:
        experimento = cliente.get_experiment_by_name(EXPERIMENTO)
        if experimento is None:
            cliente.create_experiment(EXPERIMENTO)
            experimento = cliente.get_experiment_by_name(EXPERIMENTO)
    except mlflow.exceptions.MlflowException as exc:
        raise RuntimeError(f"Falló la conexión con DagsHub ({exc.error_code}).") from None
    if experimento is None or experimento.lifecycle_stage != "active":
        raise RuntimeError("El experimento remoto no está activo.")
    return cliente, experimento.experiment_id


def _escribir_json(ruta, datos):
    ruta.write_text(json_canonico(datos) + "\n", encoding="utf-8")


def _leer_json(ruta):
    return json.loads(ruta.read_text(encoding="utf-8"))


def _huellas(carpeta):
    return {path.relative_to(carpeta).as_posix(): sha_archivo(path)
            for path in sorted(carpeta.rglob("*")) if path.is_file() and path.name != "sha256.json"}


def _params_mlflow(efectiva, identidad, metricas):
    opts, datos = efectiva["opciones"], efectiva["datos"]
    plano = {
        "experiment_identity": identidad, "code_sha256": efectiva["code_sha256"],
        "dataset_sha256": datos["dataset_sha256"], "train_sha256": datos["train_sha256"],
        "test_sha256": datos["test_sha256"], "folds_sha256": hashlib.sha256(
            json_canonico(datos["folds"]).encode()
        ).hexdigest(), "target": datos["target"], "target_positive": opts["etiqueta_positiva"],
        "filas_train": datos["filas_train"], "filas_test": datos["filas_test"],
        "filas_totales": datos["filas_totales"], "n_predictoras": len(datos["predictoras"]),
        "distribucion_clases_train": datos["distribucion_clases_train"],
        "preprocesamiento": efectiva["preprocesamiento"], "balanceo": efectiva["balanceo"],
        "regularizacion": efectiva["regularizacion"], "feature_selection": efectiva["feature_selection"],
        "tuning": efectiva["tuning"], "random_state": opts["semilla"], "test_size": opts["test_size"],
        "cv": opts["cv"], "cv_folds": opts["cv"]["n_splits"], "threshold": opts["umbral"],
        "f_beta": opts["beta"], "metric_primary": opts["metrica_principal"],
        "pr_auc_integration": opts["integracion_pr"], "hilos": opts["hilos"],
        **{f"modelo__{k}": v for k, v in efectiva["hiperparametros"].items()},
        **{f"version__{k}": v for k, v in efectiva["versiones"].items()},
    }
    if "baseline" in efectiva:
        plano["baseline_run_id"] = efectiva["baseline"]["run_id"]
        plano.update({f"sampler__{k}": v for k, v in efectiva["balanceo"]["params"].items()})
    if "referencia_remuestreo" in efectiva:
        plano["seleccion_por_fold_sha256"] = json_canonico(efectiva["referencia_remuestreo"]["seleccion"])
    if "fase_escalado" in efectiva:
        plano.update(variables_escaladas=efectiva["preprocesamiento"]["columnas"])
        plano.update({f"robust__{k}": v for k, v in efectiva["preprocesamiento"]["escalador"].items()})
        plano.update({f"sampler__{k}": v for k, v in efectiva["balanceo"]["params"].items()})
    if _es_barrido_smote(efectiva):
        plano["reference_run_id"] = efectiva["fase_escalado"]["run_id"]
        plano.update({k: metricas[k] for k in ("refit_fraudes_reales", "refit_fraudes_sinteticos", "refit_legitimas")})
    if efectiva["balanceo"]["metodo"] == "smote_rus":
        etapas = ("smote", "rus")
        orden = efectiva["balanceo"]["params"]["pasos"]
        plano.update(balancing_method="smote_rus", sampler_order=[p["metodo"] for p in orden])
        for nombre, paso in zip(etapas, orden, strict=True):
            plano.update({f"{nombre}_{k}": v for k, v in paso["params"].items()})
        for i, nombre in enumerate(etapas, start=1):
            for campo in ("legitimas_antes", "fraudes_antes", "legitimas_despues", "fraudes_despues",
                          "fraudes_reales", "fraudes_sinteticos", "eliminadas", "sampling_time"):
                clave = f"sampling_paso_{i}_{campo}_refit"
                if clave in metricas:
                    plano[f"{nombre}_{campo}_refit"] = metricas[clave]
    salida = {}
    for clave, valor in plano.items():
        cadena = valor if isinstance(valor, str) else json_canonico(valor)
        salida[clave] = cadena if len(cadena) <= 500 else (
            f"configuracion.json · SHA-256 {hashlib.sha256(cadena.encode()).hexdigest()}"
        )
    return salida


def _muestra_train(contexto):
    y = contexto["y"].to_numpy()
    posiciones = np.concatenate([np.flatnonzero(y == clase)[:8] for clase in (0, 1)])
    return contexto["X"].iloc[posiciones]


def _comprobar_registro(run, parametros, metricas):
    if run.data.params != parametros:
        raise ValueError(f"Los parámetros registrados no coinciden para {run.info.run_id}.")
    if run.data.metrics.keys() != metricas.keys() or any(
        not np.isclose(run.data.metrics[k], v, rtol=1e-12, atol=1e-12) for k, v in metricas.items()
    ):
        raise ValueError(f"Las métricas registradas no coinciden para {run.info.run_id}.")


def verificar_experimento(cliente, run_id, efectiva, identidad, contexto, temporal,
                          estado="FINISHED", huellas_esperadas=None, metricas_esperadas=None, tablas=None):
    run = cliente.get_run(run_id)
    if run.info.status != estado or run.data.tags.get("experiment_identity") != identidad:
        raise ValueError(f"Estado o identidad inesperados para {run_id}.")
    if run.data.tags.get("test_evaluado") != "false":
        raise ValueError(f"Los resultados de {run_id} no corresponden al protocolo sin Test.")
    if "baseline" in efectiva and run.data.tags.get("baseline_run_id") != efectiva["baseline"]["run_id"]:
        raise ValueError(f"La referencia Baseline del run {run_id} no coincide.")
    descargado = Path(cliente.download_artifacts(run_id, ARTEFACTOS, dst_path=temporal))
    huellas = _leer_json(descargado / "sha256.json")
    if huellas != _huellas(descargado) or (huellas_esperadas is not None and huellas != huellas_esperadas):
        raise ValueError(f"Falló la verificación SHA-256 de los artefactos de {run_id}.")
    if _leer_json(descargado / "configuracion.json") != json.loads(json_canonico(efectiva)):
        raise ValueError(f"La configuración histórica no coincide para {run_id}.")
    registro = _leer_json(descargado / "registro.json")
    metricas = registro["metricas"]
    parametros = _params_mlflow(efectiva, identidad, metricas)
    parametros["pipeline_bytes"] = str(sum(p.stat().st_size for p in (descargado / "modelo").rglob("*") if p.is_file()))
    if registro["parametros"] != parametros:
        raise ValueError(f"Los parámetros del artefacto no coinciden para {run_id}.")
    if metricas_esperadas is not None and metricas != metricas_esperadas:
        raise ValueError(f"Las métricas del artefacto no coinciden para {run_id}.")
    _comprobar_registro(run, parametros, metricas)
    if efectiva.get("confusion_oof_doble"):
        porcentajes = pd.read_csv(descargado / "confusion_oof_porcentual.csv", index_col=0)
        clases = ["Legítima", "Fraudulenta"]
        if porcentajes.index.tolist() != clases or porcentajes.columns.tolist() != clases:
            raise ValueError(f"Clases incorrectas en la matriz porcentual de {run_id}.")
        recuentos = np.array([[metricas["oof_tn"], metricas["oof_fp"]],
                             [metricas["oof_fn"], metricas["oof_tp"]]])
        if recuentos.sum() != efectiva["datos"]["filas_train"]:
            raise ValueError(f"La matriz OOF de {run_id} no cubre Train completo.")
        np.testing.assert_allclose(porcentajes.to_numpy(), 100 * recuentos / recuentos.sum(axis=1, keepdims=True),
                                   rtol=0, atol=.00501)
        np.testing.assert_allclose(porcentajes.sum(axis=1), 100, rtol=0, atol=.01)
    modelo = mlflow.sklearn.load_model(str(descargado / "modelo"))
    with threadpool_limits(limits=contexto["opciones"]["hilos"]):
        np.testing.assert_allclose(
            probabilidad_positiva(modelo, _muestra_train(contexto)),
            _leer_json(descargado / "probabilidades_control.json"), rtol=1e-10, atol=1e-12,
        )
    hash_refit = None
    if "baseline" in efectiva:
        sampler = modelo.named_steps.get("balanceo")
        if hasattr(sampler, "sample_indices_"):
            hash_refit = huella_indices(contexto["X"].index[sampler.sample_indices_])
    if "referencia_remuestreo" in efectiva:
        seleccion = pd.read_csv(descargado / "remuestreo.csv", dtype={"fold": str})
        huellas_csv = seleccion.set_index("fold")["seleccion_sha256"].to_dict()
        if huellas_csv != efectiva["referencia_remuestreo"]["seleccion"] or hash_refit != huellas_csv["refit"]:
            raise ValueError(f"La selección registrada de {run_id} difiere de la referencia histórica.")
    auditoria = None
    if efectiva["balanceo"]["metodo"] == "smote_rus":
        auditoria = pd.read_csv(descargado / "remuestreo.csv", dtype={"fold": str})
        hash_refit = _verificar_selecciones_hibridas(auditoria, contexto, efectiva, modelo)
    if tablas is not None:
        tablas["folds"] = pd.read_csv(descargado / "folds.csv")
        if "baseline" in efectiva:
            tablas["remuestreo"] = auditoria if auditoria is not None else pd.read_csv(
                descargado / "remuestreo.csv", dtype={"fold": str},
            )
            comparacion = pd.read_csv(descargado / "comparacion_baseline_folds.csv")
            if efectiva["balanceo"]["metodo"] == "smote":
                comparacion = comparacion.rename(columns={"Undersampling": "SMOTE"})
            tablas["comparacion_folds"] = comparacion
            tablas["seleccion_refit_sha256"] = hash_refit
    if "fase_escalado" in efectiva:
        datos_fase = _verificar_fase_escalado(run, descargado, efectiva, contexto, modelo, metricas)
        if tablas is not None:
            tablas.update(datos_fase)
    return run, metricas


def recuperar_experimentos(cliente, experimento_id, identidad):
    runs = cliente.search_runs(
        [experimento_id], filter_string=f"tags.experiment_identity = '{identidad}'", max_results=2,
    )
    if len(runs) > 1:
        raise RuntimeError(f"Hay más de un run para la misma identidad: {[r.info.run_id for r in runs]}.")
    if runs and runs[0].info.status != "FINISHED":
        raise RuntimeError(f"El run {runs[0].info.run_id} quedó en estado {runs[0].info.status}.")
    return runs[0] if runs else None


def _preparar_registro(carpeta, contexto, efectiva, identidad, modelo, folds, oof, resumen, progreso,
                       detalle_remuestreo=None, auditoria_escalado=None, guardar_oof=True):
    opciones, X, y = contexto["opciones"], contexto["X"], contexto["y"]
    generar_artefactos(carpeta, folds, y, oof, opciones["umbral"])
    if efectiva.get("confusion_oof_doble"):
        import matplotlib.pyplot as plt

        matriz = np.array([[resumen["oof_tn"], resumen["oof_fp"]],
                           [resumen["oof_fn"], resumen["oof_tp"]]], dtype=int)
        if matriz.sum() != len(y):
            raise ValueError("La matriz OOF debe cubrir todo Train original.")
        clases = ["Legítima", "Fraudulenta"]
        porcentajes = matriz * 100 / matriz.sum(axis=1, keepdims=True)
        pd.DataFrame(porcentajes, index=clases, columns=clases).to_csv(
            carpeta / "confusion_oof_porcentual.csv", index_label="clase_real", float_format="%.2f",
        )
        fig = figura_confusiones_oof(pd.DataFrame([{"algoritmo": efectiva["experiment_id"], **resumen}]))
        try:
            fig.savefig(carpeta / "confusion_oof_absoluta_y_porcentual.png", dpi=140)
        finally:
            plt.close(fig)
    _escribir_json(carpeta / "configuracion.json", efectiva)
    _escribir_json(carpeta / "dataset.json", efectiva["datos"] | contexto["git"])
    _escribir_json(carpeta / "inferencia.json", {
        "predictoras": X.columns.tolist(), "tipos_predictoras": efectiva["datos"]["tipos_predictoras"],
        "clases_predict_proba": modelo.classes_.tolist(), "clase_positiva": 1,
        "umbral": opciones["umbral"], "regla": "predict_proba(Class=1) >= umbral",
    })
    muestra = _muestra_train(contexto)
    with threadpool_limits(limits=opciones["hilos"]):
        firma = mlflow.models.infer_signature(muestra, modelo.predict_proba(muestra))
        _escribir_json(carpeta / "probabilidades_control.json", probabilidad_positiva(modelo, muestra).tolist())
    destino = carpeta / "modelo"
    versiones = efectiva["versiones"]
    codigo_modelo = None
    if auditoria_escalado is not None:
        auditoria_escalado.to_csv(carpeta / "auditoria_escalado.csv", index=False)
        if guardar_oof:
            _tabla_oof(contexto, oof).to_csv(carpeta / "probabilidades_oof.csv", index=False)
        codigo_modelo = [escalado_audit.__file__, smote_audit.__file__, remuestreo.__file__]
        if efectiva["balanceo"]["metodo"] == "smote":
            auditoria_escalado.to_csv(carpeta / "remuestreo.csv", index=False)
    if detalle_remuestreo is not None:
        detalle_remuestreo["remuestreo"].to_csv(carpeta / "remuestreo.csv", index=False)
        detalle_remuestreo["comparacion_folds"].to_csv(carpeta / "comparacion_baseline_folds.csv", index=False)
        _escribir_json(carpeta / "remuestreo.json", efectiva["balanceo"] | {
            k: efectiva[k] for k in ("baseline", "referencia_remuestreo") if k in efectiva
        })
        codigo_modelo = [remuestreo.__file__]
        if usa_smote_en_pipeline(efectiva["balanceo"]):
            codigo_modelo.append(smote_audit.__file__)
    dependencias_modelo = (
        "scikit-learn", "numpy", "scipy", "imbalanced-learn", "sklearn-compat",
        "pandas", "cloudpickle", "mlflow-skinny", "threadpoolctl",
    )
    estimador = modelo.named_steps["modelo"]
    if "xgboost" in versiones:
        dependencias_modelo += ("xgboost",)
        _escribir_json(carpeta / "configuracion_booster.json", json.loads(estimador.get_booster().save_config()))
    mlflow.sklearn.save_model(
        modelo, destino, serialization_format="cloudpickle", signature=firma,
        pyfunc_predict_fn="predict_proba", code_paths=codigo_modelo,
        pip_requirements=[f"{lib}=={versiones[lib]}" for lib in dependencias_modelo],
    )
    bytes_pipeline = sum(p.stat().st_size for p in destino.rglob("*") if p.is_file())
    progreso(f'{efectiva["experiment_id"]} · pipeline serializado: {bytes_pipeline / 1024**2:.2f} MiB')
    metricas = {k: float(v) for k, v in resumen.items() if np.isfinite(v)}
    parametros = _params_mlflow(efectiva, identidad, metricas) | {"pipeline_bytes": str(bytes_pipeline)}
    _escribir_json(carpeta / "registro.json", {
        "parametros": parametros, "metricas": metricas,
        "metricas_indefinidas": sorted(set(resumen) - set(metricas)),
    })
    huellas = _huellas(carpeta)
    _escribir_json(carpeta / "sha256.json", huellas)
    return parametros, metricas, huellas


def registrar_experimento(cliente, experimento_id, config, efectiva, identidad, contexto,
                          carpeta, descarga, parametros, metricas, huellas):
    algoritmo = efectiva["algorithm"]
    tags = {
        "set": config["set"], "experiment_id": config["id"], "algorithm": algoritmo,
        "model_family": efectiva["model_family"], "balancing_method": efectiva["balanceo"]["metodo"],
        "experiment_identity": identidad, "dataset_sha256": efectiva["datos"]["dataset_sha256"],
        **contexto["git"], "test_evaluado": "false",
        "mlflow.note.content": "Clasificación binaria con validación estratificada sobre Train. "
                               "Pipeline ajustado sobre Train completo. Umbral fijo.",
    }
    if "baseline" in efectiva:
        tags["baseline_run_id"] = efectiva["baseline"]["run_id"]
    if "fase_escalado" in efectiva:
        tags.update(_tags_fase_escalado(efectiva))
    run = cliente.create_run(experimento_id, tags=tags, run_name=config["nombre_run"])
    run_id = run.info.run_id
    try:
        ahora = time.time_ns() // 1_000_000
        cliente.log_batch(
            run_id, params=[Param(k, v) for k, v in parametros.items()],
            metrics=[Metric(k, v, ahora, 0) for k, v in metricas.items()],
        )
        cliente.log_artifacts(run_id, str(carpeta), artifact_path=ARTEFACTOS)
        verificar_experimento(
            cliente, run_id, efectiva, identidad, contexto, descarga, estado="RUNNING",
            huellas_esperadas=huellas, metricas_esperadas=metricas,
        )
        cliente.set_terminated(run_id, status="FINISHED")
    except (Exception, KeyboardInterrupt):
        if cliente.get_run(run_id).info.status == "RUNNING":
            cliente.set_terminated(run_id, status="FAILED")
        raise
    final = cliente.get_run(run_id)
    _comprobar_registro(final, parametros, metricas)
    if final.info.status != "FINISHED":
        raise RuntimeError(f"No se confirmó el estado FINISHED para {run_id}.")
    return final, metricas


def _referencia_baseline(config, efectiva, baseline, catalogo, contexto, cliente, experimento_id, temporal):
    if baseline["id"] != config["baseline"]:
        raise ValueError("La referencia solicitada no corresponde al Baseline recibido.")
    original = configuracion_efectiva(baseline, catalogo, contexto)
    comparables = (
        "algorithm", "model_family", "constructor", "hiperparametros", "regularizacion",
        "preprocesamiento", "datos", "opciones", "versiones", "code_sha256", "feature_selection", "tuning",
    )
    if original["balanceo"]["metodo"] != "none" or any(
        json_canonico(efectiva[k]) != json_canonico(original[k]) for k in comparables
    ):
        raise ValueError(f'La configuración de {config["id"]} difiere del Baseline además del sampler.')
    id_original = hashlib.sha256(json_canonico(original).encode()).hexdigest()
    run = recuperar_experimentos(cliente, experimento_id, id_original)
    if run is None:
        raise RuntimeError(f'Falta el Baseline verificado {baseline["id"]}.')
    tablas = {}
    remoto, metricas = verificar_experimento(
        cliente, run.info.run_id, original, id_original, contexto, temporal, tablas=tablas,
    )
    efectiva["baseline"] = {"experiment_id": baseline["id"], "run_id": remoto.info.run_id,
                            "experiment_identity": id_original}
    # La evidencia adicional de índices no cambia la identidad científica del SET 3.
    codigo = Path(remuestreo.__file__).read_bytes().replace(b"\r\n", b"\n")
    auditoria_nueva = b'        "posiciones_seleccionadas": posiciones.copy(),\n'
    efectiva["sampler_code_sha256"] = hashlib.sha256(codigo.replace(auditoria_nueva, b"")).hexdigest()
    if usa_smote_en_pipeline(efectiva["balanceo"]):
        codigo_smote = Path(smote_audit.__file__).read_text(encoding="utf-8")
        efectiva["smote_code_sha256"] = hashlib.sha256(codigo_smote.encode()).hexdigest()
    return {"run": remoto, "metricas": metricas, "folds": tablas["folds"]}


def _huellas_hibridas(etiquetas, sinteticos, posiciones):
    n_originales = len(etiquetas)
    pos_originales = posiciones[posiciones < n_originales]
    pos_sinteticas = posiciones[posiciones >= n_originales] - n_originales
    if not np.array_equal(np.sort(pos_sinteticas), np.arange(sinteticos)):
        raise ValueError("RUS no conservó la totalidad de los fraudes sintéticos.")
    y_retenida = etiquetas.iloc[pos_originales]
    fraudes = int(etiquetas.eq(1).sum())
    legitimas = int(y_retenida.eq(0).sum())
    if y_retenida.eq(1).sum() != fraudes:
        raise ValueError("RUS no conservó la totalidad de los fraudes reales.")
    return {
        "seleccion_sha256": huella_indices(posiciones),
        "originales_retenidas_sha256": huella_indices(y_retenida.index),
        "sinteticas_retenidas_sha256": huella_indices(pos_sinteticas),
        "fraudes_reales": fraudes, "fraudes_sinteticos": sinteticos,
        "legitimas_despues": legitimas, "fraudes_despues": fraudes + sinteticos,
        "total_despues": legitimas + fraudes + sinteticos,
    }


def _verificar_selecciones_hibridas(auditoria, contexto, efectiva, modelo):
    pasos = efectiva["balanceo"]["params"]["pasos"]
    y = contexto["y"]
    etiquetas = {str(i): y.iloc[train] for i, (train, _) in enumerate(contexto["folds"], start=1)}
    etiquetas["refit"] = y
    por_etapa = auditoria.set_index(["fold", "paso_sampler"], verify_integrity=True)
    if len(por_etapa) != 2 * len(etiquetas):
        raise ValueError("La auditoría híbrida no contiene las dos etapas por ajuste.")
    for fold, originales in etiquetas.items():
        primero, segundo = (por_etapa.loc[(fold, i)] for i in (1, 2))
        legitimas, fraudes = int(originales.eq(0).sum()), int(originales.eq(1).sum())
        sinteticos = int(legitimas * pasos[0]["params"]["sampling_strategy"]) - fraudes
        extendidas = np.r_[originales.to_numpy(), np.ones(sinteticos, dtype=int)]
        rus = RandomUnderSampler(**pasos[1]["params"])
        rus.fit_resample(np.arange(len(extendidas)).reshape(-1, 1), extendidas)
        if fold == "refit":
            np.testing.assert_array_equal(modelo.named_steps["balanceo_2"].sample_indices_, rus.sample_indices_)
        if (primero["fraudes_sinteticos"] != sinteticos or primero["fraudes_reales"] != fraudes
                or primero["legitimas_despues"] != legitimas
                or primero["train_sha256"] != huella_indices(originales.index)
                or primero["total_despues"] != segundo["total_antes"]
                or segundo["train_sha256"] != huella_indices(originales.index)):
            raise ValueError(f"Las etapas registradas no coinciden en el fold {fold}.")
        for fila, paso in zip((primero, segundo), pasos, strict=True):
            if fila["configuracion_sha256"] != hashlib.sha256(json_canonico(paso).encode()).hexdigest():
                raise ValueError(f"La configuración del sampler no coincide en el fold {fold}.")
        esperado = _huellas_hibridas(originales, sinteticos, rus.sample_indices_)
        if any(segundo[k] != v for k, v in esperado.items()):
            raise ValueError(f"La selección posicional de RUS no coincide en el fold {fold}.")
    return esperado["seleccion_sha256"]


def _detalle_remuestreo(registros, folds, contexto, referencia, resumen, referencia_remuestreo=None, pasos=()):
    n_pasos = len(pasos) or 1
    hibrido = [p["metodo"] for p in pasos] == ["smote", "random_undersampling"]
    y = contexto["y"]
    particiones = [(y.index[train], y.iloc[val]) for train, val in contexto["folds"]]
    particiones.append((y.index, None))
    if len(registros) != len(particiones) * n_pasos:
        raise ValueError("Cada paso de remuestreo debe ejecutarse solo durante el ajuste.")
    filas = []
    seleccion = {}
    for i, registro in enumerate(registros):
        ajuste, paso = divmod(i, n_pasos)
        indices, y_val = particiones[ajuste]
        indices_sampler = registro.pop("indices_train")
        if paso == 0 and not np.array_equal(indices_sampler, indices):
            raise ValueError("El sampler recibió índices ajenos al entrenamiento esperado.")
        if registro["n_predictoras"] != contexto["X"].shape[1]:
            raise ValueError("El sampler recibió un número distinto de predictoras.")
        if y_val is not None:
            f = folds.iloc[ajuste]
            val_neg, val_pos = int(y_val.eq(0).sum()), int(y_val.eq(1).sum())
            if (f["val_tn"] + f["val_fp"], f["val_tp"] + f["val_fn"]) != (val_neg, val_pos):
                raise ValueError("La evaluación cambió la distribución original de validación.")
            registro.update(val_legitimas=val_neg, val_fraudes=val_pos)
        fold = str(ajuste + 1) if y_val is not None else "refit"
        posiciones = registro.pop("posiciones_seleccionadas", None)
        if posiciones is not None and n_pasos == 1:
            seleccion[fold] = huella_indices(indices[posiciones])
        if referencia_remuestreo is not None:
            if seleccion[fold] != referencia_remuestreo["seleccion"][fold]:
                raise ValueError(f"La selección del fold {fold} difiere de la referencia histórica.")
            origen = referencia_remuestreo.get("origen", "set_3")
            registro.update({"seleccion_sha256": seleccion[fold], f"coincide_{origen}": True})
        if n_pasos > 1:
            configuracion = pasos[paso]
            registro.update(paso_sampler=paso + 1, metodo=configuracion["metodo"],
                            configuracion_sha256=hashlib.sha256(json_canonico(configuracion).encode()).hexdigest())
        if hibrido and paso == 1:
            previo = filas[-1]
            if (len(indices_sampler) != previo["total_despues"]
                    or registro["fraudes_antes"] != previo["fraudes_despues"]
                    or registro["legitimas_antes"] != previo["legitimas_despues"]):
                raise ValueError("El RUS no recibió la salida del SMOTE anterior.")
            evidencia = _huellas_hibridas(y.loc[indices], previo["fraudes_sinteticos"], posiciones)
            if any(registro[k] != evidencia[k] for k in ("legitimas_despues", "fraudes_despues")):
                raise ValueError("La auditoría posicional no coincide con la salida de RUS.")
            registro.update(evidencia, total_antes=len(indices_sampler))
            seleccion[fold] = evidencia["seleccion_sha256"]
        filas.append({"fold": fold, "train_sha256": huella_indices(indices), **registro})
    auditoria = pd.DataFrame(filas)
    columnas = ["legitimas_antes", "fraudes_antes", "legitimas_despues", "fraudes_despues",
                "eliminadas", "eliminadas_pct", "ratio_minoria_mayoria", "sampling_time"]
    columnas.extend(["fraudes_reales", "fraudes_sinteticos", "total_antes", "total_despues",
                     "sinteticas_pct", "scaling_time"])
    for columna in (c for c in columnas if c in auditoria):
        if n_pasos > 1:
            for paso, tabla in auditoria.groupby("paso_sampler"):
                valores = tabla.loc[tabla["fold"].ne("refit"), columna]
                resumen.update({f"sampling_paso_{paso}_{columna}_mean": valores.mean(),
                               f"sampling_paso_{paso}_{columna}_std": valores.std(ddof=1),
                               f"sampling_paso_{paso}_{columna}_refit": tabla.iloc[-1][columna]})
            continue
        valores = auditoria.iloc[:-1][columna]
        resumen.update({f"sampling_{columna}_mean": valores.mean(), f"sampling_{columna}_std": valores.std(ddof=1),
                       f"sampling_{columna}_refit": auditoria.iloc[-1][columna]})

    original = referencia["folds"].set_index("fold")
    balanceado = folds.set_index("fold")
    dimensiones = ["train_rows", "val_rows"]
    if not original[dimensiones].equals(balanceado[dimensiones]) or not original.columns.equals(balanceado.columns):
        raise ValueError("Los folds registrados no permiten una comparación pareada.")
    original, balanceado = (t.drop(columns=dimensiones).rename_axis("metrica", axis=1).stack()
                            for t in (original, balanceado))
    etiqueta = "Undersampling"
    if "fraudes_sinteticos" in auditoria:
        etiqueta = "SMOTE" if n_pasos == 1 else "Remuestreo"
    comparacion = pd.concat({"Baseline": original, etiqueta: balanceado}, axis=1).reset_index()
    comparacion["Delta"] = comparacion[etiqueta] - comparacion["Baseline"]
    comparacion["Diferencia absoluta"] = comparacion["Delta"].abs()
    return {"remuestreo": auditoria, "comparacion_folds": comparacion,
            "seleccion_refit_sha256": seleccion.get("refit")}


def _huella_train(contexto):
    return tuple(
        hashlib.sha256(pd.util.hash_pandas_object(contexto[k], index=True).to_numpy().tobytes()).hexdigest()
        for k in ("X", "y")
    )


def _tags_fase_escalado(efectiva):
    tags = {"phase": "2", "stage": "scaling", "algorithm": "XGBoost", "scaling_method": "robust",
            "scaling_scope": "full", "reference_run_id": efectiva["fase_escalado"]["run_id"]}
    if _es_barrido_smote(efectiva):
        etapa = efectiva["fase_escalado"]["stage"]
        tags.update(stage=etapa, set="3" if etapa == "smote_k_neighbors" else "2")
        if etapa == "smote_k_neighbors":
            tags["sampling_strategy"] = str(efectiva["balanceo"]["params"]["sampling_strategy"])
    return tags


def _es_barrido_smote(efectiva):
    return efectiva.get("fase_escalado", {}).get("stage") in {"smote_sampling_strategy", "smote_k_neighbors"}


def verificar_disponibilidad_ids(cliente, experimento_id, configuraciones, catalogo, contexto):
    for exp, config in configuraciones.items():
        efectiva = configuracion_efectiva(config, catalogo, contexto)
        identidad = hashlib.sha256(json_canonico(efectiva).encode()).hexdigest()
        _verificar_id_fase(cliente, experimento_id, exp, identidad)


def _verificar_id_fase(cliente, experimento_id, exp, identidad):
    runs = cliente.search_runs([experimento_id], filter_string=f"tags.experiment_id = '{exp}'", max_results=2)
    if len(runs) > 1 or any(r.data.tags.get("experiment_identity") != identidad or r.info.status != "FINISHED"
                            for r in runs):
        raise RuntimeError(f"El ID {exp} ya está asociado a otro run o a un registro incompleto.")


def _tabla_oof(contexto, probabilidades):
    y = contexto["y"]
    asignacion = np.zeros(len(y), dtype=int)
    for numero, (_, val) in enumerate(contexto["folds"], start=1):
        asignacion[val] = numero
    return pd.DataFrame({"observacion": y.index.to_numpy(), "fold": asignacion,
                         "clase_real": y.to_numpy(), "probabilidad_fraude": probabilidades})


def _metricas_calibracion(y, oof):
    prevalencia = float(y.mean())
    media = float(np.mean(oof))
    return {"oof_brier_score": float(np.mean((np.asarray(y) - oof) ** 2)),
            "oof_probabilidad_media": media, "oof_sesgo_medio": media - prevalencia}


def brier_validacion_por_fold(contexto, oof):
    y = contexto["y"].to_numpy()
    return [float(np.mean((y[val] - oof[val]) ** 2)) for _, val in contexto["folds"]]


def _filas_escalado(contexto, efectiva, incluir_refit=True):
    y = contexto["y"]
    params = efectiva["balanceo"]["params"]
    particiones = [(str(i), train) for i, (train, _) in enumerate(contexto["folds"], 1)]
    if incluir_refit:
        particiones.append(("refit", np.arange(len(y))))
    for nombre, posiciones in particiones:
        etiquetas = y.iloc[posiciones]
        fraudes = int(etiquetas.sum())
        legitimas = len(etiquetas) - fraudes
        sinteticos = int(legitimas * params["sampling_strategy"]) - fraudes if params else 0
        total = len(etiquetas) + sinteticos
        fila = {"fold": nombre, "train_sha256": huella_indices(etiquetas.index),
                "variables_escaladas": contexto["X"].shape[1], "legitimas": legitimas,
                "fraudes_reales": fraudes, "fraudes_sinteticos": sinteticos, "filas_ajuste": total}
        if _es_barrido_smote(efectiva):
            fraudes_finales = fraudes + sinteticos
            fila.update(fraudes_finales=fraudes_finales, ratio_efectivo=fraudes_finales / legitimas,
                        prevalencia_fraude=fraudes_finales / total, proporcion_sinteticos=sinteticos / fraudes_finales,
                        sinteticos_por_real=sinteticos / fraudes, factor_expansion=total / len(etiquetas))
        yield fila


def _auditar_fase_escalado(escalados, registros, contexto, efectiva, incluir_refit=True):
    esperadas = list(_filas_escalado(contexto, efectiva, incluir_refit))
    columnas = tuple(contexto["metadatos"]["predictoras"])
    smote = efectiva["balanceo"]["metodo"] == "smote"
    muestreos = registros if smote else [None] * len(esperadas)
    if not smote and registros:
        raise ValueError("El Baseline con escalado completo ejecutó un sampler.")
    for (indices, nombres), fila, muestra in zip(escalados, esperadas, muestreos, strict=True):
        if nombres != columnas or huella_indices(indices) != fila["train_sha256"]:
            raise ValueError("El escalador recibió variables o índices distintos del entrenamiento esperado.")
        if muestra is not None:
            if (not np.array_equal(muestra["indices_train"], indices) or muestra["scaling_time"] <= 0
                    or muestra["fraudes_sinteticos"] != fila["fraudes_sinteticos"]
                    or muestra["fraudes_reales"] != fila["fraudes_reales"]
                    or muestra["legitimas_despues"] != fila["legitimas"]):
                raise ValueError("La auditoría SMOTE difiere de la composición esperada del fold.")
            fila.update(scaling_time=muestra["scaling_time"], sampling_time=muestra["sampling_time"])
    return pd.DataFrame(esperadas)


def _verificar_fase_escalado(run, carpeta, efectiva, contexto, modelo, metricas):
    if any(run.data.tags.get(k) != v for k, v in _tags_fase_escalado(efectiva).items()):
        raise ValueError("Los tags del experimento de escalado no coinciden.")
    columnas = contexto["metadatos"]["predictoras"]
    preprocesamiento = modelo.named_steps["preprocesamiento"]
    if (list(preprocesamiento.feature_names_in_) != columnas
            or list(preprocesamiento.named_transformers_["robust"].feature_names_in_) != columnas):
        raise ValueError("El pipeline recuperado difiere del orden de las predictoras.")
    muestra = preprocesamiento.transform(_muestra_train(contexto))
    if muestra.shape[1] != len(columnas) or not np.isfinite(muestra).all():
        raise ValueError("La transformación de control contiene datos no finitos o incompletos.")
    oof = pd.read_csv(carpeta / "probabilidades_oof.csv", float_precision="round_trip")
    prob = oof["probabilidad_fraude"].to_numpy()
    pd.testing.assert_frame_equal(oof, _tabla_oof(contexto, prob), check_dtype=False)
    opciones = contexto["opciones"]
    calculadas = {f"oof_{k}": v for k, v in
                  calcular_metricas(contexto["y"], prob, opciones["umbral"], opciones["beta"]).items()}
    calculadas.update(_metricas_calibracion(contexto["y"], prob))
    for clave, valor in calculadas.items():
        np.testing.assert_allclose(valor, metricas[clave], atol=1e-10, rtol=0, err_msg=clave)
    auditoria = pd.read_csv(carpeta / "auditoria_escalado.csv", dtype={"fold": str})
    esperada = pd.DataFrame(_filas_escalado(contexto, efectiva))
    pd.testing.assert_frame_equal(auditoria[esperada.columns], esperada)
    if _es_barrido_smote(efectiva):
        folds = pd.read_csv(carpeta / "folds.csv")
        np.testing.assert_allclose(folds["val_brier_score"], brier_validacion_por_fold(contexto, prob), atol=1e-12, rtol=0)
    return {"auditoria_escalado": auditoria, "probabilidades_oof": prob}


def ejecutar_experimento(config, catalogo, contexto, conexion, raiz, progreso=print, solo_recuperar=False,
                         baselines=None, referencia_remuestreo=None):
    cliente, experimento_id = conexion
    efectiva = configuracion_efectiva(config, catalogo, contexto)
    temporal = Path(gettempdir()).resolve()
    if temporal.is_relative_to(Path(raiz).resolve()):
        raise RuntimeError("El directorio temporal debe estar fuera del repositorio.")
    with TemporaryDirectory(prefix="fraude_mlflow_", dir=temporal) as trabajo:
        carpeta = Path(trabajo) / "subida"
        descarga = Path(trabajo) / "descarga"
        descarga.mkdir()
        referencia = None
        fase_escalado = "fase_escalado" in efectiva
        detalle = {} if fase_escalado else None
        if config.get("baseline"):
            origen_baseline = Path(trabajo) / "baseline"
            origen_baseline.mkdir()
            referencia = _referencia_baseline(
                config, efectiva, baselines[config["baseline"]], catalogo, contexto, cliente,
                experimento_id, str(origen_baseline),
            )
            detalle = {}
            if referencia_remuestreo is not None:
                efectiva["referencia_remuestreo"] = referencia_remuestreo
                codigo_auditoria = Path(remuestreo.__file__).read_text(encoding="utf-8")
                efectiva["sampler_audit_sha256"] = hashlib.sha256(codigo_auditoria.encode()).hexdigest()
        identidad = hashlib.sha256(json_canonico(efectiva).encode()).hexdigest()
        if _es_barrido_smote(efectiva):
            _verificar_id_fase(cliente, experimento_id, config["id"], identidad)
        existente = recuperar_experimentos(cliente, experimento_id, identidad)
        if existente:
            run, metricas = verificar_experimento(
                cliente, existente.info.run_id, efectiva, identidad, contexto, str(descarga), tablas=detalle,
            )
            origen = "Recuperado"
        else:
            if solo_recuperar:
                raise RuntimeError(f'Falta un run verificado para {config["id"]} con identidad {identidad}.')
            huella_antes = _huella_train(contexto) if referencia is not None or fase_escalado else None
            with remuestreo.medir_remuestreo() as registros, escalado_audit.medir_escalado() as escalados:
                folds, oof, resumen = validar_modelo(config, catalogo, contexto, progreso)
                progreso(f'{config["id"]} · ajuste sobre Train completo')
                modelo, resumen["refit_time"] = entrenar_modelo(
                    config, catalogo, contexto["X"], contexto["y"], contexto["opciones"]["hilos"],
                )
            if referencia is not None:
                if _huella_train(contexto) != huella_antes:
                    raise ValueError("El remuestreo modificó la partición original de Train.")
                pasos = efectiva["balanceo"]["params"].get("pasos", ())
                detalle = _detalle_remuestreo(
                    registros, folds, contexto, referencia, resumen, referencia_remuestreo, pasos,
                )
            auditoria = None
            if fase_escalado:
                if _huella_train(contexto) != huella_antes:
                    raise ValueError("El escalado alteró las observaciones originales de Train.")
                auditoria = _auditar_fase_escalado(escalados, registros, contexto, efectiva)
                resumen.update(_metricas_calibracion(contexto["y"], oof))
                if _es_barrido_smote(efectiva):
                    folds["val_brier_score"] = brier_validacion_por_fold(contexto, oof)
                    resumen["val_brier_score_mean"] = folds["val_brier_score"].mean()
                    resumen["val_brier_score_std"] = folds["val_brier_score"].std()
                    resumen.update({f"refit_{k}": auditoria[k].iloc[-1] for k in
                                    ("fraudes_reales", "fraudes_sinteticos", "legitimas")})
            carpeta.mkdir()
            parametros, metricas, huellas = _preparar_registro(
                carpeta, contexto, efectiva, identidad, modelo, folds, oof, resumen, progreso,
                detalle if referencia is not None else None, auditoria,
            )
            del modelo
            existente = recuperar_experimentos(cliente, experimento_id, identidad)
            if existente:
                raise RuntimeError(f"El run {existente.info.run_id} se registró durante el ajuste. Volvé a ejecutar para recuperarlo.")
            if _es_barrido_smote(efectiva):
                _verificar_id_fase(cliente, experimento_id, config["id"], identidad)
            run, metricas = registrar_experimento(
                cliente, experimento_id, config, efectiva, identidad, contexto, carpeta,
                str(descarga), parametros, metricas, huellas,
            )
            origen = "Registrado"
    progreso(f'{config["id"]} · {origen} · {run.info.run_id}')
    resultado = {
        "algoritmo": catalogo[config["algoritmo"]]["nombre"], "experiment_id": config["id"],
        "balanceo": efectiva["balanceo"]["metodo"], "estado": run.info.status, "origen": origen,
        "run_id": run.info.run_id, "dagshub": f"{REPOSITORIO}.mlflow/#/experiments/{experimento_id}/runs/{run.info.run_id}",
        **metricas,
    }
    protocolo = {k: efectiva[k] for k in (
        "datos", "opciones", "preprocesamiento", "code_sha256", "feature_selection", "tuning",
    )}
    resultado["protocolo_sha256"] = hashlib.sha256(json_canonico(protocolo).encode()).hexdigest()
    if fase_escalado:
        if origen == "Registrado":
            resultado.update(folds=folds, auditoria_escalado=auditoria, probabilidades_oof=oof)
        else:
            resultado.update(detalle)
    if referencia is not None:
        base = referencia["run"]
        resultado["referencia"] = {
            **referencia["metricas"], "algoritmo": resultado["algoritmo"],
            "experiment_id": config["baseline"], "balanceo": "none", "estado": base.info.status,
            "origen": "Recuperado", "run_id": base.info.run_id,
            "dagshub": f"{REPOSITORIO}.mlflow/#/experiments/{experimento_id}/runs/{base.info.run_id}",
            "protocolo_sha256": resultado["protocolo_sha256"],
        }
        resultado["remuestreo"] = detalle["remuestreo"]
        resultado["comparacion_folds"] = detalle["comparacion_folds"]
        resultado["seleccion_refit_sha256"] = detalle["seleccion_refit_sha256"]
        resultado["configuracion_sampler"] = efectiva["balanceo"]["params"]
    return resultado


def ejecutar_set(configuraciones, catalogo, contexto, conexion, raiz, ids=None, progreso=print,
                 solo_recuperar=False, baselines=None, referencia_remuestreo=None):
    ids = set(configuraciones) if ids is None else ({ids} if isinstance(ids, str) else set(ids))
    if not ids or ids.difference(configuraciones):
        raise ValueError(f"Identificadores de experimentos inválidos: {sorted(ids)}.")
    with parallel_config(backend="threading"):
        return [
            ejecutar_experimento(
                config, catalogo, contexto, conexion, raiz, progreso, solo_recuperar,
                baselines, referencia_remuestreo,
            )
            for clave, config in configuraciones.items() if clave in ids
        ]


def reconstruir_seleccion_set_3(resultados_set_3, contexto, undersampling):
    # Conserva la estructura exacta de la referencia ya registrada en el SET 4.
    return reconstruir_seleccion(resultados_set_3, contexto, undersampling, {"EXP-02", "EXP-04", "EXP-06"})


def reconstruir_seleccion(resultados, contexto, undersampling, ids_esperados, origen=None):
    """Reconstruye los folds históricos y confirma el refit con los modelos originales."""
    if len(resultados) != len(ids_esperados) or {r["experiment_id"] for r in resultados} != ids_esperados:
        raise ValueError("Faltan runs históricos de referencia del remuestreo.")
    if any(r["configuracion_sampler"] != undersampling["params"] for r in resultados):
        raise ValueError("Los runs de referencia usaron otra configuración de remuestreo.")
    y = contexto["y"]
    muestras = {str(i): y.iloc[train] for i, (train, _) in enumerate(contexto["folds"], start=1)}
    muestras["refit"] = y
    seleccion = {}
    for fold, etiquetas in muestras.items():
        sampler = RandomUnderSampler(**undersampling["params"])
        posiciones = np.arange(len(etiquetas)).reshape(-1, 1)
        _, y_reducido = sampler.fit_resample(posiciones, etiquetas)
        seleccion[fold] = huella_indices(etiquetas.index[sampler.sample_indices_])
        for resultado in resultados:
            fila = resultado["remuestreo"].set_index("fold").loc[fold]
            if (fila["train_sha256"] != huella_indices(etiquetas.index)
                    or fila["legitimas_despues"] != y_reducido.eq(0).sum()
                    or fila["fraudes_despues"] != y_reducido.eq(1).sum()
                    or not fila["verificado"]):
                raise ValueError(f"Los índices o recuentos del fold {fold} no coinciden con la referencia.")
    if any(r["seleccion_refit_sha256"] != seleccion["refit"] for r in resultados):
        raise ValueError("La reconstrucción no coincide con el refit histórico.")
    return {
        "seleccion": seleccion,
        "fuentes": {r["experiment_id"]: r["run_id"]
                    for r in sorted(resultados, key=lambda r: r["experiment_id"])},
        "metodo": "Reconstrucción determinista por fold y verificación del refit con el modelo histórico",
        **({"origen": origen} if origen is not None else {}),
    }


def recuperar_baselines(configuraciones_set_1, configuraciones_set_2, resultados_set_2,
                        catalogo, contexto, conexion, raiz):
    """Compara solo ejecuciones del mismo protocolo, sin habilitar ajustes históricos."""
    cliente, experimento_id = conexion
    configuraciones = configuraciones_set_1 | configuraciones_set_2
    actuales = {resultado["experiment_id"]: resultado for resultado in resultados_set_2}
    if len(resultados_set_2) != len(configuraciones_set_2) or actuales.keys() != configuraciones_set_2.keys():
        raise ValueError("La comparación global requiere los cinco resultados del SET 2.")

    referencia = None
    for id_exp, configuracion in configuraciones.items():
        efectiva = configuracion_efectiva(configuracion, catalogo, contexto)
        protocolo = {k: efectiva[k] for k in (
            "datos", "opciones", "preprocesamiento", "balanceo", "code_sha256",
            "feature_selection", "tuning",
        )}
        if efectiva["balanceo"]["metodo"] != "none" or (referencia is not None and protocolo != referencia):
            raise ValueError(f"Protocolo incompatible para {id_exp}.")
        referencia = protocolo
        if id_exp in actuales:
            identidad = hashlib.sha256(json_canonico(efectiva).encode()).hexdigest()
            run = recuperar_experimentos(cliente, experimento_id, identidad)
            if run is None or run.info.run_id != actuales[id_exp]["run_id"]:
                raise ValueError(f"No se encontró el resultado verificado de {id_exp}.")
            if run.data.tags.get("test_evaluado") != "false" or any(
                not np.isclose(val, actuales[id_exp][nombre], rtol=1e-12, atol=1e-12)
                for nombre, val in run.data.metrics.items()
            ):
                raise ValueError(f"Las métricas o el protocolo del run no coinciden para {id_exp}.")

    individuales = ejecutar_set(
        configuraciones_set_1, catalogo, contexto, conexion, raiz, solo_recuperar=True,
    )
    return individuales + resultados_set_2
