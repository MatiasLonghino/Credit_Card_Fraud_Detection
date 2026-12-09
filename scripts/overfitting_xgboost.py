"""Diagnóstico de Trial_035 con los folds y el pipeline fijos del SET 4."""

from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

import numpy as np
import pandas as pd
from joblib import parallel_config
from threadpoolctl import threadpool_limits

import escalado_audit
import remuestreo
from experimentos import calcular_metricas, configuracion_efectiva, entrenar_modelo, huella_indices, json_canonico
from optuna_registro import GRUPO_CV, _descargar, _leer_cv
from optuna_xgboost import ESPACIO, NOMBRE_ESTUDIO, bloquear, huella
from registro_mlflow import _auditar_fase_escalado, _escribir_json, _leer_json, sha_archivo
from smote_audit import configurar_smote


TRIAL = "Trial_035"
RUN_TRIAL = "39bacb23212e4af5af5c7ed0494351a3"
RUN_OPTUNA = "815240dddaf74713937601362b80f7c9"
NOMBRE_RUN = "FASE2_SET5_Overfitting_Diagnostic_Trial035"
PROPORCIONES = (10, 25, 50, 75, 100)
ATOL_METRICAS = 1e-8
ATOL_PROBABILIDADES = 1e-7
TAGS = {
    "phase": "2", "set": "5", "stage": "overfitting_diagnostic", "reference_trial": TRIAL,
    "reference_run_id": RUN_TRIAL, "optuna_parent_run_id": RUN_OPTUNA, "optuna_study": NOMBRE_ESTUDIO,
    "algorithm": "XGBoost", "balancing_method": "smote", "sampling_strategy": "0.005", "k_neighbors": "5",
    "scaling_method": "robust", "scaling_scope": "full", "test_evaluado": "false",
}


def _archivos_verificados(cliente, run, grupo, nombres, temporal):
    temporal.mkdir()
    ruta = Path(cliente.download_artifacts(run, f"{grupo}/sha256.json", dst_path=str(temporal)))
    huellas = _leer_json(ruta)
    archivos = {}
    for nombre in nombres:
        archivo = Path(cliente.download_artifacts(run, f"{grupo}/{nombre}", dst_path=str(temporal)))
        if sha_archivo(archivo) != huellas[nombre]:
            raise RuntimeError(f"El archivo histórico {grupo}/{nombre} difiere de su SHA-256.")
        archivos[nombre] = archivo
    return archivos


def recuperar_trial(cliente, experimento, catalogo, contexto):
    trial = cliente.get_run(RUN_TRIAL)
    parent = cliente.get_run(RUN_OPTUNA)
    tags = trial.data.tags
    if (trial.info.experiment_id != experimento or parent.info.experiment_id != experimento
            or trial.info.status != "FINISHED" or parent.info.status != "FINISHED"
            or tags.get("mlflow.parentRunId") != RUN_OPTUNA or tags.get("mlflow.runName") != TRIAL
            or tags.get("cv_artifact_path") != GRUPO_CV or tags.get("test_evaluado") != "false"):
        raise RuntimeError("No coincide la identidad del Child Run histórico.")
    with TemporaryDirectory(prefix="fraude_set5_referencia_") as tmp:
        directorio = Path(tmp)
        cv = _descargar(cliente, RUN_TRIAL, GRUPO_CV, tmp)
        resultado = _leer_json(cv / "resultado.json")
        metricas = resultado["metricas"]
        for clave, valor in metricas.items():
            np.testing.assert_allclose(trial.data.metrics[clave], valor, rtol=0, atol=1e-12, err_msg=clave)
        oof = _leer_cv(cv, contexto, metricas)
        folds = pd.read_csv(cv / "folds.csv", float_precision="round_trip").set_index("fold")
        archivo = _archivos_verificados(cliente, RUN_TRIAL, "finalista", ("configuracion.json",),
                                        directorio / "configuracion")
        efectiva = _leer_json(archivo["configuracion.json"])
        archivos = _archivos_verificados(cliente, RUN_OPTUNA, "informe", ("importancias.csv", "sensibilidad_importancias.csv"),
                                         directorio / "importancia")
        importancia = pd.read_csv(archivos["importancias.csv"])
        sensibilidad = pd.read_csv(archivos["sensibilidad_importancias.csv"])
    params = resultado["params"]
    if (set(params) != ESPACIO.keys() or len(contexto["X"].columns) != 30
            or efectiva["hiperparametros"] != resultado["hiperparametros_efectivos"]):
        raise ValueError("Los parámetros del pipeline y los parámetros de los folds difieren.")
    config = {
        "id": TRIAL, "set": "4", "algoritmo": "xgboost", "hiperparametros": params,
        "balanceo": configurar_smote(42, sampling_strategy=.005, k_neighbors=5),
        "columnas_escaladas": tuple(contexto["X"].columns), "confusion_oof_doble": True,
        "fase_escalado": efectiva["fase_escalado"],
    }
    reconstruida = configuracion_efectiva(config, catalogo, contexto) | {
        "tuning": True, "sampler_neighbor_cache_serialized": False,
    }
    if json_canonico(reconstruida) != json_canonico(efectiva):
        raise ValueError("Las bibliotecas, los folds o la configuración actual difieren de Trial_035.")
    return {"config": config, "efectiva": efectiva, "folds": folds, "metricas": metricas, "oof": oof,
            "importancia": importancia, "sensibilidad": sensibilidad, "optuna_identity": tags["optuna_identity"]}


def puntos_arboles(total):
    puntos = (1, 5, 10, 25, 50, 75, 100, *[round(total * i / 20) for i in range(1, 21)])
    return sorted({n for n in puntos if 0 < n <= total})


def subconjuntos(train, y, fold, semilla):
    etiquetas = y.iloc[train].to_numpy()
    rng = np.random.default_rng(np.random.SeedSequence([semilla, fold]))
    negativos, positivos = [rng.permutation(np.flatnonzero(etiquetas == clase)) for clase in (0, 1)]
    for porcentaje in PROPORCIONES:
        n = round(len(train) * porcentaje / 100)
        fraudes = round(len(positivos) * porcentaje / 100)
        offsets = np.sort(np.r_[negativos[:n - fraudes], positivos[:fraudes]])
        yield porcentaje, train[offsets]


def especificar(referencia, contexto):
    total = referencia["config"]["hiperparametros"]["n_estimators"]
    diseno = {
        "referencia": RUN_TRIAL, "estudio": RUN_OPTUNA, "identidad_optuna": referencia["optuna_identity"],
        "pipeline": referencia["efectiva"], "arboles": puntos_arboles(total), "proporciones": list(PROPORCIONES),
        "subconjuntos": "permutaciones por clase y fold con SeedSequence([42, fold]); prefijos anidados",
        "semilla": contexto["opciones"]["semilla"], "atol_metricas": ATOL_METRICAS,
        "atol_probabilidades": ATOL_PROBABILIDADES, "version_diagnostico": 1,
    }
    identidad = huella(diseno)
    carpeta = Path(gettempdir()) / f"fraude-set5-{identidad[:16]}"
    return carpeta, identidad, diseno


def _metricas(y, prob, opciones):
    metricas = calcular_metricas(y, prob, opciones["umbral"], opciones["beta"])
    metricas["brier_score"] = float(np.mean((np.asarray(y) - prob) ** 2))
    return metricas


def _evaluar_fold(referencia, catalogo, contexto, fold, train, val, porcentaje, puntos):
    X, y, opciones = (contexto[k] for k in ("X", "y", "opciones"))
    y_train, y_val = y.iloc[train], y.iloc[val]
    X_train, X_val = X.iloc[train], X.iloc[val]
    n_pos = int(y_train.sum())
    n_neg = len(train) - n_pos
    if n_pos <= 5 or int(n_neg * .005) <= n_pos:
        raise ValueError(f"SMOTE 0,005 con k=5 inviable. Fold {fold}, {porcentaje} %, {n_pos} fraudes y {n_neg} legítimas.")
    with remuestreo.medir_remuestreo() as muestras, escalado_audit.medir_escalado() as escalados:
        modelo, segundos = entrenar_modelo(referencia["config"], catalogo, X_train, y_train, opciones["hilos"])
    auditoria = _auditar_fase_escalado(escalados, muestras, contexto | {"folds": ((train, val),)},
                                      referencia["efectiva"], incluir_refit=False).iloc[0].to_dict()
    sinteticos = auditoria["fraudes_sinteticos"]
    auditoria.update(fold=fold, porcentaje=porcentaje, originales=len(train), validacion=len(val),
                     fraudes_totales=n_pos + sinteticos, proporcion_efectiva=(n_pos + sinteticos) / n_neg)
    preprocesador = modelo.named_steps["preprocesamiento"]
    estimador = modelo.named_steps["modelo"]
    total = referencia["config"]["hiperparametros"]["n_estimators"]
    if estimador.get_booster().num_boosted_rounds() != total or list(estimador.classes_) != [0, 1]:
        raise ValueError("El clasificador entrenado difiere de la cantidad de rondas o clases esperadas.")
    filas = []
    with threadpool_limits(limits=opciones["hilos"]):
        fit, validacion = preprocesador.transform(X_train), preprocesador.transform(X_val)
        for n in puntos:
            p_train = estimador.predict_proba(fit, iteration_range=(0, n))[:, 1]
            p_val = estimador.predict_proba(validacion, iteration_range=(0, n))[:, 1]
            fila = {"fold": fold, "arboles": n, "porcentaje": porcentaje, "training_time": segundos}
            for parte, y_real, p in (("train", y_train, p_train), ("val", y_val, p_val)):
                fila.update({f"{parte}_{k}": v for k, v in _metricas(y_real, p, opciones).items()})
            filas.append(fila)
    verificacion = None
    if porcentaje == 100:
        historico = referencia["folds"].loc[fold]
        comunes = historico.index.intersection(filas[-1].keys()).difference(["training_time", "fold"])
        diferencias = (pd.Series(filas[-1])[comunes] - historico[comunes]).abs()
        np.testing.assert_allclose(diferencias, 0., rtol=0, atol=ATOL_METRICAS, err_msg=f"Métricas históricas de fold {fold}")
        diferencia_oof = float(np.max(np.abs(p_val - referencia["oof"][val])))
        np.testing.assert_allclose(diferencia_oof, 0., rtol=0, atol=ATOL_PROBABILIDADES, err_msg=f"OOF histórico de fold {fold}")
        verificacion = {"fold": fold, "delta_max_metrica": float(diferencias.max()), "delta_max_oof": diferencia_oof}
    return {"filas": filas, "auditoria": auditoria, "verificacion": verificacion}


def _cache_ajuste(ruta, referencia, catalogo, contexto, fold, train, val, porcentaje, puntos, progreso):
    indices_sha256 = huella_indices(contexto["y"].index[train])
    if ruta.exists():
        paquete = _leer_json(ruta)
        if paquete["sha256"] != huella(paquete["datos"]):
            raise RuntimeError(f"Falló la huella del archivo local {ruta.name}.")
        datos = paquete["datos"]
        if (datos["auditoria"]["train_sha256"] != indices_sha256
                or [r["arboles"] for r in datos["filas"]] != puntos):
            raise RuntimeError(f"El ajuste guardado {ruta.name} difiere del diseño.")
        return datos
    datos = _evaluar_fold(referencia, catalogo, contexto, fold, train, val, porcentaje, puntos)
    tmp = ruta.with_suffix(".tmp")
    _escribir_json(tmp, {"datos": datos, "sha256": huella(datos)})
    tmp.replace(ruta)
    progreso(f"Fold {fold} · {porcentaje} % · PR-AUC validación {datos['filas'][-1]['val_pr_auc']:.6f}")
    return datos


def ejecutar_diagnostico(referencia, catalogo, contexto, carpeta, diseno, progreso=print):
    carpeta.mkdir(parents=True, exist_ok=True)
    cache = carpeta / "ajustes"
    cache.mkdir(exist_ok=True)
    arboles, aprendizaje, auditorias, controles = [], [], [], []
    with bloquear(carpeta / "ejecucion.lock"), parallel_config(backend="threading"):
        diseno_ruta = carpeta / "diseno.json"
        if diseno_ruta.exists() and json_canonico(_leer_json(diseno_ruta)) != json_canonico(diseno):
            raise RuntimeError("El directorio de resultados pertenece a otro diagnóstico.")
        if not diseno_ruta.exists():
            _escribir_json(diseno_ruta, diseno)
        for fold, (train, val) in enumerate(contexto["folds"], 1):
            total = _cache_ajuste(cache / f"{fold}-100.json", referencia, catalogo, contexto, fold, train, val,
                                  100, diseno["arboles"], progreso)
            arboles.extend(total["filas"])
            aprendizaje.append(total["filas"][-1])
            auditorias.append(total["auditoria"])
            controles.append(total["verificacion"])
        for fold, (train, val) in enumerate(contexto["folds"], 1):
            for porcentaje, subset in subconjuntos(train, contexto["y"], fold, diseno["semilla"]):
                if porcentaje == 100:
                    np.testing.assert_array_equal(subset, train)
                    continue
                parcial = _cache_ajuste(cache / f"{fold}-{porcentaje}.json", referencia, catalogo, contexto, fold, subset,
                                        val, porcentaje, [diseno["arboles"][-1]], progreso)
                aprendizaje.extend(parcial["filas"])
                auditorias.append(parcial["auditoria"])
    return {
        "arboles_folds": pd.DataFrame(arboles),
        "aprendizaje_folds": pd.DataFrame(aprendizaje).sort_values(["porcentaje", "fold"]),
        "remuestreo": pd.DataFrame(auditorias).sort_values(["porcentaje", "fold"]),
        "reproduccion": pd.DataFrame(controles),
    }
