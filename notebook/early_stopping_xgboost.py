"""Early Stopping anidado sobre las particiones originales de Trial_035."""

from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.metrics import auc, precision_recall_curve
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from xgboost.callback import EarlyStopping

import escalado_audit
import remuestreo
from experimentos import calcular_metricas, crear_pipeline, entrenar_modelo, huella_indices, probabilidad_positiva
from optuna_registro import _buscar
from optuna_xgboost import bloquear, huella
from overfitting_xgboost import RUN_OPTUNA, RUN_TRIAL, TRIAL, _archivos_verificados, _metricas, recuperar_trial
from registro_mlflow import _auditar_fase_escalado, _escribir_json, _leer_json, _metricas_calibracion


PARENT = "FASE2_SET6_EarlyStopping_Trial035"
RUN_SET5 = "2962e2ab62d34ba0951606153c84b1c8"
PACIENCIA = {"EXP-61": 25, "EXP-62": 50, "EXP-63": 100}
MAX_RONDAS = 800
FRACCION = .20
TAGS = {
    "phase": "2", "set": "6", "stage": "early_stopping", "reference_trial": TRIAL,
    "reference_run_id": RUN_TRIAL, "diagnostic_run_id": RUN_SET5, "optuna_parent_run_id": RUN_OPTUNA,
    "algorithm": "XGBoost", "balancing_method": "smote", "sampling_strategy": "0.005", "k_neighbors": "5",
    "scaling_method": "robust", "scaling_scope": "full", "max_boosting_rounds": "800",
    "monitoring_fraction": "0.20", "test_evaluado": "false",
}


def recuperar_evidencia(cliente, experimento, catalogo, contexto):
    referencia = recuperar_trial(cliente, experimento, catalogo, contexto)
    run5 = cliente.get_run(RUN_SET5)
    if (run5.info.status != "FINISHED" or run5.info.experiment_id != experimento
            or run5.data.tags.get("reference_run_id") != RUN_TRIAL):
        raise RuntimeError("El diagnóstico histórico no coincide con Trial_035.")
    with TemporaryDirectory(prefix="fraude_set6_antecedente_") as tmp:
        ruta = _archivos_verificados(cliente, RUN_SET5, "diagnostico", ("analisis.json", "arboles_folds.csv"), Path(tmp) / "set5")
        antecedente = _leer_json(ruta["analisis.json"])
        folds_set5 = pd.read_csv(ruta["arboles_folds.csv"], float_precision="round_trip").query("arboles == 500").set_index("fold")
    assert antecedente["arboles_historicos"] == referencia["config"]["hiperparametros"]["n_estimators"] == 500
    for metrica in ("train_pr_auc", "val_pr_auc", "val_brier_score"):
        np.testing.assert_allclose(folds_set5[metrica], referencia["folds"][metrica], rtol=0, atol=1e-8)
    referencia["folds"] = referencia["folds"].join(folds_set5[["train_brier_score"]], validate="one_to_one")
    referencia["metricas"]["train_brier_score_mean"] = float(folds_set5["train_brier_score"].mean())
    referencia["metricas"]["train_brier_score_std"] = float(folds_set5["train_brier_score"].std(ddof=1))
    referencia["set5"] = antecedente
    return referencia


def preparar_particiones(contexto):
    y = contexto["y"]
    particiones, auditoria = [], []
    for fold, (train, val) in enumerate(contexto["folds"], 1):
        interno, monitor = train_test_split(train, test_size=FRACCION, random_state=42,
                                            shuffle=True, stratify=y.iloc[train])
        np.testing.assert_array_equal(np.sort(np.r_[interno, monitor]), np.sort(train))
        assert not np.intersect1d(interno, monitor).size and not np.intersect1d(train, val).size
        particiones.append((interno, monitor, train, val))
        for conjunto, idx in (("interno", interno), ("monitor", monitor), ("train_externo", train), ("validacion", val)):
            fraudes = int(y.iloc[idx].sum())
            auditoria.append({"fold": fold, "particion": conjunto, "filas": len(idx), "fraudes": fraudes,
                              "legitimas": len(idx) - fraudes, "indices_sha256": huella_indices(y.index[idx])})
    return particiones, pd.DataFrame(auditoria)


def especificar(referencia, auditoria):
    diseno = {
        "pipeline_referencia": referencia["efectiva"], "referencia": RUN_TRIAL, "diagnostico": RUN_SET5,
        "optuna_parent": RUN_OPTUNA, "particiones": auditoria.to_dict("records"), "paciencias": PACIENCIA,
        "max_rondas": MAX_RONDAS, "fraccion_monitor": FRACCION, "semilla": 42, "min_delta": 0.0,
        "monitorizacion": "PR-AUC trapezoidal de validation_0 (binary:logistic)", "version": 1,
    }
    identidad = huella(diseno)
    return Path(gettempdir()) / f"fraude-set6-{identidad[:16]}", identidad, diseno


def buscar_parent(cliente, experimento, identidad):
    run = _buscar(cliente, experimento, f"tags.`mlflow.runName` = '{PARENT}'")
    if run and run.data.tags.get("experiment_identity") != identidad:
        raise RuntimeError("Existe un Parent Run del SET 6 con otra identidad.")
    return run


def buscar_hijo(cliente, experimento, identidad, exp, parent=None):
    run = _buscar(cliente, experimento, f"tags.experiment_id = '{exp}'")
    if run and (not parent or run.data.tags.get("experiment_identity") != huella({"set6": identidad, "exp": exp})
                or run.data.tags.get("mlflow.parentRunId") != parent.info.run_id):
        raise RuntimeError(f"{exp} ya está ocupado por otro experimento.")
    return run


def verificar_identificadores(cliente, experimento, identidad):
    parent = buscar_parent(cliente, experimento, identidad)
    hijos = {exp: buscar_hijo(cliente, experimento, identidad, exp, parent) for exp in PACIENCIA}
    return parent, hijos


def pr_auc_trapezoidal(y, probabilidades):
    """Métrica del estimador con objetivo logístico incorporado."""
    if not np.isfinite(probabilidades).all() or np.any((probabilidades < 0) | (probabilidades > 1)):
        raise ValueError("La métrica de monitorización requiere probabilidades finitas entre cero y uno.")
    precision, recall, _ = precision_recall_curve(y, probabilidades, pos_label=1)
    return float(auc(recall, precision))


def reconstruir_decision(historial, paciencia):
    mejor = 0
    detencion = None
    for i, valor in enumerate(historial):
        if valor > historial[mejor]:
            mejor = i
        elif i - mejor >= paciencia:
            detencion = i + 1
            break
    rondas = detencion if detencion is not None else len(historial)
    if detencion is None and rondas != MAX_RONDAS:
        raise ValueError("La trayectoria compartida no alcanza a determinar esta detención.")
    return {"best_iteration": mejor, "best_score": historial[mejor], "arboles": mejor + 1,
            "rondas_ejecutadas": rondas, "ronda_detencion": detencion, "rondas_sin_mejora": rondas - mejor - 1,
            "fin": "early_stopping" if detencion is not None else "limite_800", "delta_arboles_vs_500": mejor + 1 - 500}


def _monitorear(referencia, catalogo, contexto, fold, interno, monitor):
    X, y, opciones = (contexto[k] for k in ("X", "y", "opciones"))
    config = referencia["config"]
    pipeline = crear_pipeline(config, catalogo)
    prep, smote, estimador = (pipeline.named_steps[k] for k in ("preprocesamiento", "balanceo", "modelo"))
    callback = EarlyStopping(rounds=100, metric_name="pr_auc_trapezoidal", data_name="validation_0",
                             maximize=True, save_best=False, min_delta=0.)
    estimador.set_params(n_estimators=MAX_RONDAS, eval_metric=pr_auc_trapezoidal,
                         disable_default_eval_metric=True, callbacks=[callback])
    y_interno, y_monitor = y.iloc[interno], y.iloc[monitor]
    with remuestreo.medir_remuestreo() as muestras, escalado_audit.medir_escalado() as escalados, threadpool_limits(
        limits=opciones["hilos"],
    ):
        fit = prep.fit_transform(X.iloc[interno], y_interno)
        eval_X = prep.transform(X.iloc[monitor])
        if eval_X.shape != X.iloc[monitor].shape or not np.isfinite(eval_X).all():
            raise ValueError("El escalado de monitorización alteró las dimensiones o produjo valores no finitos.")
        fit_balanceado, y_balanceado = smote.fit_resample(fit, y_interno)
        inicio = perf_counter()
        estimador.fit(fit_balanceado, y_balanceado, eval_set=[(eval_X, y_monitor)], verbose=False)
        segundos = perf_counter() - inicio
        historial = estimador.evals_result()["validation_0"]["pr_auc_trapezoidal"]
        decisiones = {exp: reconstruir_decision(historial, p) for exp, p in PACIENCIA.items()}
        largo = decisiones["EXP-63"]
        assert largo["best_iteration"] == estimador.best_iteration
        assert largo["rondas_ejecutadas"] == len(historial) == estimador.get_booster().num_boosted_rounds()
        np.testing.assert_allclose(largo["best_score"], estimador.best_score, rtol=0, atol=1e-12)
        for n in sorted({len(historial), *(d["arboles"] for d in decisiones.values())}):
            prob = estimador.predict_proba(eval_X, iteration_range=(0, n))[:, 1]
            historica = calcular_metricas(y_monitor, prob, opciones["umbral"], opciones["beta"])["pr_auc"]
            np.testing.assert_allclose(pr_auc_trapezoidal(y_monitor, prob), historica, rtol=0, atol=1e-12)
            np.testing.assert_allclose(historial[n-1], historica, rtol=0, atol=5e-7)
    auditoria = _auditar_fase_escalado(escalados, muestras, contexto | {"folds": ((interno, monitor),)},
                                      referencia["efectiva"], incluir_refit=False).iloc[0].to_dict()
    auditoria.update(fold=fold, etapa="monitorizacion", arboles=len(historial), training_time=segundos)
    return {"historial": historial, "decisiones": decisiones, "auditoria": auditoria}


def _reentrenar(referencia, catalogo, contexto, fold, train, val, n, *, inspeccionar=None):
    X, y, opciones = (contexto[k] for k in ("X", "y", "opciones"))
    original = referencia["config"]
    config = original | {"hiperparametros": original["hiperparametros"] | {"n_estimators": n}}
    with remuestreo.medir_remuestreo() as muestras, escalado_audit.medir_escalado() as escalados:
        modelo, segundos = entrenar_modelo(config, catalogo, X.iloc[train], y.iloc[train], opciones["hilos"])
    assert modelo.named_steps["modelo"].get_booster().num_boosted_rounds() == n
    auditoria = _auditar_fase_escalado(escalados, muestras, contexto | {"folds": ((train, val),)},
                                      referencia["efectiva"], incluir_refit=False).iloc[0].to_dict()
    auditoria.update(fold=fold, etapa="reentrenamiento", arboles=n, training_time=segundos)
    fila = {"fold": fold, "arboles": n, "train_rows": len(train), "val_rows": len(val), "training_time": segundos}
    with threadpool_limits(limits=opciones["hilos"]):
        for parte, idx in (("train", train), ("val", val)):
            inicio = perf_counter()
            prob = probabilidad_positiva(modelo, X.iloc[idx])
            fila[f"{parte}_prediction_time"] = perf_counter() - inicio
            fila.update({f"{parte}_{k}": v for k, v in _metricas(y.iloc[idx], prob, opciones).items()})
    resultado = {"metricas": fila, "probabilidades": prob.tolist(), "auditoria": auditoria}
    if inspeccionar is not None:
        resultado["estructura"] = inspeccionar(modelo.named_steps["modelo"], fold)
    return resultado


def _cache(ruta, funcion, *args):
    if ruta.exists():
        paquete = _leer_json(ruta)
        if huella(paquete["datos"]) != paquete["sha256"]:
            raise RuntimeError(f"El checkpoint de {ruta.name} perdió integridad.")
        return paquete["datos"]
    datos = funcion(*args)
    tmp = ruta.with_suffix(".tmp")
    _escribir_json(tmp, {"datos": datos, "sha256": huella(datos)})
    tmp.replace(ruta)
    return datos


def ejecutar(referencia, catalogo, contexto, carpeta, identidad, particiones, progreso=print):
    carpeta.mkdir(parents=True, exist_ok=True)
    decisiones, historial, audit = [], [], []
    resultados = {k: [] for k in PACIENCIA}
    valores = {k: np.full(len(contexto["y"]), np.nan) for k in PACIENCIA}
    visitas = np.zeros(len(contexto["y"]), dtype=int)
    with bloquear(carpeta / "ejecucion.lock"), parallel_config(backend="threading"):
        marker = carpeta / "identidad.json"
        if marker.exists() and _leer_json(marker) != identidad:
            raise RuntimeError("El checkpoint local pertenece a otro diagnóstico.")
        if not marker.exists():
            _escribir_json(marker, identidad)
        for fold, (interno, monitor, train, val) in enumerate(particiones, 1):
            evidencia = _cache(carpeta / f"monitor-{fold}.json", _monitorear, referencia, catalogo, contexto, fold, interno, monitor)
            audit.append(evidencia["auditoria"])
            historial.extend({"fold": fold, "ronda": j, "pr_auc_monitor": p}
                             for j, p in enumerate(evidencia["historial"], 1))
            expedientes = evidencia["decisiones"]
            progreso(f"Fold {fold} · monitor {len(evidencia['historial'])} rondas · " +
                     " / ".join(f"{k} {v['arboles']} árboles" for k, v in expedientes.items()))
            por_arboles = {}
            for exp, d in expedientes.items():
                n = d["arboles"]
                if n not in por_arboles:
                    ajuste = _cache(carpeta / f"reentreno-{fold}-{n}.json", _reentrenar,
                                    referencia, catalogo, contexto, fold, train, val, n)
                    por_arboles[n] = ajuste
                    audit.append(ajuste["auditoria"])
                ajuste = por_arboles[n]
                resultados[exp].append(ajuste["metricas"])
                valores[exp][val] = ajuste["probabilidades"]
                decisiones.append({"experimento": exp, "paciencia": PACIENCIA[exp], "fold": fold, **d})
            visitas[val] += 1
            progreso(f"Fold {fold} · {len(por_arboles)} reentrenamientos externos verificados")
    if not np.all(visitas == 1) or not all(np.isfinite(p).all() for p in valores.values()):
        raise RuntimeError("La cobertura OOF del entrenamiento externo no es exacta.")
    return (pd.DataFrame(historial), pd.DataFrame(decisiones), pd.DataFrame(audit),
            {k: pd.DataFrame(v) for k, v in resultados.items()}, valores)


def resumir_cv(folds, prob, contexto):
    columnas = folds.filter(regex=r"^(train|val)_(?!rows)")
    resumen = {f"{k}_{suf}": float(v) for suf, serie in (("mean", columnas.mean()), ("std", columnas.std(ddof=1)))
               for k, v in serie.items()}
    for k in ("pr_auc", "f2_score", "mcc"):
        resumen[f"{k}_gap"] = resumen[f"train_{k}_mean"] - resumen[f"val_{k}_mean"]
    opciones = contexto["opciones"]
    resumen.update({f"oof_{k}": v for k, v in calcular_metricas(
        contexto["y"], prob, opciones["umbral"], opciones["beta"],
    ).items()})
    resumen.update(_metricas_calibracion(contexto["y"], prob))
    return resumen
