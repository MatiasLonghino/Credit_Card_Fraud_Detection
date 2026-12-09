"""Verificación del pipeline congelado, inferencia definitiva y bootstrap estratificado."""

from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

import mlflow.sklearn
import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

import escalado_audit
import remuestreo
from diagnostico_balanceo import puntos_operativos
from experimentos import calcular_metricas, catalogo_algoritmos, configuracion_efectiva, entrenar_modelo, huella_indices, json_canonico, probabilidad_positiva
from optuna_registro import _buscar, _descargar
from optuna_xgboost import ESPACIO, RUN_REFERENCIA, bloquear, huella
from overfitting_xgboost import RUN_OPTUNA, RUN_TRIAL, TRIAL, _archivos_verificados
from registro_mlflow import _auditar_fase_escalado, _escribir_json, _filas_escalado, _huellas, _leer_json, _metricas_calibracion, _muestra_train, sha_archivo
from smote_audit import configurar_smote
from threshold_informe import ARCHIVO_FIJO
from threshold_xgboost import CRITERIOS, recuperar_oof


RUN_SET5 = "2962e2ab62d34ba0951606153c84b1c8"
RUN_SET6 = "c0f1fe226fe84bb287ff3da6bca33688"
RUN_SET7 = "10397bfc21fa4772af96d237e958cab4"
RUN_SET8 = "bb0766ab16d84a43bba6a2c3368fca0a"
SHA_THRESHOLDS = "26e980f1566bbec99e5a764454b74054827a9e1e4b0003b1c5dc68f6894363a1"
UMBRAL = 0.16290046274662018
REPETICIONES = 2000
NOMBRE_RUN = "FASE2_SET9_Final_Test_Evaluation_Trial035"
GRUPO = "set9"
TAGS = {
    "phase": "2", "set": "9", "stage": "final_test_evaluation", "reference_trial": TRIAL,
    "reference_run_id": RUN_TRIAL, "threshold_run_id": RUN_SET8, "algorithm": "XGBoost", "balancing_method": "smote",
    "sampling_strategy": "0.005", "k_neighbors": "5", "scaling_method": "robust", "scaling_scope": "full",
    "n_estimators": "500", "early_stopping": "false", "primary_threshold": "TH-02", "thresholds_frozen": "true",
}
SCORES = ["pr_auc", "average_precision", "roc_auc", "log_loss", "brier_score", "probabilidad_media", "prevalencia", "sesgo_medio"]
BINARIAS = ["precision", "recall", "specificity", "accuracy", "balanced_accuracy", "f1", "f2", "mcc", "fpr", "fnr"]
BOOT_OP = ["precision", "recall", "specificity", "f1", "f2", "mcc", "balanced_accuracy"]
BOOT_SCORE = SCORES[:5]


def _run_cerrado(cliente, experimento, rid):
    run = cliente.get_run(rid)
    if run.info.status != "FINISHED" or run.info.experiment_id != experimento:
        raise RuntimeError(f"Identidad histórica inválida para {rid}.")
    return run


def recuperar_referencias(cliente, experimento):
    oof, metricas, oof_id, configuracion = recuperar_oof(cliente, experimento, incluir_config=True)
    run8 = _run_cerrado(cliente, experimento, RUN_SET8)
    tags = run8.data.tags
    if (tags.get("thresholds_frozen") != "true" or tags.get("thresholds_sha256") != SHA_THRESHOLDS
            or tags.get("reference_run_id") != RUN_TRIAL or tags.get("test_evaluado") != "false"):
        raise RuntimeError("El SET 8 no confirma el congelamiento histórico.")
    archivos = {
        "set4": (RUN_OPTUNA, "informe", ("finalistas.json",)),
        "set5": (RUN_SET5, "diagnostico", ("analisis.json", "arboles_folds.csv")),
        "set6": (RUN_SET6, "set6", ("decision.json", "comparacion.csv")),
        "set7": (RUN_SET7, "set7", ("decision.json", "comparacion.csv")),
        "set8": (RUN_SET8, "set8", (ARCHIVO_FIJO, "impacto_incremental.csv")),
    }
    antecedentes = {}
    with TemporaryDirectory(prefix="fraude_set9_referencia_") as tmp:
        for k, (rid, grupo, nombres) in archivos.items():
            _run_cerrado(cliente, experimento, rid)
            paths = _archivos_verificados(cliente, rid, grupo, nombres, Path(tmp) / k)
            antecedentes[k] = {nombre: (_leer_json(ruta) if ruta.suffix == ".json" else
                                        pd.read_csv(ruta, float_precision="round_trip")) for nombre, ruta in paths.items()}
            if k == "set8":
                bytes_thresholds = paths[ARCHIVO_FIJO].read_bytes()
                if sha_archivo(paths[ARCHIVO_FIJO]) != SHA_THRESHOLDS:
                    raise RuntimeError("El JSON de umbrales no coincide con la huella congelada.")
    fijo = antecedentes["set8"][ARCHIVO_FIJO]
    t = pd.DataFrame(fijo["thresholds"]).set_index("id")
    if (fijo["oof"] != oof_id or fijo["principal"] != "TH-02" or fijo["run_id_trial"] != RUN_TRIAL
            or fijo["regla"] != "probabilidad_fraude >= threshold" or list(t.index) != list(CRITERIOS)
            or t.at["TH-02", "rol"] != "principal" or t.at["TH-02", "threshold"] != UMBRAL
            or t.at["TH-01", "threshold"] != .5):
        raise RuntimeError("Los umbrales congelados no corresponden al Trial_035 verificado.")
    for fila in t.itertuples():
        assert float(fila.threshold_decimal) == fila.threshold
    assert antecedentes["set4"]["finalistas.json"]["35"] == RUN_TRIAL
    assert all(antecedentes[k]["decision.json"]["candidato"] == TRIAL for k in ("set6", "set7"))
    if configuracion["hiperparametros"]["early_stopping_rounds"] is not None:
        raise RuntimeError("El modelo histórico tiene Early Stopping activo.")
    set5_folds = antecedentes["set5"]["arboles_folds.csv"].query("arboles == 500")
    np.testing.assert_allclose(set5_folds["train_pr_auc"].mean(), metricas["train_pr_auc_mean"], atol=1e-8, rtol=0)
    anteriores = {}
    for exp, rid in (("EXP-15", None), ("EXP-50", "3eddf741c9e94958a46682fad08f6053"), ("EXP-51", RUN_REFERENCIA)):
        run = _run_cerrado(cliente, experimento, rid) if rid else _buscar(cliente, experimento, "tags.experiment_id = 'EXP-15'")
        if run is None or run.info.status != "FINISHED":
            raise RuntimeError(f"Falta el antecedente de {exp}.")
        anteriores[exp] = {"run_id": run.info.run_id, "metricas": run.data.metrics}
    return {"oof": oof, "metricas": metricas, "oof_id": oof_id, "config": configuracion, "fijo": fijo, "umbrales": t,
            "bytes_thresholds": bytes_thresholds, "antecedentes": antecedentes, "anteriores": anteriores}


def verificar_particiones(raiz, ref):
    ruta = Path(raiz) / "dataset/raw/creditcard.csv"
    configuracion = ref["config"]
    datos = configuracion["datos"]
    if sha_archivo(ruta) != datos["dataset_sha256"]:
        raise RuntimeError("El dataset original no coincide con la huella histórica.")
    base = pd.read_csv(ruta, float_precision="round_trip")
    X, y = base.drop(columns="Class"), base["Class"]
    if y.value_counts().to_dict() != {0: 284315, 1: 492} or list(X) != datos["predictoras"] or len(X.columns) != 30:
        raise RuntimeError("Cambió el orden de predictoras o la distribución histórica.")
    train, test = train_test_split(base.index.to_numpy(), test_size=.20, random_state=42, stratify=y, shuffle=True)
    assert not np.intersect1d(train, test).size and len(train) + len(test) == len(base)
    if huella_indices(train) != datos["train_sha256"] or huella_indices(test) != datos["test_sha256"]:
        raise RuntimeError("Las huellas de la división 80/20 difieren de las originales.")
    Xtr, Xte, ytr, yte = X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test]
    assert ytr.value_counts().to_dict() == {0: 227451, 1: 394} and yte.value_counts().to_dict() == {0: 56864, 1: 98}
    np.testing.assert_array_equal(train, ref["oof"]["observacion"])
    np.testing.assert_array_equal(ytr, ref["oof"]["clase_real"])
    return {"X": Xtr, "y": ytr, "X_test": Xte, "y_test": yte, "opciones": configuracion["opciones"], "folds": ()}


def preparar_pipeline(cliente, ref, destino):
    try:
        salida = _descargar(cliente, RUN_TRIAL, "finalista", destino)
        if _leer_json(salida / "configuracion.json") != ref["config"]:
            raise RuntimeError("La configuración del modelo descargado difiere de la referencia verificada.")
        pipeline = mlflow.sklearn.load_model(str(salida / "modelo"))
        _verificar_pipeline(pipeline, ref["config"])
        auditoria = pd.read_csv(salida / "auditoria_escalado.csv", dtype={"fold": str})
        control = _leer_json(salida / "probabilidades_control.json")
        return pipeline, auditoria, control, _huellas(salida / "modelo"), None
    except (OSError, ValueError, RuntimeError, mlflow.MlflowException) as error:
        return None, None, None, None, str(error)


def _verificar_pipeline(pipeline, configuracion):
    if list(pipeline.named_steps) != ["preprocesamiento", "balanceo", "modelo"]:
        raise ValueError("El orden de las etapas del pipeline es incorrecto.")
    prep, smote, xgb = pipeline.named_steps.values()
    robust = prep.named_transformers_["robust"]
    columnas = configuracion["datos"]["predictoras"]
    params = {k: ("NaN" if isinstance(v, (float, np.floating)) and np.isnan(v) else v) for k, v in xgb.get_params().items()}
    if (json_canonico(params) != json_canonico(configuracion["hiperparametros"])
            or list(prep.feature_names_in_) != columnas or list(robust.feature_names_in_) != columnas
            or json_canonico(robust.get_params()) != json_canonico(configuracion["preprocesamiento"]["escalador"])
            or smote.get_params(deep=False) != configuracion["balanceo"]["params"]
            or list(xgb.classes_) != [0, 1] or xgb.get_booster().num_boosted_rounds() != 500 or hasattr(smote, "nn_k_")):
        raise ValueError("El pipeline no reproduce la identidad efectiva, el escalado, SMOTE o los 500 árboles.")


def inferir(pipeline, originales, columnas, threshold=UMBRAL):
    if list(originales.columns) != list(columnas) or not originales.index.is_unique:
        raise ValueError("Los nombres y el orden de las 30 variables o los índices difieren de la firma.")
    prob = probabilidad_positiva(pipeline, originales).astype(float)
    if len(prob) != len(originales) or not np.isfinite(prob).all() or (prob < 0).any() or (prob > 1).any():
        raise RuntimeError("El pipeline produjo probabilidades inválidas o incompletas.")
    return pd.DataFrame({"probabilidad_fraude": prob, "prediccion": (prob >= threshold).astype(int)}, index=originales.index)


def _refit(ref, particiones, temporal):
    efectiva = ref["config"]
    params = {k: efectiva["hiperparametros"][k] for k in ESPACIO}
    catalogo = catalogo_algoritmos(42)
    configuracion = {"id": TRIAL, "set": "4", "algoritmo": "xgboost", "hiperparametros": params,
                      "balanceo": configurar_smote(42, sampling_strategy=.005, k_neighbors=5),
                      "columnas_escaladas": tuple(efectiva["datos"]["predictoras"]), "confusion_oof_doble": True,
                      "fase_escalado": efectiva["fase_escalado"]}
    # Los hashes y opciones de los folds originales se verificaron al recuperar OOF.
    contexto = particiones | {"metadatos": efectiva["datos"], "versiones": efectiva["versiones"]}
    reconstruida = configuracion_efectiva(configuracion, catalogo, contexto) | {
        "tuning": True, "sampler_neighbor_cache_serialized": False,
    }
    if json_canonico(reconstruida) != json_canonico(efectiva):
        raise RuntimeError("La configuración local no permite reproducir exactamente el refit.")
    modelo_dir = temporal / "modelo_refit"
    auditoria_ruta = temporal / "auditoria_refit.csv"
    if modelo_dir.exists() and auditoria_ruta.exists():
        modelo = mlflow.sklearn.load_model(str(modelo_dir))
        return modelo, pd.read_csv(auditoria_ruta, dtype={"fold": str}), _huellas(modelo_dir)
    with parallel_config(backend="threading"), remuestreo.medir_remuestreo() as muestreo, escalado_audit.medir_escalado() as escalado:
        modelo, _ = entrenar_modelo(configuracion, catalogo, particiones["X"], particiones["y"], particiones["opciones"]["hilos"])
    auditoria = _auditar_fase_escalado(escalado, muestreo, contexto, efectiva)
    del modelo.named_steps["balanceo"].nn_k_
    _verificar_pipeline(modelo, efectiva)
    muestra = _muestra_train(particiones)
    firma = mlflow.models.infer_signature(muestra, modelo.predict_proba(muestra))
    mlflow.sklearn.save_model(modelo, str(modelo_dir), signature=firma, pyfunc_predict_fn="predict_proba",
                             code_paths=[escalado_audit.__file__, remuestreo.__file__, configurar_smote.__code__.co_filename])
    auditoria.to_csv(auditoria_ruta, index=False)
    return modelo, auditoria, _huellas(modelo_dir)


def especificar(ref):
    diseno = {"version": 1, "trial": RUN_TRIAL, "modelo_congelado": ref["config"], "threshold_run_id": RUN_SET8,
              "thresholds_sha256": SHA_THRESHOLDS, "oof_sha256": ref["oof_id"]["csv_sha256"],
              "bootstrap": {"n": REPETICIONES, "seed": 42, "metodo": "percentiles estratificados", "nivel": .95}}
    identidad = huella(diseno)
    return Path(gettempdir()) / f"fraude-set9-{identidad[:16]}", identidad, diseno


def _recuperar_test(cliente, experimento, identidad):
    run = _buscar(cliente, experimento, f"tags.`mlflow.runName` = '{NOMBRE_RUN}'")
    if run is None:
        return None
    if run.data.tags.get("experiment_identity") != identidad:
        raise RuntimeError("Existe un run de evaluación con otra identidad.")
    if run.data.tags.get("final_evaluation") != "true":
        return None
    with TemporaryDirectory(prefix="fraude_set9_test_") as tmp:
        carpeta = _descargar(cliente, run.info.run_id, GRUPO, tmp)
        return pd.read_csv(carpeta / "test_predictions.csv", float_precision="round_trip")


def predecir(cliente, experimento, ref, particiones, recuperado, temporal, identidad):
    temporal.mkdir(parents=True, exist_ok=True)
    modelo, auditoria, control, huellas, error = recuperado
    with bloquear(temporal / "evaluacion.lock"), threadpool_limits(limits=particiones["opciones"]["hilos"]):
        if modelo is None:
            modelo, auditoria, huellas = _refit(ref, particiones, temporal)
        _verificar_pipeline(modelo, ref["config"])
        dat = ref["config"]["datos"]
        esperada = pd.DataFrame(_filas_escalado(particiones, ref["config"]))
        pd.testing.assert_frame_equal(auditoria[esperada.columns].reset_index(drop=True), esperada, check_dtype=False)
        assert esperada.loc[0, "train_sha256"] == dat["train_sha256"]
        assert esperada.loc[0, ["legitimas", "fraudes_reales", "fraudes_sinteticos", "filas_ajuste"]].tolist() == [227451, 394, 743, 228588]
        control_pred = inferir(modelo, _muestra_train(particiones), dat["predictoras"])["probabilidad_fraude"].to_numpy()
        if control is not None:
            np.testing.assert_allclose(control_pred, control, atol=1e-12, rtol=1e-10)
        else:
            cargado = mlflow.sklearn.load_model(str(temporal / "modelo_refit"))
            np.testing.assert_allclose(inferir(cargado, _muestra_train(particiones), dat["predictoras"])[
                "probabilidad_fraude"], control_pred, atol=1e-12, rtol=1e-10)
        modelo_ref = {"origen": "historico" if error is None else "refit", "run_id_historico": RUN_TRIAL,
                      "ruta_modelo": "finalista/modelo" if error is None else f"{GRUPO}/modelo_refit",
                      "archivos_sha256": huellas, "model_identity": huella(huellas), "motivo_refit": error,
                      "control_atol": 1e-12, "control_rtol": 1e-10, "train_sha256": dat["train_sha256"]}
        cache = temporal / "predicciones.json"
        if cache.exists():
            anterior = _leer_json(cache)
            if huella(anterior["datos"]) != anterior["sha256"] or anterior["modelo"] != modelo_ref["model_identity"]:
                raise RuntimeError("La evidencia local de inferencia difiere del modelo registrado.")
            train, test = (np.asarray(anterior["datos"][k], dtype=float) for k in ("train", "test"))
        else:
            train = inferir(modelo, particiones["X"], dat["predictoras"])["probabilidad_fraude"].to_numpy()
            remoto = _recuperar_test(cliente, experimento, identidad)
            if remoto is None:
                test = inferir(modelo, particiones["X_test"], dat["predictoras"])["probabilidad_fraude"].to_numpy()
            else:
                np.testing.assert_array_equal(remoto["observacion"], particiones["y_test"].index)
                np.testing.assert_array_equal(remoto["clase_real"], particiones["y_test"])
                test = remoto["probabilidad_fraude"].to_numpy()
            datos = {"train": train.tolist(), "test": test.tolist()}
            tmp = cache.with_suffix(".tmp")
            _escribir_json(tmp, {"datos": datos, "sha256": huella(datos), "modelo": modelo_ref["model_identity"]})
            tmp.replace(cache)
    assert train.shape == (227845,) and test.shape == (56962,)
    assert all(np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all() for p in (train, test))
    return {"Train completo": train, "Test": test, "OOF": ref["oof"]["probabilidad_fraude"].to_numpy()}, auditoria, modelo_ref


def metricas_score(y, prob):
    puntuales = calcular_metricas(y, prob, UMBRAL, 2)
    return {k: puntuales[k] for k in SCORES[:4]} | {
        k.removeprefix("oof_"): v for k, v in _metricas_calibracion(y, prob).items()
    } | {"prevalencia": float(np.mean(y))}


def tabla_umbrales(y, prob, umbrales):
    cortes = puntos_operativos(y, prob, umbrales=umbrales["threshold"]).set_index("threshold")
    t = cortes.loc[umbrales["threshold"]].set_axis(umbrales.index).copy()
    t.insert(0, "threshold", umbrales["threshold"])
    t["accuracy"] = (t["tn"] + t["tp"]) / len(y)
    t["alertas"] = t["tp"] + t["fp"]
    t["fraccion_alertada"] = t["alertas"] / len(y)
    t["fraudes_detectados"] = t["tp"]
    t["fraudes_no_detectados"] = t["fn"]
    t["fp_por_1000_legitimas"] = t["fp"] * 1000 / (t["tn"] + t["fp"])
    t["fp_por_fraude_detectado"] = t["fp"].div(t["tp"].where(t["tp"].gt(0)))
    for k in ("tp", "fp", "alertas"):
        t[f"delta_{k}"] = t[k] - t.at["TH-01", k]
    t["cumple_objetivo_recall"] = [None if pd.isna(obj) else bool(r >= obj)
                                  for r, obj in zip(t["recall"], umbrales["objetivo_recall"], strict=True)]
    return t


def _metricas_ponderadas(positivos, negativos, score, cortes):
    acumulados_pos = np.r_[0, np.cumsum(positivos)]
    acumulados_neg = np.r_[0, np.cumsum(negativos)]
    n1, n0 = acumulados_pos[-1], acumulados_neg[-1]
    tp, fp = acumulados_pos[cortes], acumulados_neg[cortes]
    fn, tn = n1 - tp, n0 - fp

    def dividir(a, b):
        return np.divide(a, b, out=np.zeros_like(b, dtype=float), where=b != 0)

    prec, recall = dividir(tp, tp + fp), tp / n1
    especificidad = tn / n0
    tasas = np.stack([prec, recall, especificidad, dividir(2*tp, 2*tp+fp+fn), dividir(5*tp, 5*tp+fp+4*fn),
                      dividir(tp*tn-fp*fn, np.sqrt((tp+fp).astype(float)*n1*n0*(tn+fn))),
                      (recall + especificidad)/2], axis=1)
    presentes = (positivos + negativos) > 0
    p, r = acumulados_pos[1:][presentes], acumulados_neg[1:][presentes]
    precision = np.r_[1., p/(p+r)]
    recalls = np.r_[0., p/n1]
    pr_auc = np.trapezoid(precision, recalls)
    ap = np.sum(np.diff(recalls) * precision[1:])
    roc_auc = np.sum(positivos * (n0 - acumulados_neg[1:] + .5*negativos)) / (n0*n1)
    eps = np.finfo(float).eps
    prob = np.clip(score, eps, 1-eps)
    log_loss = -np.sum(positivos*np.log(prob) + negativos*np.log1p(-prob))/(n0+n1)
    brier = np.sum(positivos*(1-score)**2 + negativos*score**2)/(n0+n1)
    return tasas, np.array([pr_auc, ap, roc_auc, log_loss, brier])


def bootstrap(y, prob, umbrales, scores_test, tabla, progreso=print):
    y = np.asarray(y)
    prob = np.asarray(prob, dtype=float)
    score, grupo = np.unique(prob, return_inverse=True)
    grupo = len(score)-1-grupo
    score = score[::-1]
    p0, p1 = grupo[y == 0], grupo[y == 1]
    cortes = np.searchsorted(-score, -umbrales["threshold"].to_numpy(), side="right")
    rng = np.random.default_rng(42)
    series = np.empty((REPETICIONES, len(umbrales), len(BOOT_OP)))
    independientes = np.empty((REPETICIONES, len(BOOT_SCORE)))
    prob_ref = [np.asarray(p0), np.asarray(p1)]

    directas = [np.bincount(g, minlength=len(score)) for g in prob_ref]
    base, base_scores = _metricas_ponderadas(directas[1], directas[0], score, cortes)
    np.testing.assert_allclose(base, tabla[BOOT_OP].to_numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(base_scores, [scores_test[k] for k in BOOT_SCORE], rtol=0, atol=1e-12)
    for i in range(REPETICIONES):
        indices = [rng.integers(len(grupos), size=len(grupos)) for grupos in prob_ref]
        negativos, positivos = [np.bincount(grupos[idx], minlength=len(score))
                                for grupos, idx in zip(prob_ref, indices, strict=True)]
        series[i], independientes[i] = _metricas_ponderadas(positivos, negativos, score, cortes)
        if i == 0:
            idx = np.r_[np.flatnonzero(y == 0)[indices[0]], np.flatnonzero(y == 1)[indices[1]]]
            comprobar = metricas_score(y[idx], prob[idx])
            np.testing.assert_allclose(independientes[0], [comprobar[k] for k in BOOT_SCORE], rtol=0, atol=1e-12)
            operacion = tabla_umbrales(y[idx], prob[idx], umbrales)
            np.testing.assert_allclose(series[0], operacion[BOOT_OP], rtol=0, atol=1e-12)
        if (i+1) % 500 == 0:
            progreso(f"Bootstrap estratificado · {i+1}/{REPETICIONES}")
    filas = []
    for id_, nombres, valores, puntos in [
        ("Scores", BOOT_SCORE, independientes, [scores_test[k] for k in BOOT_SCORE]),
        *((k, BOOT_OP, series[:, j, :], tabla.loc[k, BOOT_OP].tolist()) for j, k in enumerate(umbrales.index)),
    ]:
        for j, metrica in enumerate(nombres):
            draws = valores[:, j]
            inf, sup = np.percentile(draws, [2.5, 97.5])
            filas.append({"id": id_, "metrica": metrica, "puntual": puntos[j], "media_bootstrap": draws.mean(),
                          "std_bootstrap": draws.std(ddof=1), "inferior_95": inf, "superior_95": sup, "amplitud": sup-inf})
    return pd.DataFrame(filas)


def evaluar(ref, particiones, probs):
    umbrales = ref["umbrales"]
    y = {"Train completo": particiones["y"], "Test": particiones["y_test"], "OOF": ref["oof"]["clase_real"]}
    puntajes = {k: metricas_score(y[k], p) for k, p in probs.items()}
    tablas = {k: tabla_umbrales(y[k], p, umbrales) for k, p in probs.items()}
    t, oof = tablas["Test"], tablas["OOF"]
    assert (t["tn"] + t["fp"]).eq(56864).all() and (t["tp"] + t["fn"]).eq(98).all()
    for k in ("tp", "tn", "fp", "fn", "precision", "recall", "f2", "mcc"):
        np.testing.assert_allclose(oof[k], umbrales[k], rtol=0, atol=1e-12)
    m = ref["metricas"]
    for k in BOOT_SCORE:
        np.testing.assert_allclose(puntajes["OOF"][k], m[f"oof_{k}"], rtol=0, atol=1e-12)
    pos = []
    cv_op, cv_scores = [], []
    for _, fold in ref["oof"].groupby("fold"):
        yy, pp = fold["clase_real"], fold["probabilidad_fraude"]
        pos.append((394 - yy.sum()) / (227845 - len(yy)))
        cv_scores.append(metricas_score(yy, pp))
        cv_op.append(tabla_umbrales(yy, pp, umbrales).loc["TH-02"])
    train_cv = {k: m[f"train_{k}_mean"] for k in BOOT_SCORE[:4]}
    train_cv["brier_score"] = ref["antecedentes"]["set5"]["arboles_folds.csv"].query("arboles == 500")["train_brier_score"].mean()
    train_cv["prevalencia"] = float(np.mean(pos))
    puntajes = {"Train CV": train_cv, "Validation CV": pd.DataFrame(cv_scores).mean().to_dict(), **puntajes}
    for k in BOOT_SCORE:
        np.testing.assert_allclose(puntajes["Validation CV"][k], m[f"val_{k}_mean"], rtol=0, atol=1e-10)
    operacion = {"Train CV": {k: np.nan for k in BINARIAS},
                 "Validation CV": pd.DataFrame(cv_op)[BINARIAS].mean().to_dict(),
                 **{k: v.loc["TH-02", BINARIAS].to_dict() for k, v in tablas.items()}}
    orden = ["Train CV", "Validation CV", "OOF", "Train completo", "Test"]
    general = pd.DataFrame.from_dict(puntajes, orient="index").join(pd.DataFrame.from_dict(operacion, orient="index"))
    general = general.loc[orden, [*SCORES, *BINARIAS]].rename_axis("conjunto")
    generales = []
    for desde, hasta in (("Train CV", "Validation CV"), ("Validation CV", "Test"), ("OOF", "Test"), ("Train completo", "Test")):
        for k in ("pr_auc", "average_precision", "roc_auc", "f2", "mcc", "precision", "recall", "log_loss", "brier_score"):
            a, b = general.at[desde, k], general.at[hasta, k]
            loss = k in {"log_loss", "brier_score"}
            generales.append({"desde": desde, "hasta": hasta, "metrica": k, "deterioro": b-a if loss else a-b,
                              "convencion": "hasta − desde" if loss else "desde − hasta"})
    return general, tablas, pd.DataFrame(generales)
