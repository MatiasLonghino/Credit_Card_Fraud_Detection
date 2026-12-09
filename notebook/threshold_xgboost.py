"""Selección de umbrales usando exclusivamente el OOF firmado de Trial_035."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from diagnostico_balanceo import _igualar, puntos_operativos
from experimentos import huella_indices
from optuna_registro import GRUPO_CV, _descargar, _leer_cv
from optuna_xgboost import huella
from overfitting_xgboost import RUN_OPTUNA, RUN_TRIAL, TRIAL, _archivos_verificados
from registro_mlflow import _leer_json, _metricas_calibracion, sha_archivo


NOMBRE_RUN = "FASE2_SET8_Threshold_Optimization_Trial035"
TAGS = {
    "phase": "2", "set": "8", "stage": "threshold_optimization", "reference_trial": TRIAL,
    "reference_run_id": RUN_TRIAL, "algorithm": "XGBoost", "balancing_method": "smote", "sampling_strategy": "0.005",
    "k_neighbors": "5", "scaling_method": "robust", "scaling_scope": "full", "n_estimators": "500",
    "probability_source": "oof", "test_evaluado": "false",
}
CRITERIOS = {
    "TH-01": ("Threshold histórico", None, "secundario"),
    "TH-02": ("Máximo F2 OOF", None, "principal"),
    "TH-03": ("Recall ≥ 80 % con FP mínimos", 80, "secundario"),
    "TH-04": ("Recall ≥ 90 % con FP mínimos", 90, "secundario"),
    "TH-05": ("Recall ≥ 95 % con FP mínimos", 95, "secundario"),
}
COLUMNAS_OOF = ["observacion", "fold", "clase_real", "probabilidad_fraude"]
RECUENTOS = ["tp", "tn", "fp", "fn"]
METRICAS_FOLD = ["precision", "recall", "f1", "f2", "mcc", *RECUENTOS]


def recuperar_oof(cliente, experimento, *, incluir_config=False):
    run = cliente.get_run(RUN_TRIAL)
    tags = run.data.tags
    if (run.info.experiment_id != experimento or run.info.status != "FINISHED"
            or tags.get("mlflow.runName") != TRIAL or tags.get("mlflow.parentRunId") != RUN_OPTUNA
            or tags.get("cv_artifact_path") != GRUPO_CV or tags.get("test_evaluado") != "false"):
        raise RuntimeError("El run histórico no identifica el OOF solicitado de Trial_035.")
    with TemporaryDirectory(prefix="fraude_set8_oof_") as tmp:
        cv = _descargar(cliente, RUN_TRIAL, GRUPO_CV, tmp)
        resultado = _leer_json(cv / "resultado.json")
        metricas = resultado["metricas"]
        for nombre, valor in metricas.items():
            np.testing.assert_allclose(run.data.metrics[nombre], valor, rtol=0, atol=1e-12, err_msg=nombre)
        archivos = _archivos_verificados(cliente, RUN_TRIAL, "finalista", ("configuracion.json",), Path(tmp) / "config")
        config = _leer_json(archivos["configuracion.json"])
        archivo_oof = cv / "probabilidades_oof.zip"
        huella_zip = sha_archivo(archivo_oof)
        with ZipFile(archivo_oof) as comprimido:
            if comprimido.namelist() != ["probabilidades_oof.csv"]:
                raise ValueError("El archivo histórico no contiene el CSV OOF esperado.")
            with comprimido.open("probabilidades_oof.csv") as archivo:
                huella_csv = hashlib.file_digest(archivo, "sha256").hexdigest()
            with comprimido.open("probabilidades_oof.csv") as archivo:
                oof = pd.read_csv(archivo, float_precision="round_trip")
        datos, opciones = config["datos"], config["opciones"]
        if list(oof) != COLUMNAS_OOF or oof.isna().any().any() or len(oof) != datos["filas_train"] or len(oof) != 227845:
            raise RuntimeError("El archivo OOF no tiene el esquema ni la cobertura esperada.")
        if (not oof["observacion"].is_unique or not pd.api.types.is_integer_dtype(oof["observacion"])
                or not pd.api.types.is_integer_dtype(oof["fold"])
                or oof["clase_real"].value_counts().to_dict() != {0: 227451, 1: 394}):
            raise RuntimeError("Los identificadores, los folds o las clases OOF no son válidos.")
        indices = oof["observacion"].to_numpy()
        prob = oof["probabilidad_fraude"].to_numpy()
        if huella_indices(indices) != datos["train_sha256"] or not np.isfinite(prob).all() or not oof["probabilidad_fraude"].between(0, 1).all():
            raise RuntimeError("El orden de Train o el rango de las probabilidades OOF no coincide.")
        if (config["hiperparametros"] != resultado["hiperparametros_efectivos"]
                or config["hiperparametros"]["n_estimators"] != 500 or opciones["umbral"] != .5 or opciones["beta"] != 2):
            raise RuntimeError("El pipeline histórico no coincide con la configuración de referencia.")
        especificacion = opciones["cv"]
        if especificacion != {"metodo": "StratifiedKFold", "n_splits": 5, "random_state": 42, "shuffle": True}:
            raise RuntimeError("La configuración histórica de folds no coincide.")
        y = pd.Series(oof["clase_real"].to_numpy(), index=indices, name="Class")
        cv_idx = tuple(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(y, y))
        huellas_folds = [{"train": huella_indices(indices[fit]), "validacion": huella_indices(indices[val])}
                         for fit, val in cv_idx]
        if huellas_folds != datos["folds"]:
            raise RuntimeError("Los índices reconstruidos de los folds difieren de sus huellas históricas.")
        # Verifica igualdad de observación, fold, clase y probabilidad, además de todas las métricas OOF a 0,50.
        np.testing.assert_array_equal(_leer_cv(cv, {"y": y, "folds": cv_idx, "opciones": opciones}, metricas), prob)
        for k, v in _metricas_calibracion(y, prob).items():
            np.testing.assert_allclose(v, metricas[k], rtol=0, atol=1e-12, err_msg=k)
    identidad_oof = {"run_id": RUN_TRIAL, "ruta": f"{GRUPO_CV}/probabilidades_oof.zip",
                     "zip_sha256": huella_zip, "csv_sha256": huella_csv,
                     "dataset_sha256": datos["dataset_sha256"], "train_sha256": datos["train_sha256"],
                     "folds": huellas_folds, "optuna_identity": tags["optuna_identity"], "filas": len(oof),
                     "legitimas": 227451, "fraudes": 394}
    resultado = (oof, metricas, identidad_oof)
    return (*resultado, config) if incluir_config else resultado


def especificar(identidad_oof):
    diseno = {"version": 1, "oof": identidad_oof, "regla": "probabilidad_fraude >= threshold", "f_beta": 2,
              "criterios": {k: {"seleccion": c, "recall_porcentual": p, "rol": r} for k, (c, p, r) in CRITERIOS.items()},
              "desempate": ["fp ascendente", "tp descendente", "threshold descendente"],
              "controles": [0., .5, 1.]}
    return huella(diseno), diseno


def barrer(oof):
    p = puntos_operativos(oof["clase_real"], oof["probabilidad_fraude"])
    total = p[RECUENTOS].sum(axis=1)
    legitimas, fraudes = p["tn"] + p["fp"], p["tp"] + p["fn"]
    p["accuracy"] = (p["tp"] + p["tn"]) / total
    p["alertas"] = p["tp"] + p["fp"]
    p["fraccion_alertada"] = p["alertas"] / total
    p["fp_por_1000_legitimas"] = 1000 * p["fp"] / legitimas
    p["fp_por_fraude_detectado"] = p["fp"].div(p["tp"].where(p["tp"].gt(0)))
    p["fraudes_no_detectados"] = p["fn"]
    p["sin_alertas"] = p["alertas"].eq(0)
    p["precision_denominador_cero"] = p["sin_alertas"]
    p["mcc_denominador_cero"] = p["sin_alertas"] | p["alertas"].eq(total) | legitimas.eq(0) | fraudes.eq(0)
    p["fp_por_fraude_denominador_cero"] = p["tp"].eq(0)
    assert total.eq(len(oof)).all()
    assert legitimas.eq(227451).all() and fraudes.eq(394).all()
    assert p["tp"].is_monotonic_decreasing and p["fp"].is_monotonic_decreasing
    return p


def seleccionar(barrido):
    fraudes = int(barrido.iloc[0]["tp"] + barrido.iloc[0]["fn"])
    filas = []
    for clave, (criterio, objetivo, rol) in CRITERIOS.items():
        tp_min, fn_max = None, None
        if clave == "TH-01":
            fila = barrido.loc[barrido["threshold"].eq(.5)].iloc[0].to_dict()
        elif clave == "TH-02":
            fila = barrido.sort_values(["f2", "fp", "tp", "threshold"], ascending=[False, True, False, False]).iloc[0].to_dict()
        else:
            tp_min = (objetivo * fraudes + 99) // 100
            fn_max = fraudes - tp_min
            fila = _igualar(barrido.loc[barrido["tp"].ge(tp_min)], "recall", [objetivo / 100])[0]
            fila.pop("criterio")
            fila.pop("objetivo")
        filas.append({"id": clave, "criterio": criterio, "rol": rol, "objetivo_recall": None if objetivo is None else objetivo/100,
                      "tp_minimos": tp_min, "fn_maximos": fn_max, **fila})
    puntos = pd.DataFrame(filas).set_index("id")
    puntos["delta_tp"] = puntos["tp"] - puntos.at["TH-01", "tp"]
    puntos["delta_fp"] = puntos["fp"] - puntos.at["TH-01", "fp"]
    return puntos


def estabilidad(oof, puntos):
    filas = []
    for fold, df in oof.groupby("fold"):
        local = puntos_operativos(df["clase_real"], df["probabilidad_fraude"], umbrales=puntos["threshold"])
        local = local.set_index("threshold")
        for clave, r in puntos.iterrows():
            fila = local.loc[r["threshold"], METRICAS_FOLD].to_dict()
            filas.append({"id": clave, "fold": int(fold), "threshold": r["threshold"], **fila,
                          "cumple_objetivo_recall": None if pd.isna(r["objetivo_recall"]) else fila["recall"] >= r["objetivo_recall"]})
    detalle = pd.DataFrame(filas)
    por_id = detalle.groupby("id", sort=True)
    resumen = pd.concat([por_id[METRICAS_FOLD].mean().add_suffix("_mean"),
                         por_id[METRICAS_FOLD].std(ddof=1).add_suffix("_std")], axis=1)
    resumen["folds_alcanzan_recall"] = por_id["cumple_objetivo_recall"].sum(min_count=1)
    for m in ("precision", "recall", "f2", "fp"):
        valores = por_id[m]
        resumen[f"{m}_min"] = valores.min()
        resumen[f"{m}_max"] = valores.max()
        menor, mayor = valores.idxmin(), valores.idxmax()
        resumen[f"fold_{m}_min"] = detalle.loc[menor, "fold"].to_numpy()
        resumen[f"fold_{m}_max"] = detalle.loc[mayor, "fold"].to_numpy()
    for clave in RECUENTOS:
        np.testing.assert_array_equal(por_id[clave].sum(), puntos[clave])
    return detalle, resumen


def impacto(puntos):
    pares = [("TH-01", siguiente) for siguiente in ("TH-02", "TH-03", "TH-04", "TH-05")]
    pares.extend((("TH-03", "TH-04"), ("TH-04", "TH-05")))
    filas = []
    for anterior, siguiente in pares:
        dt = int(puntos.at[siguiente, "tp"] - puntos.at[anterior, "tp"])
        df = int(puntos.at[siguiente, "fp"] - puntos.at[anterior, "fp"])
        filas.append({"desde": anterior, "hasta": siguiente, "delta_tp": dt, "delta_fp": df,
                      "fp_por_fraude_adicional": df/dt if dt > 0 else None})
    return pd.DataFrame(filas)


def congelar(puntos, diseno, identidad):
    filas = []
    for clave, r in puntos.iterrows():
        filas.append({"id": clave, "threshold": float(r["threshold"]), "threshold_decimal": repr(float(r["threshold"])),
                      "criterio": r["criterio"], "rol": r["rol"],
                      "objetivo_recall": None if pd.isna(r["objetivo_recall"]) else float(r["objetivo_recall"]),
                      **{k: float(r[k]) for k in ("precision", "recall", "f2", "mcc")},
                      **{k: int(r[k]) for k in RECUENTOS}})
    return {"version": 1, "identidad_set8": identidad, "run_id_trial": RUN_TRIAL, "trial": TRIAL, "oof": diseno["oof"],
            "regla": diseno["regla"], "desempate": diseno["desempate"], "principal": "TH-02", "thresholds": filas}
