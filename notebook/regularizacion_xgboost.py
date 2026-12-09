"""Ablaciones dirigidas de profundidad y muestreo para Trial_035."""

import json
from collections import Counter
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

import numpy as np
import pandas as pd
from joblib import parallel_config

from early_stopping_xgboost import RUN_SET5, _cache, _reentrenar, recuperar_evidencia, resumir_cv
from experimentos import configuracion_efectiva, json_canonico
from optuna_registro import GRUPO_CV, _buscar, _descargar, _leer_cv
from optuna_xgboost import ESPACIO, bloquear, huella
from overfitting_xgboost import RUN_OPTUNA, RUN_TRIAL, TRIAL, _archivos_verificados
from registro_mlflow import _leer_json


PARENT = "FASE2_SET7_Structural_Regularization_Trial035"
RUN_SET6 = "c0f1fe226fe84bb287ff3da6bca33688"
MARGEN = .001
N_ARBOLES = 500
PROFUNDIDADES = dict(zip(("EXP-64", "EXP-65", "EXP-66", "EXP-67"), (2, 3, 4, 5), strict=True))
SUBSAMPLES = dict(zip(("EXP-68", "EXP-69", "EXP-70", "EXP-71"), (.40, .50, .60, .80), strict=True))
IDS = (*PROFUNDIDADES, *SUBSAMPLES, "EXP-72", "EXP-73")
SUBSTAGE = {**dict.fromkeys(PROFUNDIDADES, "max_depth"), **dict.fromkeys(SUBSAMPLES, "subsample"),
            "EXP-72": "combined", "EXP-73": "combined"}
RUN_NAMES = {
    **{exp: f"FASE2_XGBoost_Regularization_Depth{n}" for exp, n in PROFUNDIDADES.items()},
    **{exp: f"FASE2_XGBoost_Regularization_Subsample{p*100:03.0f}" for exp, p in SUBSAMPLES.items()},
    "EXP-72": "FASE2_XGBoost_Regularization_Combined01", "EXP-73": "FASE2_XGBoost_Regularization_Combined02",
}
TAGS = {
    "phase": "2", "set": "7", "stage": "structural_regularization", "reference_trial": TRIAL,
    "reference_run_id": RUN_TRIAL, "optuna_parent_run_id": RUN_OPTUNA, "early_stopping_parent_run_id": RUN_SET6,
    "algorithm": "XGBoost", "balancing_method": "smote", "sampling_strategy": "0.005", "k_neighbors": "5",
    "scaling_method": "robust", "scaling_scope": "full", "n_estimators": "500", "early_stopping": "false",
    "test_evaluado": "false",
}
ESTRUCTURA = ["arboles_efectivos", "nodos_totales", "hojas_totales", "hojas_medias", "nodos_medios",
              "profundidad_maxima", "profundidad_arbol_media", "profundidad_hoja_media"]


def recuperar_referencia(cliente, experimento, catalogo, contexto):
    ref = recuperar_evidencia(cliente, experimento, catalogo, contexto)
    sexto = cliente.get_run(RUN_SET6)
    if (sexto.info.status != "FINISHED" or sexto.info.experiment_id != experimento
            or sexto.data.tags.get("reference_run_id") != RUN_TRIAL or sexto.data.tags.get("selected_candidate") != TRIAL):
        raise RuntimeError("El Parent Run del SET 6 no coincide con la referencia del estudio.")
    with TemporaryDirectory(prefix="fraude_set7_referencia_") as tmp:
        raiz = Path(tmp)
        nombres = ("historial.csv",)
        archivos = _archivos_verificados(cliente, RUN_OPTUNA, "informe", nombres, raiz / "optuna")
        ref["historial_optuna"] = pd.read_csv(archivos["historial.csv"], float_precision="round_trip")
        nombres = ("comparacion.csv",)
        archivos = _archivos_verificados(cliente, RUN_SET6, "set6", nombres, raiz / "set6")
        ref["set6"] = pd.read_csv(archivos["comparacion.csv"], float_precision="round_trip").set_index("experimento")
        nombres = ("confusion_oof.csv",)
        archivos = _archivos_verificados(cliente, RUN_TRIAL, "finalista", nombres, raiz / "confusion")
        matriz = pd.read_csv(archivos["confusion_oof.csv"], index_col=0).to_numpy()
    m = ref["metricas"]
    np.testing.assert_array_equal(matriz, [[m["oof_tn"], m["oof_fp"]], [m["oof_fn"], m["oof_tp"]]])
    return ref


def individuales(referencia):
    p = referencia["config"]["hiperparametros"]
    return ({exp: {"max_depth": n, "subsample": p["subsample"]} for exp, n in PROFUNDIDADES.items()} |
            {exp: {"max_depth": p["max_depth"], "subsample": s} for exp, s in SUBSAMPLES.items()})


def especificar(referencia):
    diseno = {
        "referencia": RUN_TRIAL, "optuna_parent": RUN_OPTUNA, "set6": RUN_SET6, "set5": RUN_SET5,
        "pipeline_referencia": referencia["efectiva"],
        "individuales": individuales(referencia), "presupuesto_conjunto": 2, "margen_pr_auc": MARGEN, "version": 1,
    }
    identidad = huella(diseno)
    return Path(gettempdir()) / f"fraude-set7-{identidad[:16]}", identidad, diseno


def verificar_identificadores(cliente, experimento, identidad, configuraciones=None):
    parent = _buscar(cliente, experimento, f"tags.`mlflow.runName` = '{PARENT}'")
    if parent is not None and parent.data.tags.get("experiment_identity") != identidad:
        raise RuntimeError("Ya existe un Parent Run del SET 7 con otra identidad.")
    hijos = {}
    for exp in IDS:
        run = _buscar(cliente, experimento, f"tags.experiment_id = '{exp}'")
        if run is not None and (parent is None or run.data.tags.get("mlflow.parentRunId") != parent.info.run_id
                or run.data.tags.get("set7_identity") != identidad):
            raise RuntimeError(f"{exp} pertenece a otro experimento.")
        if run is not None and configuraciones is not None:
            if exp not in configuraciones or run.data.tags.get("experiment_identity") != identidad_hijo(identidad, exp, configuraciones[exp]):
                raise RuntimeError(f"{exp} ya está registrado con otros hiperparámetros.")
        hijos[exp] = run
    return parent, hijos


def identidad_hijo(identidad, exp, parametros):
    return huella({"identidad_set7": identidad, "experimento": exp, "hiperparametros": parametros})


def inspeccionar_booster(modelo, fold):
    booster = modelo.get_booster()
    arboles = booster.get_dump(dump_format="json")
    hojas, maximos = Counter(), Counter()
    nodos = 0
    for arbol in arboles:
        pila = [(json.loads(arbol), 0)]
        maximo = 0
        while pila:
            nodo, profundidad = pila.pop()
            nodos += 1
            if "leaf" in nodo:
                hojas[profundidad] += 1
                maximo = max(maximo, profundidad)
            else:
                hijos = nodo["children"]
                if len(hijos) != 2:
                    raise ValueError("Se esperaba un árbol binario.")
                pila.extend((hijo, profundidad + 1) for hijo in hijos)
        maximos[maximo] += 1
    n = len(arboles)
    h = sum(hojas.values())
    assert n == N_ARBOLES == booster.num_boosted_rounds() and nodos == 2*h - n
    assert max(maximos) <= int(modelo.get_params()["max_depth"])
    return {
        "fold": fold, "arboles_efectivos": n, "nodos_totales": nodos, "hojas_totales": h,
        "hojas_medias": h/n, "nodos_medios": nodos/n, "profundidad_maxima": max(maximos),
        "profundidad_arbol_media": sum(k*v for k, v in maximos.items())/n,
        "profundidad_hoja_media": sum(k*v for k, v in hojas.items())/h,
        "distribucion": [{"tipo": tipo, "profundidad": d, "recuento": c}
                         for tipo, distribucion in (("hojas", hojas), ("maxima_por_arbol", maximos))
                         for d, c in sorted(distribucion.items())],
    }


def _ficha(efectiva, folds, prob, auditoria, estructura, distribucion, contexto, origen="entrenado"):
    return {"efectiva": efectiva, "folds": folds, "oof": prob, "auditoria": auditoria, "estructura": estructura,
            "distribucion": distribucion, "metricas": resumir_cv(folds, prob, contexto), "origen": origen}


def _recuperar_equivalente(parametros, efectiva, referencia, cliente, contexto):
    historial = referencia["historial_optuna"]
    completos = historial["estado"].eq("COMPLETE").copy()
    for k, v in parametros.items():
        completos &= historial[k].eq(v)
    encontrados = historial.loc[completos].sort_values("trial")
    if encontrados.empty:
        return None
    fila = encontrados.iloc[0]
    run = cliente.get_run(fila["run_id"])
    if run.info.status != "FINISHED" or run.data.tags.get("mlflow.parentRunId") != RUN_OPTUNA:
        raise RuntimeError("El run histórico equivalente no pertenece al estudio verificado.")
    with TemporaryDirectory(prefix="fraude_set7_equivalente_") as tmp:
        cv = _descargar(cliente, run.info.run_id, GRUPO_CV, tmp)
        resultado = _leer_json(cv / "resultado.json")
        if resultado["hiperparametros_efectivos"] != efectiva["hiperparametros"]:
            raise RuntimeError("El candidato histórico comparte propuestas y difiere en su configuración efectiva.")
        folds = pd.read_csv(cv / "folds.csv", float_precision="round_trip")
        prob = _leer_cv(cv, contexto, resultado["metricas"])
        auditoria = pd.read_csv(cv / "remuestreo.csv", float_precision="round_trip")
    return {"efectiva": efectiva, "folds": folds, "oof": prob, "auditoria": auditoria, "estructura": pd.DataFrame(),
            "distribucion": pd.DataFrame(), "metricas": resultado["metricas"], "origen": run.info.run_id}


def evaluar(configuraciones, referencia, catalogo, contexto, carpeta, identidad, cliente, progreso=print):
    carpeta.mkdir(parents=True, exist_ok=True)
    base = referencia["config"]
    resultados = {}
    with bloquear(carpeta / "ejecucion.lock"), parallel_config(backend="threading"):
        for exp, cambios in configuraciones.items():
            parametros = base["hiperparametros"] | cambios
            assert set(parametros) == ESPACIO.keys() and set(cambios) == {"max_depth", "subsample"}
            config = base | {"id": exp, "set": "7", "hiperparametros": parametros,
                             "fase_escalado": {"scope": "full", "stage": "structural_regularization", "run_id": RUN_TRIAL}}
            efectiva = configuracion_efectiva(config, catalogo, contexto)
            original = referencia["efectiva"]
            for campo in ("preprocesamiento", "balanceo", "datos", "opciones"):
                if json_canonico(efectiva[campo]) != json_canonico(original[campo]):
                    raise ValueError(f"{exp} modificó el campo fijo {campo}.")
            diferencias = {k for k, v in efectiva["hiperparametros"].items() if v != original["hiperparametros"][k]}
            assert diferencias <= cambios.keys() and efectiva["hiperparametros"]["n_estimators"] == N_ARBOLES
            assert efectiva["hiperparametros"]["early_stopping_rounds"] is None
            recuperado = _recuperar_equivalente(parametros, efectiva, referencia, cliente, contexto)
            if recuperado is not None:
                resultados[exp] = recuperado
                progreso(f"{exp} · resultados equivalentes recuperados")
                continue
            destino = carpeta / identidad_hijo(identidad, exp, cambios)
            destino.mkdir(exist_ok=True)
            folds, audit, estructura, distribucion = [], [], [], []
            oof = np.full(len(contexto["y"]), np.nan)
            for fold, (train, val) in enumerate(contexto["folds"], 1):
                ajustar = partial(_reentrenar, inspeccionar=inspeccionar_booster)
                control = _cache(destino / f"fold-{fold}.json", ajustar, {"config": config, "efectiva": efectiva},
                                 catalogo, contexto, fold, train, val, N_ARBOLES)
                if np.isfinite(oof[val]).any():
                    raise RuntimeError("Se encontraron posiciones OOF repetidas.")
                oof[val] = control["probabilidades"]
                folds.append(control["metricas"])
                audit.append(control["auditoria"])
                arboles = dict(control["estructura"])
                distribucion.extend({"fold": fold, **r} for r in arboles.pop("distribucion"))
                estructura.append(arboles)
                progreso(f"{exp} · fold {fold} · PR-AUC {folds[-1]['val_pr_auc']:.6f} · {arboles['hojas_medias']:.1f} hojas/árbol")
            assert np.isfinite(oof).all()
            resultados[exp] = _ficha(efectiva, pd.DataFrame(folds), oof, pd.DataFrame(audit), pd.DataFrame(estructura),
                                   pd.DataFrame(distribucion), contexto)
    return resultados
