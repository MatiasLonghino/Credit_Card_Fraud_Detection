"""Estudio reproducible de XGBoost con el protocolo fijo de EXP-51."""

import hashlib
import os
import sqlite3
from contextlib import closing, contextmanager
from importlib.metadata import version
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory, gettempdir
from time import perf_counter

import numpy as np
import optuna
import pandas as pd
from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution
from optuna.trial import TrialState
from xgboost.core import XGBoostError

import escalado_audit
import remuestreo
from diagnostico_balanceo import recuperar_evidencia
from experimentos import configuracion_efectiva, json_canonico, validar_modelo
from registro_mlflow import (
    _auditar_fase_escalado, _escribir_json, _huellas, _leer_json, _metricas_calibracion,
    _tabla_oof, brier_validacion_por_fold, verificar_experimento,
)
from smote_audit import configurar_smote


NOMBRE_ESTUDIO = "FASE2_SET4_XGBoost_SMOTE_Optuna"
NOMBRE_PARENT = "FASE2_SET4_Optuna_XGBoost_SMOTE"
RUN_REFERENCIA = "1df6a443151a459d9ca53866b7a6cd9a"
SEMILLA, INICIALES, PRESUPUESTO = 42, 10, 50
ESPACIO = {
    "max_depth": IntDistribution(2, 8),
    "min_child_weight": FloatDistribution(1, 15, log=True),
    "gamma": FloatDistribution(0, 5),
    "reg_alpha": CategoricalDistribution([0, .001, .01, .1, .5, 1, 5, 10]),
    "reg_lambda": FloatDistribution(.1, 30, log=True),
    "subsample": FloatDistribution(.5, 1),
    "colsample_bytree": FloatDistribution(.5, 1),
    "learning_rate": FloatDistribution(.01, .30, log=True),
    "n_estimators": IntDistribution(100, 800, step=50),
}
PARAMETROS_ORIGINALES = {
    "max_depth": 6, "min_child_weight": 1, "gamma": 0, "reg_alpha": 0, "reg_lambda": 1,
    "subsample": .8, "colsample_bytree": .8, "learning_rate": .1, "n_estimators": 100,
}


def huella(datos):
    return hashlib.sha256(json_canonico(datos).encode()).hexdigest()


@contextmanager
def bloquear(ruta):
    with ruta.open("a+b") as archivo:
        archivo.seek(0)
        if os.name == "nt":
            from msvcrt import LK_NBLCK, LK_UNLCK, locking

            locking(archivo.fileno(), LK_NBLCK, 1)
            desbloquear = lambda: locking(archivo.fileno(), LK_UNLCK, 1)
        else:
            from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock

            flock(archivo.fileno(), LOCK_EX | LOCK_NB)
            desbloquear = lambda: flock(archivo.fileno(), LOCK_UN)
        try:
            yield
        finally:
            desbloquear()


def recuperar_exp51(cliente, catalogo, contexto):
    ficha = recuperar_evidencia(cliente, {"EXP-51": RUN_REFERENCIA}, contexto)["EXP-51"]
    efectiva = ficha["configuracion"]
    parametros = efectiva["hiperparametros"]
    if any(parametros[k] != v for k, v in PARAMETROS_ORIGINALES.items()):
        raise ValueError("El espacio de búsqueda no coincide con los parámetros originales esperados.")
    fijos = {"objective": "binary:logistic", "tree_method": "hist", "scale_pos_weight": 1}
    if any(parametros.get(k) != v for k, v in fijos.items()):
        raise ValueError("XGBoost tiene una configuración base inesperada.")
    base = {
        "id": "EXP-51", "set": efectiva["set"], "algoritmo": "xgboost", "confusion_oof_doble": True,
        "columnas_escaladas": tuple(efectiva["preprocesamiento"]["columnas"]),
        "balanceo": configurar_smote(42, sampling_strategy=.005, k_neighbors=5),
        "fase_escalado": efectiva["fase_escalado"],
    }
    if json_canonico(configuracion_efectiva(base, catalogo, contexto)) != json_canonico(efectiva):
        raise ValueError("La configuración local difiere de la registrada para EXP-51.")
    if tuple(contexto["X"].columns) != base["columnas_escaladas"] or len(base["columnas_escaladas"]) != 30:
        raise ValueError("El estudio requiere el escalado completo en el orden original.")
    tablas = {}
    with TemporaryDirectory(prefix="fraude_optuna_exp51_") as tmp:
        _, metricas = verificar_experimento(cliente, RUN_REFERENCIA, efectiva, huella(efectiva), contexto, tmp,
                                             tablas=tablas)
    return base, tablas | {"run_id": RUN_REFERENCIA, "configuracion": efectiva, "metricas": metricas}


def preparar_estudio(referencia):
    version_optuna = version("optuna")
    if version_optuna != "4.6.0":
        raise RuntimeError("Instalá Optuna 4.6.0 para recuperar el estudio y el estado del sampler.")
    especificacion = {
        "nombre": NOMBRE_ESTUDIO, "referencia": RUN_REFERENCIA,
        "pipeline": referencia["configuracion"], "espacio": {k: optuna.distributions.distribution_to_json(v)
                                                              for k, v in ESPACIO.items()},
        "optuna": version_optuna, "sampler": "TPESampler", "pruner": "NopPruner",
        "semilla": SEMILLA, "startup": INICIALES, "presupuesto": PRESUPUESTO, "direction": "maximize",
        "objetivo": "PR-AUC media trapezoidal sobre validación",
    }
    identidad = huella(especificacion)
    carpeta = Path(gettempdir()) / f"fraude-optuna-{identidad[:16]}"
    return carpeta, identidad, especificacion


def _rngs(sampler):
    # Las dos fuentes de aleatoriedad corresponden a Optuna 4.6.0, fijado en la identidad.
    return sampler._rng.rng, sampler._random_sampler._rng.rng


def _guardar_sampler(estudio, numero):
    estados = []
    for rng in _rngs(estudio.sampler):
        nombre, vector, posicion, usa_gauss, gauss = rng.get_state()
        estados.append([nombre, vector.tolist(), posicion, usa_gauss, gauss])
    estudio.set_user_attr("sampler_rng", {"trial": numero, "estados": estados})


def url_sqlite(archivo):
    ruta = archivo.as_posix().replace("{", "{{").replace("}", "}}")
    return f"sqlite:///{ruta}"


def abrir_estudio(carpeta, identidad, especificacion):
    carpeta.mkdir(parents=True, exist_ok=True)
    sampler = optuna.samplers.TPESampler(seed=SEMILLA, n_startup_trials=INICIALES)
    estudio = optuna.create_study(
        study_name=NOMBRE_ESTUDIO, direction="maximize", sampler=sampler, pruner=optuna.pruners.NopPruner(),
        storage=url_sqlite(carpeta / "estudio.sqlite3"), load_if_exists=True,
    )
    if estudio.user_attrs.get("identidad", identidad) != identidad:
        raise ValueError("El checkpoint local pertenece a otro estudio.")
    if "identidad" not in estudio.user_attrs:
        estudio.set_user_attr("identidad", identidad)
        estudio.set_user_attr("especificacion", especificacion)
    checkpoint = estudio.user_attrs.get("sampler_rng")
    trials = estudio.get_trials(deepcopy=False)
    if trials:
        restaurado = bool(checkpoint and checkpoint["trial"] == trials[-1].number)
        if checkpoint:
            for rng, estado in zip(_rngs(sampler), checkpoint["estados"], strict=True):
                rng.set_state((estado[0], np.asarray(estado[1], dtype=np.uint32), *estado[2:]))
        return estudio, restaurado
    return estudio, False


def copiar_sqlite(origen, destino):
    with closing(sqlite3.connect(origen)) as lectura, closing(sqlite3.connect(destino)) as escritura:
        lectura.backup(escritura)
        if escritura.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise RuntimeError("La copia SQLite no superó integrity_check.")


def _proponer(trial):
    sugerencias = {}
    for nombre, d in ESPACIO.items():
        if isinstance(d, IntDistribution):
            sugerencias[nombre] = trial.suggest_int(nombre, d.low, d.high, step=d.step)
        elif isinstance(d, FloatDistribution):
            sugerencias[nombre] = trial.suggest_float(nombre, d.low, d.high, log=d.log)
        else:
            sugerencias[nombre] = trial.suggest_categorical(nombre, d.choices)
    return sugerencias


def configurar_trial(base, numero, params):
    return base | {"id": f"Trial_{numero:03d}", "set": "4", "hiperparametros": params}


def evaluar_trial(carpeta, identidad, trial, params, base, catalogo, contexto):
    inicio = perf_counter()
    clave = huella({"estudio": identidad, "params": params})
    destino = carpeta / "cv" / clave
    config = configurar_trial(base, trial.number, params)
    if destino.is_dir():
        if _leer_json(destino / "sha256.json") != _huellas(destino):
            raise RuntimeError(f"El checkpoint del trial {trial.number} perdió integridad.")
        datos = _leer_json(destino / "resultado.json")
        return datos | {"huella_cv": clave, "reutilizado": True, "duracion_trial": perf_counter() - inicio}
    efectiva = configuracion_efectiva(config, catalogo, contexto)
    with remuestreo.medir_remuestreo() as muestreos, escalado_audit.medir_escalado() as escalados:
        folds, oof, resumen = validar_modelo(config, catalogo, contexto, progreso=lambda _: None)
    auditoria = _auditar_fase_escalado(escalados, muestreos, contexto, efectiva, incluir_refit=False)
    folds["val_brier_score"] = brier_validacion_por_fold(contexto, oof)
    resumen.update(_metricas_calibracion(contexto["y"], oof))
    resumen["val_brier_score_mean"] = folds["val_brier_score"].mean()
    resumen["val_brier_score_std"] = folds["val_brier_score"].std()
    tmp = destino.with_suffix(".tmp")
    if tmp.exists():
        rmtree(tmp)
    tmp.mkdir(parents=True)
    folds.to_csv(tmp / "folds.csv", index=False)
    auditoria.to_csv(tmp / "remuestreo.csv", index=False)
    _tabla_oof(contexto, oof).to_csv(tmp / "probabilidades_oof.csv.gz", index=False,
                                    compression={"method": "gzip", "compresslevel": 3})
    datos = {"metricas": {k: float(v) for k, v in resumen.items() if np.isfinite(v)},
             "hiperparametros_efectivos": efectiva["hiperparametros"], "params": params}
    _escribir_json(tmp / "resultado.json", datos)
    _escribir_json(tmp / "sha256.json", _huellas(tmp))
    tmp.rename(destino)
    return datos | {"huella_cv": clave, "reutilizado": False, "duracion_trial": perf_counter() - inicio}


def ejecutar_estudio(carpeta, identidad, especificacion, base, catalogo, contexto, progreso=print):
    """Usa ask/tell y un checkpoint atómico por configuración antes de cerrar cada trial."""
    carpeta.mkdir(parents=True, exist_ok=True)
    with bloquear(carpeta / "ejecucion.lock"):
        estudio, restaurado = abrir_estudio(carpeta, identidad, especificacion)
        trials = estudio.get_trials(deepcopy=False)
        if trials and (len(trials) < PRESUPUESTO or any(t.state == TrialState.RUNNING for t in trials)):
            reanudaciones = estudio.user_attrs.get("reanudaciones", [])
            estudio.set_user_attr("reanudaciones", [*reanudaciones,
                                                   {"trials": len(trials), "rng_restaurado": restaurado}])
        while len(trials) < PRESUPUESTO or any(t.state == TrialState.RUNNING for t in trials):
            pendientes = [t for t in trials if t.state == TrialState.RUNNING]
            if pendientes:
                trial = pendientes[0]
                if set(trial.params) != ESPACIO.keys():
                    optuna.trial.Trial(estudio, trial._trial_id).set_user_attr("error", "SugerenciaInterrumpida")
                    estudio.tell(trial.number, state=TrialState.FAIL)
                    trials = estudio.get_trials(deepcopy=False)
                    continue
                params = trial.params
            else:
                trial = estudio.ask()
                params = _proponer(trial)
                _guardar_sampler(estudio, trial.number)
            actual = optuna.trial.Trial(estudio, trial._trial_id)
            try:
                datos = evaluar_trial(carpeta, identidad, actual, params, base, catalogo, contexto)
            except (ValueError, XGBoostError) as error:
                actual.set_user_attr("error", type(error).__name__)
                estudio.tell(trial.number, state=TrialState.FAIL)
                progreso(f"Trial {trial.number:03d} · FAIL · {type(error).__name__}")
            else:
                for k in ("metricas", "huella_cv", "reutilizado", "duracion_trial"):
                    actual.set_user_attr(k, datos[k])
                valor = datos["metricas"]["val_pr_auc_mean"]
                estudio.tell(trial.number, valor)
                progreso(f"Trial {trial.number:03d} · PR-AUC {valor:.6f}")
            trials = estudio.get_trials(deepcopy=False)
        return estudio
