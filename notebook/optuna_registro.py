"""Publicación jerárquica y recuperación de checkpoints del estudio de Optuna."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from gzip import open as abrir_gzip
from pathlib import Path
from shutil import copy2, copyfileobj, copytree, rmtree
from tempfile import TemporaryDirectory
from time import sleep, time_ns
from zipfile import ZIP_DEFLATED, ZipFile

import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from mlflow.entities import Metric, Param
from optuna.trial import TrialState
from threadpoolctl import threadpool_limits

from diagnostico_balanceo import verificar_oof
from experimentos import configuracion_efectiva, entrenar_modelo, probabilidad_positiva
from optuna_xgboost import (
    NOMBRE_ESTUDIO, NOMBRE_PARENT, PRESUPUESTO, RUN_REFERENCIA, abrir_estudio, bloquear,
    configurar_trial, copiar_sqlite, huella, url_sqlite,
)
from registro_mlflow import (
    _auditar_fase_escalado, _escribir_json, _huellas, _leer_json, _muestra_train, _preparar_registro, _tabla_oof,
)
import escalado_audit
import remuestreo


TAGS = {
    "phase": "2", "set": "4", "stage": "hyperparameter_tuning", "optimization_method": "optuna_tpe",
    "algorithm": "XGBoost", "balancing_method": "smote", "sampling_strategy": "0.005", "k_neighbors": "5",
    "scaling_method": "robust", "scaling_scope": "full", "test_evaluado": "false",
    "reference_run_id": RUN_REFERENCIA,
}
GRUPO_CV = "cv_verificado"


def _buscar(cliente, experimento, filtro):
    runs = cliente.search_runs([experimento], filter_string=filtro, max_results=2)
    if len(runs) > 1:
        raise RuntimeError(f"Se encontraron runs duplicados para {filtro}.")
    return runs[0] if runs else None


def buscar_parent(cliente, experimento, identidad):
    parent = _buscar(cliente, experimento, f"tags.`mlflow.runName` = '{NOMBRE_PARENT}' AND tags.optuna_role = 'parent'")
    if parent is not None and parent.data.tags.get("optuna_identity") != identidad:
        raise RuntimeError("El estudio remoto pertenece a otra identidad experimental.")
    return parent


def _descargar(cliente, run_id, grupo, destino):
    carpeta = Path(cliente.download_artifacts(run_id, grupo, dst_path=str(destino)))
    if _leer_json(carpeta / "sha256.json") != _huellas(carpeta):
        raise RuntimeError(f"Falló SHA-256 en {run_id}/{grupo}.")
    return carpeta


def publicar_archivos(cliente, run_id, grupo, carpeta, verificar=None):
    manifiesto = _huellas(carpeta)
    for p in sorted(carpeta.iterdir()):
        if p.name == "sha256.json":
            continue
        if p.is_dir():
            cliente.log_artifacts(run_id, str(p), f"{grupo}/{p.name}")
        else:
            cliente.log_artifact(run_id, str(p), grupo)
    archivo = carpeta / "sha256.json"
    if not archivo.exists():
        _escribir_json(archivo, manifiesto)
    elif _leer_json(archivo) != manifiesto:
        raise RuntimeError("El manifiesto local no coincide con el contenido a publicar.")
    cliente.log_artifact(run_id, str(carpeta / "sha256.json"), grupo)
    with TemporaryDirectory(prefix="fraude_optuna_verify_") as tmp:
        copia = _descargar(cliente, run_id, grupo, tmp)
        if manifiesto != _leer_json(copia / "sha256.json"):
            raise RuntimeError("La copia remota difiere del manifiesto de origen.")
        if verificar is not None:
            verificar(copia)


def _obtener_parent(cliente, experimento, identidad, especificacion):
    parent = buscar_parent(cliente, experimento, identidad)
    if parent is None:
        parent = cliente.create_run(experimento, run_name=NOMBRE_PARENT,
                                    tags=TAGS | {"optuna_identity": identidad, "optuna_role": "parent"})
    run_id = parent.info.run_id
    if parent.data.params.get("study_identity") != identidad:
        datos = {"study_identity": identidad, "study_name": NOMBRE_ESTUDIO, "sampler": "TPESampler",
                 "n_trials": PRESUPUESTO, "startup": especificacion["startup"],
                 "seed": especificacion["semilla"], "optuna_version": especificacion["optuna"]}
        cliente.log_batch(run_id, params=[Param(k, str(v)) for k, v in datos.items()])
    configuracion = {a.path for a in cliente.list_artifacts(run_id, "configuracion")}
    if "configuracion/sha256.json" not in configuracion:
        with TemporaryDirectory(prefix="fraude_optuna_specs_") as tmp:
            carpeta = Path(tmp)
            _escribir_json(carpeta / "estudio.json", especificacion)
            publicar_archivos(cliente, run_id, "configuracion", carpeta)
    return run_id


def _leer_cv(carpeta, contexto, metricas):
    local = carpeta / "probabilidades_oof.csv.gz"
    archivo = local if local.exists() else carpeta / "probabilidades_oof.zip"
    tabla = pd.read_csv(archivo, float_precision="round_trip")
    prob = tabla["probabilidad_fraude"].to_numpy()
    pd.testing.assert_frame_equal(tabla, _tabla_oof(contexto, prob), check_dtype=False)
    verificar_oof(prob, metricas, contexto)
    return prob


def _preparar_cv_remoto(origen, destino):
    for archivo in origen.iterdir():
        if archivo.name not in {"sha256.json", "probabilidades_oof.csv.gz"}:
            copy2(archivo, destino / archivo.name)
    gzip = origen / "probabilidades_oof.csv.gz"
    if gzip.exists():
        with ZipFile(destino / "probabilidades_oof.zip", "w", ZIP_DEFLATED, compresslevel=3) as comprimido:
            with abrir_gzip(gzip, "rb") as entrada, comprimido.open("probabilidades_oof.csv", "w") as salida:
                copyfileobj(entrada, salida)


def _publicar_trial(cliente, experimento, parent, identidad, carpeta, trial, contexto):
    nombre = f"Trial_{trial.number:03d}"
    tags = TAGS | {"mlflow.parentRunId": parent, "optuna_identity": identidad, "optuna_role": "child",
                   "optuna_trial_number": str(trial.number), "optuna_trial_state": trial.state.name}
    filtro = f"tags.`mlflow.parentRunId` = '{parent}' AND tags.optuna_trial_number = '{trial.number}'"
    run = _buscar(cliente, experimento, filtro)
    if run is None:
        run = cliente.create_run(experimento, run_name=nombre, tags=tags)
    elif any(run.data.tags.get(k) != v for k, v in tags.items()):
        raise RuntimeError(f"El run remoto de {nombre} tiene otra identidad o estado de Optuna.")
    run_id = run.info.run_id
    for k, v in trial.params.items():
        if k in run.data.params and run.data.params[k] != str(v):
            raise RuntimeError(f"El parámetro {k} de {nombre} no coincide con SQLite.")
    pendientes = [Param(k, str(v)) for k, v in trial.params.items() if k not in run.data.params]
    if pendientes:
        cliente.log_batch(run_id, params=pendientes)
    if trial.state != TrialState.COMPLETE:
        if run.info.status != "FAILED":
            cliente.set_terminated(run_id, status="FAILED")
        return run_id
    attrs = trial.user_attrs
    origen = carpeta / "cv" / attrs["huella_cv"]
    if not origen.is_dir():
        raise RuntimeError(f"Falta la evidencia local de {nombre}.")
    metricas = attrs["metricas"] | {"optuna_objective": trial.value, "duracion_trial": attrs["duracion_trial"]}
    if run.info.status != "FINISHED":
        ahora = time_ns() // 1_000_000
        cliente.log_batch(run_id, metrics=[Metric(k, float(v), ahora, 0) for k, v in metricas.items()
                                           if k not in run.data.metrics])
        with TemporaryDirectory(prefix="fraude_optuna_cv_publicar_") as tmp:
            destino = Path(tmp)
            _preparar_cv_remoto(origen, destino)
            publicar_archivos(cliente, run_id, GRUPO_CV, destino,
                              verificar=lambda x: _leer_cv(x, contexto, attrs["metricas"]))
        cliente.set_tag(run_id, "cv_artifact_path", GRUPO_CV)
        cliente.set_terminated(run_id, status="FINISHED")
    else:
        with TemporaryDirectory(prefix="fraude_optuna_cv_") as tmp:
            copia = _descargar(cliente, run_id, GRUPO_CV, tmp)
            if _leer_json(copia / "resultado.json") != _leer_json(origen / "resultado.json"):
                raise RuntimeError(f"El contenido remoto de {nombre} difiere del checkpoint.")
    remoto = cliente.get_run(run_id)
    if not metricas.keys() <= remoto.data.metrics.keys() or any(
        not np.isclose(remoto.data.metrics[k], v, rtol=1e-12, atol=1e-12) for k, v in metricas.items()
    ):
        raise RuntimeError(f"Las métricas registradas para {nombre} no coinciden.")
    return run_id


def _leer_checkpoint(sqlite):
    storage = optuna.storages.RDBStorage(url_sqlite(sqlite), skip_table_creation=True)
    try:
        estudio = optuna.load_study(study_name=NOMBRE_ESTUDIO, storage=storage)
        return estudio.user_attrs, estudio.get_trials(deepcopy=False)
    finally:
        storage.remove_session()
        storage.engine.dispose()


def _subir_checkpoint(cliente, parent, carpeta, identidad, mapa):
    with TemporaryDirectory(prefix="fraude_optuna_snapshot_") as tmp:
        destino = Path(tmp)
        copiar_sqlite(carpeta / "estudio.sqlite3", destino / "estudio.sqlite3")
        atributos, trials = _leer_checkpoint(destino / "estudio.sqlite3")
        if atributos.get("runs_mlflow") != mapa or any(str(t.number) not in mapa for t in trials if t.state.is_finished()):
            return False
        _escribir_json(destino / "checkpoint.json", {"identidad": identidad, "publicados": len(mapa)})
        publicar_archivos(cliente, parent, f"checkpoints/{len(mapa):03d}", destino)
    cliente.set_tag(parent, "checkpoint_trials", str(len(mapa)))
    return True


def seguir_publicacion(cliente, experimento, carpeta, identidad, especificacion, contexto, progreso=print):
    carpeta.mkdir(parents=True, exist_ok=True)
    with bloquear(carpeta / "publicacion.lock"):
        parent = _obtener_parent(cliente, experimento, identidad, especificacion)
        progreso(f"Parent Run · {parent}")
        estudio, _ = abrir_estudio(carpeta, identidad, especificacion)
        mapa = estudio.user_attrs.get("runs_mlflow", {})
        checkpoint = int(cliente.get_run(parent).data.tags.get("checkpoint_trials", "0"))
        with ThreadPoolExecutor(max_workers=6) as publicaciones:
            while len(mapa) < PRESUPUESTO:
                pendientes = {
                    publicaciones.submit(_publicar_trial, cliente, experimento, parent, identidad, carpeta,
                                         trial, contexto): trial
                    for trial in estudio.get_trials(deepcopy=False)
                    if trial.state.is_finished() and str(trial.number) not in mapa
                }
                for tarea in as_completed(pendientes):
                    trial = pendientes[tarea]
                    clave = str(trial.number)
                    mapa[clave] = tarea.result()
                    estudio.set_user_attr("runs_mlflow", mapa)
                    progreso(f"Trial {trial.number:03d} · {trial.state.name} · {mapa[clave]}")
                if len(mapa) > checkpoint and (len(mapa) in (1, PRESUPUESTO) or len(mapa) >= checkpoint + 5):
                    if _subir_checkpoint(cliente, parent, carpeta, identidad, mapa):
                        checkpoint = len(mapa)
                if not pendientes:
                    sleep(15)
        if checkpoint != PRESUPUESTO:
            if not _subir_checkpoint(cliente, parent, carpeta, identidad, mapa):
                raise RuntimeError("El último checkpoint aún tiene trials pendientes de publicar.")
        return parent


def restaurar_checkpoint(cliente, experimento, carpeta, identidad, especificacion):
    """Restaura la última copia íntegra cuando el estudio local aún no existe."""
    if (carpeta / "estudio.sqlite3").exists():
        return False
    remoto = buscar_parent(cliente, experimento, identidad)
    if remoto is None:
        return False
    parent = remoto.info.run_id
    snapshots = sorted((a.path for a in cliente.list_artifacts(parent, "checkpoints") if a.is_dir), reverse=True)
    if not snapshots:
        if cliente.list_artifacts(parent, "configuracion"):
            raise RuntimeError("El Parent Run existe sin un checkpoint recuperable. Usá la copia local.")
        return False
    carpeta.mkdir(parents=True, exist_ok=True)
    with bloquear(carpeta / "ejecucion.lock"):
        for snapshot in snapshots:
            with TemporaryDirectory(prefix="fraude_optuna_restore_") as tmp:
                try:
                    copia = _descargar(cliente, parent, snapshot, tmp)
                    if _leer_json(copia / "checkpoint.json")["identidad"] != identidad:
                        continue
                    sqlite = copia / "estudio.sqlite3"
                    atributos, trials = _leer_checkpoint(sqlite)
                    if atributos["identidad"] != identidad:
                        continue
                except (OSError, ValueError, RuntimeError, mlflow.MlflowException):
                    continue
                mapa = atributos["runs_mlflow"]
                for trial in (t for t in trials if t.state == TrialState.COMPLETE):
                    clave = trial.user_attrs["huella_cv"]
                    destino = carpeta / "cv" / clave
                    if destino.exists():
                        continue
                    with TemporaryDirectory(prefix="fraude_optuna_restore_cv_") as artefactos:
                        cv = _descargar(cliente, mapa[str(trial.number)], GRUPO_CV, artefactos)
                        destino.parent.mkdir(parents=True, exist_ok=True)
                        copytree(cv, destino)
                copy2(sqlite, carpeta / "estudio.sqlite3")
                return True
    raise RuntimeError("No se encontró un checkpoint remoto válido.")


def seleccionar_finalistas(estudio):
    completos = estudio.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    ranking = sorted(completos, key=lambda t: (-t.value, t.number))
    unicos = {}
    for trial in ranking:
        unicos.setdefault(trial.user_attrs["huella_cv"], trial)
    if len(unicos) < 5:
        raise RuntimeError("Hay menos de cinco configuraciones completas y distintas.")
    return list(unicos.values())[:5]


def _verificar_modelo_final(carpeta, contexto):
    modelo = mlflow.sklearn.load_model(str(carpeta / "modelo"))
    if hasattr(modelo.named_steps["balanceo"], "nn_k_"):
        raise RuntimeError("El pipeline archivado conserva el vecindario de Train de SMOTE.")
    with threadpool_limits(limits=contexto["opciones"]["hilos"]):
        np.testing.assert_allclose(
            probabilidad_positiva(modelo, _muestra_train(contexto)),
            _leer_json(carpeta / "probabilidades_control.json"), rtol=1e-10, atol=1e-12,
        )
    return _leer_json(carpeta / "registro.json")["metricas"]["refit_time"]


def refits_finalistas(estudio, carpeta, cliente, base, catalogo, contexto, progreso=print):
    finalistas = seleccionar_finalistas(estudio)
    mapa = estudio.user_attrs["runs_mlflow"]
    tiempos = dict(estudio.user_attrs.get("refit_times", {}))
    with bloquear(carpeta / "refits.lock"):
        for puesto, trial in enumerate(finalistas, 1):
            numero = str(trial.number)
            run_id = mapa[numero]
            remoto = cliente.get_run(run_id)
            if remoto.data.tags.get("refit_verificado") == "true":
                with TemporaryDirectory(prefix="fraude_optuna_verificar_final_") as tmp:
                    tiempos[numero] = _verificar_modelo_final(_descargar(cliente, run_id, "finalista", tmp), contexto)
                estudio.set_user_attr("refit_times", tiempos)
                continue
            origen = carpeta / "cv" / trial.user_attrs["huella_cv"]
            destino = carpeta / "refits" / numero
            if not destino.exists():
                config = configurar_trial(base, trial.number, trial.params)
                config["fase_escalado"] = {"scope": "full", "stage": "hyperparameter_tuning", "run_id": RUN_REFERENCIA}
                efectiva = configuracion_efectiva(config, catalogo, contexto) | {
                    "tuning": True, "sampler_neighbor_cache_serialized": False,
                }
                with remuestreo.medir_remuestreo() as muestras, escalado_audit.medir_escalado() as escalados:
                    modelo, segundos = entrenar_modelo(
                        config, catalogo, contexto["X"], contexto["y"], contexto["opciones"]["hilos"],
                    )
                auditoria = _auditar_fase_escalado(escalados, muestras, contexto | {"folds": ()}, efectiva)
                assert auditoria.iloc[0]["fraudes_sinteticos"] == 743
                muestra = _muestra_train(contexto)
                with threadpool_limits(limits=contexto["opciones"]["hilos"]):
                    control = probabilidad_positiva(modelo, muestra)
                    # El estimador de vecinos retiene las filas minoritarias escaladas del ajuste.
                    del modelo.named_steps["balanceo"].nn_k_
                    np.testing.assert_array_equal(probabilidad_positiva(modelo, muestra), control)
                resumen = trial.user_attrs["metricas"] | {"refit_time": segundos}
                oof = _leer_cv(origen, contexto, trial.user_attrs["metricas"])
                tmp = destino.with_suffix(".tmp")
                if tmp.exists():
                    rmtree(tmp)
                tmp.mkdir(parents=True)
                _preparar_registro(tmp, contexto, efectiva, huella(efectiva), modelo, pd.read_csv(origen / "folds.csv"),
                                   oof, resumen, progreso, auditoria_escalado=auditoria, guardar_oof=False)
                tmp.rename(destino)
            _verificar_modelo_final(destino, contexto)
            publicar_archivos(cliente, run_id, "finalista", destino,
                              verificar=lambda copia: _verificar_modelo_final(copia, contexto))
            tiempo = _leer_json(destino / "registro.json")["metricas"]["refit_time"]
            cliente.log_metric(run_id, "refit_time", tiempo)
            cliente.set_tag(run_id, "finalist_rank", str(puesto))
            cliente.set_tag(run_id, "smote_neighbor_cache_serialized", "false")
            cliente.set_tag(run_id, "refit_verificado", "true")
            tiempos[numero] = tiempo
            estudio.set_user_attr("refit_times", tiempos)
            progreso(f"Trial {trial.number:03d} · refit verificado · {tiempo:.2f} s")
    return finalistas, tiempos
