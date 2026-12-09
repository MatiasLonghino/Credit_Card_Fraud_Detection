"""Catálogo, validación y evaluación reutilizables para clasificación binaria."""

import hashlib
import inspect
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, auc,
    average_precision_score, classification_report, confusion_matrix, log_loss,
    matthews_corrcoef, precision_recall_curve, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits


DEPENDENCIAS = (
    "numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn",
    "sklearn-compat", "threadpoolctl", "matplotlib", "mlflow-skinny", "cloudpickle", "python-dotenv",
)


def catalogo_algoritmos(semilla, hilos=8):
    penalizacion = inspect.signature(LogisticRegression).parameters["penalty"].default
    l2 = {"l1_ratio": 0.0} if penalizacion == "deprecated" else {"penalty": "l2"}
    arbol = {
        "nombre": "Decision Tree", "familia": "individual",
        "constructor": DecisionTreeClassifier, "escalado": True,
        "params": {"criterion": "gini", "max_depth": 10, "min_samples_split": 2,
                   "min_samples_leaf": 1, "max_features": None, "ccp_alpha": 0.0,
                   "class_weight": None, "random_state": semilla},
    }

    def arbol_base(**ajustes):
        return arbol["constructor"](**(arbol["params"] | ajustes))

    from xgboost import XGBClassifier

    return {
        "knn": {
            "nombre": "K-Nearest Neighbors", "familia": "individual",
            "constructor": KNeighborsClassifier, "escalado": True,
            "params": {"n_neighbors": 5, "weights": "uniform", "metric": "minkowski",
                       "p": 2, "algorithm": "auto", "n_jobs": 1},
        },
        "logistic_regression": {
            "nombre": "Logistic Regression", "familia": "individual",
            "constructor": LogisticRegression, "escalado": True,
            "regularizacion": "L2",
            "params": {**l2, "C": 1.0, "solver": "lbfgs", "max_iter": 2000,
                       "class_weight": None, "random_state": semilla},
        },
        "decision_tree": arbol,
        "bagging": {
            "nombre": "Bagging", "familia": "ensemble",
            "constructor": BaggingClassifier, "escalado": True,
            "params": {"estimator": arbol_base(), "n_estimators": 50,
                       "max_samples": 1.0, "max_features": 1.0, "bootstrap": True,
                       "random_state": semilla, "n_jobs": hilos},
        },
        "random_forest": {
            "nombre": "Random Forest", "familia": "ensemble",
            "constructor": RandomForestClassifier, "escalado": True,
            "params": {"n_estimators": 100, "max_depth": 10, "min_samples_split": 2,
                       "min_samples_leaf": 1, "max_features": "sqrt", "criterion": "gini",
                       "bootstrap": True, "class_weight": None, "random_state": semilla,
                       "n_jobs": hilos},
        },
        "adaboost": {
            "nombre": "AdaBoost", "familia": "ensemble",
            "constructor": AdaBoostClassifier, "escalado": True,
            "params": {"estimator": arbol_base(max_depth=1), "n_estimators": 50,
                       "learning_rate": 1.0, "random_state": semilla},
        },
        "gradient_boosting": {
            "nombre": "Gradient Boosting", "familia": "ensemble",
            "constructor": GradientBoostingClassifier, "escalado": True,
            "params": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3,
                       "min_samples_split": 2, "min_samples_leaf": 1, "subsample": 1.0,
                       "max_features": None, "loss": "log_loss", "random_state": semilla},
        },
        "xgboost": {
            "nombre": "XGBoost", "familia": "ensemble",
            "constructor": XGBClassifier, "escalado": True, "dependencias": ("xgboost",),
            "params": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 6,
                       "min_child_weight": 1, "gamma": 0, "subsample": 0.8,
                       "colsample_bytree": 0.8, "reg_alpha": 0, "reg_lambda": 1,
                       "objective": "binary:logistic", "tree_method": "hist", "scale_pos_weight": 1,
                       "random_state": semilla, "n_jobs": hilos},
        },
    }


def crear_preprocesador(columnas):
    return ColumnTransformer(
        [("robust", RobustScaler(), list(columnas))], remainder="passthrough", n_jobs=1
    )


def crear_pipeline(config, catalogo):
    algoritmo = catalogo[config["algoritmo"]]
    modelo = algoritmo["constructor"](**(algoritmo["params"] | config.get("hiperparametros", {})))
    columnas = config.get("columnas_escaladas", ("Time", "Amount") if algoritmo["escalado"] else ())
    pasos = [("preprocesamiento", crear_preprocesador(columnas) if columnas else "passthrough")]
    balanceo = config.get("balanceo")
    if balanceo is not None:
        pasos.append(("balanceo", balanceo["constructor"](**balanceo.get("params", {}))))
    return Pipeline([*pasos, ("modelo", modelo)])


_crear_pipeline_original = crear_pipeline


def _crear_pipeline_ampliado(config, catalogo):
    from smote_audit import RobustScalerCronometrado

    balanceo = config.get("balanceo")
    multiple = isinstance(balanceo, (list, tuple))
    etapas = list(balanceo) if multiple else ([balanceo] if balanceo is not None else [])
    if multiple:
        pipeline = _crear_pipeline_original(config | {"balanceo": None}, catalogo)
        pasos = [(f"balanceo_{i}", etapa["constructor"](**etapa.get("params", {})))
                 for i, etapa in enumerate(etapas, start=1)]
        pipeline.steps[1:1] = pasos
    else:
        pipeline = _crear_pipeline_original(config, catalogo)
    if any(etapa["metodo"] == "smote" for etapa in etapas):
        prep = pipeline.named_steps["preprocesamiento"]
        if prep != "passthrough":
            nombre, escalador, columnas = prep.transformers[0]
            prep.transformers = [(nombre, RobustScalerCronometrado(**escalador.get_params()), columnas)]
    return pipeline


def crear_pipeline(config, catalogo):
    pipeline = _crear_pipeline_ampliado(config, catalogo)
    if config.get("fase_escalado"):
        from escalado_audit import RobustScalerAuditado

        prep = pipeline.named_steps["preprocesamiento"]
        nombre, escalador, columnas = prep.transformers[0]
        prep.transformers = [(nombre, RobustScalerAuditado(**escalador.get_params()), columnas)]
    return pipeline


def sha_archivo(ruta):
    with Path(ruta).open("rb") as archivo:
        return hashlib.file_digest(archivo, "sha256").hexdigest()


def huella_indices(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def _serializar(valor):
    if isinstance(valor, np.generic):
        return valor.item()
    if isinstance(valor, np.ndarray):
        return valor.tolist()
    if isinstance(valor, BaseEstimator):
        return {"constructor": _serializar(type(valor)), "params": valor.get_params(deep=False)}
    if callable(valor):
        return f"{valor.__module__}.{valor.__qualname__}"
    raise TypeError(f"Tipo no serializable: {type(valor).__name__}.")


def json_canonico(valor):
    return json.dumps(valor, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False, default=_serializar)


def preparar_contexto(X_train, y_train, indices_test, ruta_csv, semilla, test_size, raiz,
                      umbral=.50, beta=2, etiqueta_positiva=1, n_folds=5, hilos=8):
    if etiqueta_positiva != 1 or set(y_train.unique()) != {0, 1}:
        raise ValueError("Se espera Class binaria y etiqueta positiva 1.")
    if not X_train.index.equals(y_train.index) or not X_train.index.is_unique:
        raise ValueError("Los índices de los predictores y etiquetas de Train deben coincidir.")
    if X_train.index.intersection(indices_test).size:
        raise ValueError("Se encontraron índices compartidos con Test.")
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=semilla)
    folds = tuple(cv.split(X_train, y_train))
    huellas_folds = [
        {"train": huella_indices(X_train.index[train]), "validacion": huella_indices(X_train.index[val])}
        for train, val in folds
    ]
    metadatos = {
        "dataset_sha256": sha_archivo(ruta_csv),
        "train_sha256": huella_indices(X_train.index),
        "test_sha256": huella_indices(indices_test),
        "folds": huellas_folds,
        "filas_train": len(X_train),
        "filas_test": len(indices_test),
        "filas_totales": len(X_train) + len(indices_test),
        "distribucion_clases_train": {str(int(k)): int(v) for k, v in y_train.value_counts().items()},
        "predictoras": X_train.columns.tolist(),
        "tipos_predictoras": X_train.dtypes.astype(str).to_dict(),
        "target": y_train.name,
    }
    versiones = {paquete: version(paquete) for paquete in DEPENDENCIAS}
    opciones = {
        "semilla": semilla, "test_size": test_size, "umbral": umbral, "beta": beta,
        "etiqueta_positiva": etiqueta_positiva, "hilos": hilos,
        "cv": {"metodo": type(cv).__name__, "n_splits": cv.n_splits, "shuffle": cv.shuffle,
               "random_state": cv.random_state},
        "metrica_principal": "pr_auc", "integracion_pr": "trapezoidal",
    }
    procedencia = {
        clave: subprocess.check_output(["git", "-C", str(raiz), "rev-parse", *argumentos],
                                       text=True).strip()
        for clave, argumentos in {"git_commit": ["HEAD"], "branch": ["--abbrev-ref", "HEAD"]}.items()
    }
    return {
        "X": X_train, "y": y_train, "folds": folds, "metadatos": metadatos, "opciones": opciones,
        "versiones": {"python": platform.python_version(), **versiones}, "git": procedencia,
    }


def calcular_metricas(y, prob, umbral, beta):
    y = np.asarray(y)
    prob = np.asarray(prob, dtype=float)
    if y.shape != prob.shape or not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
        raise ValueError("Se esperaba una probabilidad válida por observación.")
    pred = prob >= umbral
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())

    def dividir(a, b):
        return a / b if b else 0.0

    precision = dividir(tp, tp + fp)
    recall = dividir(tp, tp + fn)
    especificidad = dividir(tn, tn + fp)
    dos_clases = bool((tp + fn) and (tn + fp))
    if dos_clases:
        p_curva, r_curva, _ = precision_recall_curve(y, prob, pos_label=1)
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": dividir(tp + tn, len(y)), "precision": precision, "recall": recall,
        "specificity": especificidad,
        "f1_score": dividir(2 * tp, 2 * tp + fp + fn),
        "f2_score": dividir((1 + beta**2) * tp, (1 + beta**2) * tp + beta**2 * fn + fp),
        "roc_auc": roc_auc_score(y, prob) if dos_clases else np.nan,
        "pr_auc": auc(r_curva, p_curva) if dos_clases else np.nan,
        "average_precision": average_precision_score(y, prob) if dos_clases else np.nan,
        "balanced_accuracy": (recall + especificidad) / 2 if dos_clases else np.nan,
        "mcc": matthews_corrcoef(y, pred),
        "log_loss": log_loss(y, prob, labels=[0, 1]),
    }


def probabilidad_positiva(modelo, X):
    clases = np.asarray(modelo.classes_)
    if set(clases) != {0, 1}:
        raise ValueError(f"Clases inesperadas en el estimador: {clases}.")
    return modelo.predict_proba(X)[:, np.flatnonzero(clases == 1).item()]


def entrenar_modelo(config, catalogo, X, y, hilos):
    modelo = crear_pipeline(config, catalogo)
    with threadpool_limits(limits=hilos):
        inicio = perf_counter()
        modelo.fit(X, y)
        duracion = perf_counter() - inicio
    return modelo, duracion


def validar_modelo(config, catalogo, contexto, progreso=print):
    X, y = contexto["X"], contexto["y"]
    opciones = contexto["opciones"]
    hilos, umbral, beta = (opciones[k] for k in ("hilos", "umbral", "beta"))
    predicciones_oof = np.full(len(y), np.nan)
    visitas = np.zeros(len(y), dtype=np.int16)
    filas = []
    for numero, (train, val) in enumerate(contexto["folds"], start=1):
        progreso(f'{config["id"]} · fold {numero}/{len(contexto["folds"])}')
        X_fit, y_fit = X.iloc[train], y.iloc[train]
        modelo, ajuste = entrenar_modelo(config, catalogo, X_fit, y_fit, hilos)
        fila = {"fold": numero, "train_rows": len(train), "val_rows": len(val),
                "training_time": ajuste}
        with threadpool_limits(limits=hilos):
            for nombre, X_parte, y_parte in (("train", X_fit, y_fit), ("val", X.iloc[val], y.iloc[val])):
                inicio = perf_counter()
                prob = probabilidad_positiva(modelo, X_parte)
                fila[f"{nombre}_prediction_time"] = perf_counter() - inicio
                fila.update({f"{nombre}_{k}": v for k, v in calcular_metricas(y_parte, prob, umbral, beta).items()})
                if nombre == "val":
                    predicciones_oof[val] = prob
                    np.add.at(visitas, val, 1)
        filas.append(fila)
        progreso(f'{config["id"]} · fold {numero} · PR-AUC {fila["val_pr_auc"]:.5f}')
        del modelo

    if not np.all(visitas == 1) or not np.isfinite(predicciones_oof).all():
        raise ValueError("Cada fila de Train debe tener una única probabilidad out-of-fold.")
    resultados = pd.DataFrame(filas)
    columnas_metricas = resultados.drop(columns=["fold", "train_rows", "val_rows"])
    resumen = {f"{k}_{sufijo}": v for sufijo, estadisticos in (
        ("mean", columnas_metricas.mean()), ("std", columnas_metricas.std(ddof=1))
    ) for k, v in estadisticos.items()}
    metricas_oof = calcular_metricas(y, predicciones_oof, umbral, beta)
    for metrica in metricas_oof:
        if metrica not in {"tp", "tn", "fp", "fn"}:
            resumen[f"{metrica}_gap"] = resumen[f"train_{metrica}_mean"] - resumen[f"val_{metrica}_mean"]
    resumen.update({f"oof_{k}": v for k, v in metricas_oof.items()})
    resumen["prediction_time_mean"] = resumen["val_prediction_time_mean"]
    resumen["prediction_time_std"] = resumen["val_prediction_time_std"]
    return resultados, predicciones_oof, resumen


def usa_smote_en_pipeline(estrategia):
    pasos = estrategia["params"].get("pasos", [estrategia])
    return any(paso["metodo"] == "smote" for paso in pasos)


def configuracion_efectiva(config, catalogo, contexto):
    pipeline = crear_pipeline(config, catalogo)
    entrada = catalogo[config["algoritmo"]]
    paso_modelo = pipeline.named_steps["modelo"]
    prep = pipeline.named_steps["preprocesamiento"]
    balanceo = pipeline.named_steps.get("balanceo")
    cientificas = (
        crear_preprocesador, _crear_pipeline_original, preparar_contexto, huella_indices, calcular_metricas,
        probabilidad_positiva, entrenar_modelo, validar_modelo, generar_artefactos,
    )
    hiperparametros = {
        key: "NaN" if isinstance(valor, (float, np.floating)) and np.isnan(valor) else valor
        for key, valor in paso_modelo.get_params(deep=True).items()
    }
    if isinstance(config.get("balanceo"), (list, tuple)):
        pasos = [
            {"metodo": etapa["metodo"], "params": pipeline.named_steps[f"balanceo_{i}"].get_params(deep=False)}
            for i, etapa in enumerate(config["balanceo"], start=1)
        ]
        metodos = [paso["metodo"] for paso in pasos]
        metodo = "smote_rus" if metodos == ["smote", "random_undersampling"] else "+".join(metodos)
        estrategia = {"metodo": metodo, "params": {"pasos": pasos}}
    elif balanceo is not None:
        estrategia = {"metodo": config["balanceo"]["metodo"], "params": balanceo.get_params(deep=False)}
    else:
        estrategia = {"metodo": "none", "params": {}}
    usa_smote = usa_smote_en_pipeline(estrategia)
    if config.get("fase_escalado"):
        import escalado_audit

        codigo_escalado = Path(escalado_audit.__file__).read_bytes().replace(b"\r\n", b"\n")
        identidad_fase = {"fase_escalado": config["fase_escalado"],
                          "codigo_escalado_sha256": hashlib.sha256(codigo_escalado).hexdigest()}
    else:
        identidad_fase = {}
    return {
        "set": config["set"], "experiment_id": config["id"], "algorithm": config["algoritmo"],
        "model_family": catalogo[config["algoritmo"]]["familia"],
        "constructor": f"{type(paso_modelo).__module__}.{type(paso_modelo).__qualname__}",
        "hiperparametros": hiperparametros,
        "regularizacion": entrada.get("regularizacion"),
        "preprocesamiento": {
            "metodo": "RobustScaler", "columnas": list(prep.transformers[0][2]),
            "escalador": prep.transformers[0][1].get_params(), "remainder": prep.remainder,
            "n_jobs": prep.n_jobs,
        } if prep != "passthrough" else {"metodo": "none"},
        "balanceo": estrategia,
        "datos": contexto["metadatos"], "opciones": contexto["opciones"],
        "versiones": contexto["versiones"] | {pkg: version(pkg) for pkg in entrada.get("dependencias", ())},
        "code_sha256": hashlib.sha256("\n".join(map(inspect.getsource, cientificas)).encode()).hexdigest(),
        "feature_selection": False, "tuning": False,
        **identidad_fase,
        **({"confusion_oof_doble": True} if config.get("confusion_oof_doble") else {}),
        **({"codigo_pipeline_balanceado_sha256":
            hashlib.sha256(inspect.getsource(_crear_pipeline_ampliado).encode()).hexdigest()} if usa_smote else {}),
    }


def generar_artefactos(carpeta, resultados, y, oof, umbral):
    pred = oof >= umbral
    resultados.to_csv(carpeta / "folds.csv", index=False)
    reporte = classification_report(y, pred, labels=[0, 1], target_names=["Legítima", "Fraude"],
                                    zero_division=0, output_dict=True)
    (carpeta / "classification_report.json").write_text(json_canonico(reporte), encoding="utf-8")
    cm = confusion_matrix(y, pred, labels=[0, 1])
    pd.DataFrame(cm, index=[0, 1], columns=[0, 1]).to_csv(carpeta / "confusion_oof.csv", index_label="clase_real")
    for tipo, nombre in (
        (ConfusionMatrixDisplay, "confusion_oof"), (RocCurveDisplay, "roc_oof"),
        (PrecisionRecallDisplay, "precision_recall_oof"),
    ):
        fig, ax = plt.subplots(figsize=(6.5, 4.5), layout="constrained")
        tipo.from_predictions(y, pred if tipo is ConfusionMatrixDisplay else oof, ax=ax)
        if tipo is PrecisionRecallDisplay:
            ax.axhline(float(y.mean()), color="gray", linestyle=":", label="Prevalencia")
            ax.legend()
        ax.set_title(nombre.replace("_", " ").upper())
        fig.savefig(carpeta / f"{nombre}.png", dpi=140)
        plt.close(fig)


def comparar_experimentos(resultados, ampliar=False):
    tabla = pd.DataFrame(resultados).sort_values("val_pr_auc_mean", ascending=False, ignore_index=True)
    metricas = [
        ("PR-AUC", ["val_pr_auc_mean"]), ("ROC-AUC", ["val_roc_auc_mean"]),
        ("Precision y recall", ["val_precision_mean", "val_recall_mean"]),
        ("F1 y F2", ["val_f1_score_mean", "val_f2_score_mean"]),
        ("MCC", ["val_mcc_mean"]), ("PR-AUC por partición", ["train_pr_auc_mean", "val_pr_auc_mean"]),
        ("Tiempo de ajuste por fold (s)", ["training_time_mean"]),
        ("Tiempo de predicción de validación por fold (s)", ["prediction_time_mean"]),
    ]
    if ampliar:
        metricas.extend([
            ("Average Precision", ["val_average_precision_mean"]),
            ("Errores OOF", ["oof_fp", "oof_fn"]),
            ("Gaps de generalización", ["pr_auc_gap", "f2_score_gap"]),
            ("Estabilidad de PR-AUC · desvío", ["val_pr_auc_std"]),
        ])
    etiquetas = tabla["algoritmo"]
    filas = len(metricas) // 2
    alto_por_fila = max(3, .23 * len(tabla) + 1)
    fig, ejes = plt.subplots(filas, 2, figsize=(14, filas * alto_por_fila), layout="constrained")
    for ax, (titulo, columnas) in zip(ejes.flat, metricas):
        datos = tabla.set_index(etiquetas)[columnas]
        desviaciones = [c.removesuffix("_mean") + "_std" for c in columnas]
        incertidumbre = tabla[desviaciones].to_numpy().T if set(desviaciones) <= set(tabla.columns) else None
        datos.columns = [c.removesuffix("_mean").replace("val_", "Validación · ")
                         .replace("train_", "Train · ").replace("_", " ") for c in columnas]
        datos.plot.barh(xerr=incertidumbre, ax=ax, legend=len(columnas) > 1, title=titulo)
        ax.invert_yaxis()
        ax.set_ylabel("")
    return tabla, fig


def presentar_comparacion(resultados, ampliar=False):
    from IPython.display import display

    tabla, fig = comparar_experimentos(resultados, ampliar=ampliar)
    identificacion = ["algoritmo", "experiment_id", "balanceo", "estado", "origen", "run_id", "dagshub"]
    display(tabla[identificacion].style.format(hyperlinks="html"))
    metricas = ("pr_auc", "roc_auc", "precision", "recall", "f1_score", "f2_score", "mcc")
    for prefijo in ("val", "train"):
        columnas = [f"{prefijo}_{metrica}_{estadistico}"
                    for metrica in metricas for estadistico in ("mean", "std")]
        display(tabla[["experiment_id", *columnas]].round(4))
    display(tabla[[
        "experiment_id", "pr_auc_gap", "f2_score_gap", "oof_pr_auc", "oof_average_precision",
        "training_time_mean", "training_time_std", "prediction_time_mean", "prediction_time_std",
        "refit_time",
    ]].round(4))
    if ampliar:
        display(tabla[[
            "experiment_id", "val_average_precision_mean", "val_average_precision_std",
            "val_balanced_accuracy_mean", "val_balanced_accuracy_std",
            "val_log_loss_mean", "val_log_loss_std", "oof_tp", "oof_tn", "oof_fp", "oof_fn",
        ]].round(4))
    display(fig)
    plt.close(fig)
    return tabla


def figura_confusiones_oof(tabla, por_fila=4, etiquetas=("Legítima", "Fraude")):
    columnas = min(por_fila, len(tabla))
    filas = (len(tabla) + columnas - 1) // columnas
    fig, ejes = plt.subplots(filas, columnas, figsize=(3.5 * columnas, 3.25 * filas),
                             squeeze=False, layout="constrained")
    for ax, r in zip(ejes.flat, tabla.itertuples(index=False)):
        matriz = np.array([[r.oof_tn, r.oof_fp], [r.oof_fn, r.oof_tp]], dtype=int)
        proporciones = matriz / matriz.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(proporciones.sum(axis=1), [1, 1])
        grafico = ConfusionMatrixDisplay(proporciones, display_labels=etiquetas)
        grafico.plot(ax=ax, cmap="Blues", colorbar=False, im_kw={"vmin": 0, "vmax": 1})
        for i, j in np.ndindex(matriz.shape):
            cantidad, porcentaje = f"{matriz[i, j]:,}", f"{proporciones[i, j]:.2%}"
            grafico.text_[i, j].set_text(f"{cantidad}\n{porcentaje}")
        ax.set(title=r.algoritmo, xlabel="Predicción", ylabel="Clase real")
    for ax in list(ejes.flat)[len(tabla):]:
        ax.set_visible(False)
    fig.suptitle("Matrices de confusión OOF · recuentos y porcentajes por clase real")
    return fig


def mostrar_confusiones_oof(tabla, por_fila=4, etiquetas=("Legítima", "Fraude")):
    from IPython.display import display

    fig = figura_confusiones_oof(tabla, por_fila=por_fila, etiquetas=etiquetas)
    display(fig)
    plt.close(fig)


def describir_baseline(tabla):
    from IPython.display import Markdown, display

    mayor = tabla.iloc[0]
    gap = tabla.loc[tabla["pr_auc_gap"].idxmax()]
    menor_train = tabla.loc[tabla["train_pr_auc_mean"].idxmin()]
    estable = tabla.loc[tabla["val_pr_auc_std"].idxmin()]
    ajuste = tabla.loc[tabla["training_time_mean"].idxmax()]
    prediccion = tabla.loc[tabla["prediction_time_mean"].idxmax()]
    display(Markdown(
        f"- **PR-AUC de validación.** {mayor['algoritmo']} encabeza esta comparación "
        f"({mayor['val_pr_auc_mean']:.4f} ± {mayor['val_pr_auc_std']:.4f}).\n"
        f"- **Generalización.** {gap['algoritmo']} tiene el mayor gap Train − Validación "
        f"({gap['pr_auc_gap']:+.4f}). {menor_train['algoritmo']} tiene la menor PR-AUC "
        f"de Train ({menor_train['train_pr_auc_mean']:.4f}, con "
        f"{menor_train['val_pr_auc_mean']:.4f} en validación). Estos resultados orientan la revisión "
        "de sobreajuste o subajuste junto con el desempeño absoluto y la variabilidad entre folds.\n"
        f"- **Estabilidad.** {estable['algoritmo']} tiene el menor desvío de PR-AUC "
        f"entre folds ({estable['val_pr_auc_std']:.4f}).\n"
        f"- **Costo por fold.** {ajuste['algoritmo']} tiene el mayor tiempo medio de ajuste "
        f"({ajuste['training_time_mean']:.2f} s) y {prediccion['algoritmo']} el mayor tiempo "
        f"medio de predicción en validación ({prediccion['prediction_time_mean']:.2f} s)."
    ))


def comparar_con_baseline(resultados):
    """Consolida los cambios medios y las diferencias por fold de cada pareja."""
    columnas = {
        "PR-AUC": "val_pr_auc_mean", "ROC-AUC": "val_roc_auc_mean",
        "Precisión": "val_precision_mean", "Recall": "val_recall_mean", "F1": "val_f1_score_mean",
        "F2": "val_f2_score_mean", "MCC": "val_mcc_mean", "FP OOF": "oof_fp",
        "AP": "val_average_precision_mean", "Log Loss": "val_log_loss_mean",
        "TP OOF": "oof_tp", "FN OOF": "oof_fn",
        "gap PR-AUC": "pr_auc_gap", "gap F2": "f2_score_gap",
        "ajuste (s)": "training_time_mean", "predicción (s)": "prediction_time_mean",
    }
    pares, folds, escenarios = [], [], []
    for balanceado in resultados:
        base = balanceado["referencia"]
        pares.append({
            "Algoritmo": balanceado["algoritmo"], "Baseline": base["experiment_id"],
            "Undersampling": balanceado["experiment_id"],
            "PR-AUC Baseline": base["val_pr_auc_mean"], "PR-AUC Undersampling": balanceado["val_pr_auc_mean"],
            **{f"Δ {titulo}": balanceado[k] - base[k] for titulo, k in columnas.items()},
            "Run Baseline": base["dagshub"], "Run Undersampling": balanceado["dagshub"],
        })
        folds.append(balanceado["comparacion_folds"].assign(
            experiment_id=balanceado["experiment_id"], baseline_id=base["experiment_id"]
        ))
        for resultado, etiqueta in ((base, "Baseline"), (balanceado, "RUS")):
            fila = {k: v for k, v in resultado.items()
                    if k not in {"referencia", "remuestreo", "comparacion_folds"}}
            escenarios.append({**fila, "algoritmo": f"{resultado['algoritmo']} · {etiqueta}"})
    return pd.DataFrame(pares), pd.concat(folds, ignore_index=True), escenarios


def consolidar_experimentacion(resultados_set_3, resultados_set_4):
    balanceados = [*resultados_set_3, *resultados_set_4]
    impacto, _, escenarios = comparar_con_baseline(balanceados)
    ids_esperados = {f"EXP-{i:02}" for i in range(1, 17)}
    if (len(escenarios) != 16 or {r["experiment_id"] for r in escenarios} != ids_esperados
            or len({r["run_id"] for r in escenarios}) != 16):
        raise ValueError("La comparación global requiere las 16 configuraciones verificadas.")
    protocolos = {r["protocolo_sha256"] for r in escenarios}
    if len(protocolos) != 1 or any(r["estado"] != "FINISHED" for r in escenarios):
        raise ValueError("Los runs no comparten un único protocolo de evaluación verificado.")

    mayores = {"tp", "tn", "accuracy", "precision", "recall", "specificity", "f1_score",
               "f2_score", "roc_auc", "pr_auc", "balanced_accuracy", "mcc", "average_precision"}
    menores = {"fp", "fn", "log_loss", "training_time", "prediction_time", "refit_time"}
    cambios = []
    for balanceado in balanceados:
        base = balanceado["referencia"]
        for metrica in sorted(base.keys() & balanceado.keys()):
            anterior, actual = base[metrica], balanceado[metrica]
            if not isinstance(anterior, (int, float)) or not isinstance(actual, (int, float)):
                continue
            clave = metrica.removeprefix("train_").removeprefix("val_").removeprefix("oof_").removesuffix("_mean")
            sentido = ("Menor" if clave in menores or metrica.endswith("_std")
                       else "Mayor" if clave in mayores else "Descriptivo")
            delta = actual - anterior
            efecto = ("Descriptivo" if sentido == "Descriptivo" else "Igual" if delta == 0
                      else "Mejora" if (delta > 0) == (sentido == "Mayor") else "Disminución")
            cambios.append({
                "Algoritmo": balanceado["algoritmo"], "Baseline": base["experiment_id"],
                "Undersampling": balanceado["experiment_id"], "Métrica": metrica,
                "Valor Baseline": anterior, "Valor Undersampling": actual,
                "Delta": delta, "Diferencia absoluta": abs(delta), "Preferencia": sentido, "Efecto": efecto,
            })
    return escenarios, impacto, pd.DataFrame(cambios)


def comparar_proporciones_rus(parciales, completos):
    """Reúne las tres variantes de cada algoritmo con su misma referencia histórica."""
    por_algoritmo = {r["algoritmo"]: r for r in parciales}
    balanceados = []
    for completo in completos:
        parcial = por_algoritmo[completo["algoritmo"]]
        if (parcial["referencia"]["run_id"] != completo["referencia"]["run_id"]
                or parcial["configuracion_sampler"]["sampling_strategy"] != .10
                or completo["configuracion_sampler"]["sampling_strategy"] != 1.0):
            raise ValueError(f"Configuraciones de remuestreo incompatibles para {completo['algoritmo']}.")
        balanceados.extend((parcial, completo))
    _, _, escenarios = comparar_con_baseline(balanceados)
    if len({r["protocolo_sha256"] for r in escenarios}) != 1:
        raise ValueError("Las tres configuraciones deben usar el mismo protocolo de evaluación.")
    proporciones = {r["run_id"]: r["configuracion_sampler"]["sampling_strategy"] for r in balanceados}
    comparables = {}
    for escenario in escenarios:
        id_run = escenario["run_id"]
        if id_run in proporciones:
            nombre = escenario["algoritmo"].removesuffix(" · RUS")
            escenario["algoritmo"] = f"{nombre} · RUS {proporciones[id_run]:.2f}"
        comparables[id_run] = escenario
    return list(comparables.values())


def comparar_estrategias_smote(parciales, completos, resultados_smote, *,
                               proporcion=.50, escenarios_smote_previos=()):
    """Compara SMOTE con Baseline, RUS y las proporciones SMOTE previas."""
    algoritmos = {r["algoritmo"] for r in resultados_smote}
    otros = comparar_proporciones_rus(
        [r for r in parciales if r["algoritmo"] in algoritmos],
        [r for r in completos if r["algoritmo"] in algoritmos],
    )
    _, _, escenarios_smote = comparar_con_baseline(resultados_smote)
    por_id = {r["run_id"]: r for r in escenarios_smote}
    columnas = {
        "PR-AUC": "val_pr_auc_mean", "Precisión": "val_precision_mean",
        "Recall": "val_recall_mean", "F2": "val_f2_score_mean", "MCC": "val_mcc_mean",
        "Log Loss": "val_log_loss_mean", "FP OOF": "oof_fp", "FN OOF": "oof_fn",
        "Gap PR-AUC": "pr_auc_gap", "Ajuste (s)": "training_time_mean",
        "Predicción (s)": "prediction_time_mean",
    }
    if escenarios_smote_previos:
        columnas.update({"Average Precision": "val_average_precision_mean", "Gap F2": "f2_score_gap"})
    escenarios, deltas = [], []
    for r in resultados_smote:
        nombre = r["algoritmo"]
        conjunto = [fila for fila in otros if fila["algoritmo"].rsplit(" · ", 1)[0] == nombre]
        ids = {fila["run_id"] for fila in conjunto}
        if (len(conjunto) != 3 or r["referencia"]["run_id"] not in ids
                or r["balanceo"] != "smote" or r["configuracion_sampler"]["sampling_strategy"] != proporcion):
            raise ValueError(f"Las variantes de {nombre} no son comparables.")
        if escenarios_smote_previos:
            previos = [fila for fila in escenarios_smote_previos if fila["algoritmo"] == f"{nombre} · SMOTE 0.50"]
            if (len(previos) != 1 or previos[0]["balanceo"] != "smote"
                    or previos[0]["configuracion_sampler"]["sampling_strategy"] != .50):
                raise ValueError(f"Falta una referencia SMOTE 0.50 verificada para {nombre}.")
            conjunto.extend(previos)
        smote = por_id[r["run_id"]] | {"algoritmo": f"{nombre} · SMOTE {proporcion:.2f}"}
        escenarios.extend([*conjunto, smote])
        for base in conjunto:
            deltas.append({
                "Algoritmo": nombre, "Referencia": base["algoritmo"].rsplit(" · ", 1)[1],
                "ID referencia": base["experiment_id"], "ID SMOTE": smote["experiment_id"],
                **{f"Δ {etiqueta}": smote[k] - base[k] for etiqueta, k in columnas.items()},
            })
    if len({r["protocolo_sha256"] for r in escenarios}) != 1:
        raise ValueError("Las estrategias deben compartir el protocolo de evaluación.")
    return escenarios, pd.DataFrame(deltas)


def comparar_hibridos(escenarios_previos, resultados_hibridos):
    """Reúne las seis variantes y calcula los cambios frente a cada referencia."""
    _, _, escenarios_hibridos = comparar_con_baseline(resultados_hibridos)
    por_id = {r["run_id"]: r for r in escenarios_hibridos}
    columnas = {
        "PR-AUC": "val_pr_auc_mean", "Average Precision": "val_average_precision_mean",
        "Precision": "val_precision_mean", "Recall": "val_recall_mean", "F2": "val_f2_score_mean",
        "MCC": "val_mcc_mean", "Log Loss": "val_log_loss_mean", "FP OOF": "oof_fp", "FN OOF": "oof_fn",
        "Desvío PR-AUC": "val_pr_auc_std", "Gap PR-AUC": "pr_auc_gap",
        "Ajuste (s)": "training_time_mean", "Predicción (s)": "prediction_time_mean",
    }
    escenarios, cambios = [], []
    for registro in resultados_hibridos:
        nombre = registro["algoritmo"]
        previos = [r for r in escenarios_previos if r["algoritmo"].rsplit(" · ", 1)[0] == nombre]
        if (len(previos) != 5 or registro["balanceo"] != "smote_rus"
                or registro["referencia"]["run_id"] not in {r["run_id"] for r in previos}):
            raise ValueError(f"Las variantes históricas de {nombre} no son comparables.")
        hibrido = por_id[registro["run_id"]] | {"algoritmo": f"{nombre} · SMOTE 0.05 + RUS 1.00"}
        escenarios.extend([*previos, hibrido])
        for previo in previos:
            cambios.append({
                "Algoritmo": nombre, "Referencia": previo["algoritmo"].rsplit(" · ", 1)[1],
                "ID referencia": previo["experiment_id"], "ID híbrido": hibrido["experiment_id"],
                **{f"Δ {etiqueta}": hibrido[k] - previo[k] for etiqueta, k in columnas.items()},
            })
    if len({r["protocolo_sha256"] for r in escenarios}) != 1:
        raise ValueError("Las seis configuraciones deben compartir el protocolo de evaluación.")
    return escenarios, pd.DataFrame(cambios)


def resumir_estrategias(ranking, tamanio_train, n_folds):
    """Compara tamaños de ajuste y selecciona candidatos sin dominancia entre estrategias."""
    tabla = ranking.copy()
    tabla[["Modelo", "Estrategia"]] = tabla["algoritmo"].str.rsplit(" · ", n=1, expand=True)
    for sufijo, original in (("mean", tamanio_train * (n_folds - 1) / n_folds), ("refit", tamanio_train)):
        simple = tabla[f"sampling_legitimas_despues_{sufijo}"] + tabla[f"sampling_fraudes_despues_{sufijo}"]
        hibrido = tabla[f"sampling_paso_2_total_despues_{sufijo}"]
        tabla[f"filas_ajuste_{sufijo}"] = hibrido.fillna(simple).fillna(original)
    kpis = ["val_pr_auc_mean", "val_average_precision_mean", "val_precision_mean", "val_recall_mean",
            "val_f2_score_mean", "val_mcc_mean", "val_log_loss_mean", "val_pr_auc_std", "pr_auc_gap",
            "oof_fp", "oof_fn", "filas_ajuste_mean", "filas_ajuste_refit",
            "training_time_mean", "prediction_time_mean"]
    por_tecnica = tabla.groupby("Estrategia")[kpis].mean().sort_values("val_pr_auc_mean", ascending=False)
    mejores_pr = tabla.drop_duplicates("Estrategia")
    mejores_f2 = tabla.loc[tabla.groupby("Estrategia")["val_f2_score_mean"].idxmax()]
    mejores = pd.concat([mejores_pr, mejores_f2]).drop_duplicates("experiment_id")
    columnas = ["val_pr_auc_mean", "val_f2_score_mean", "training_time_mean"]
    puntos = mejores[columnas].to_numpy() * [1, 1, -1]
    dominados = ((puntos[:, None] >= puntos[None, :]).all(axis=2)
                 & (puntos[:, None] > puntos[None, :]).any(axis=2)).any(axis=0)
    candidatos = mejores.loc[~dominados, ["experiment_id", "algoritmo", *columnas, "pr_auc_gap",
                                          "val_pr_auc_std", "prediction_time_mean", "filas_ajuste_refit"]]
    por_algoritmo = tabla[["Modelo", "Estrategia", "experiment_id", *kpis]].set_index(["Modelo", "Estrategia"])
    return por_algoritmo, por_tecnica, candidatos
