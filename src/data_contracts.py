"""Verificación de entorno y contratos de entrada/salida entre notebooks."""

import json
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    ALL_COLUMNS,
    ALL_FEATURES,
    CLEAN_PARQUET,
    FOLDS_PARQUET,
    N_SPLITS,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    RAW_DATA_PATH,
    SCHEMA_METADATA_PATH,
    TARGET_COL,
    TEST_PARQUET,
    TEST_SIZE,
    TRAIN_PARQUET,
)
from src.setup_mlflow import huella_indices, json_canonico, sha_archivo


def verificar_entorno(strict_venv: bool = True) -> Path:
    """Valida la raíz del proyecto, el kernel .venv y configura opciones visuales."""
    raiz = next(
        (b for b in [Path.cwd(), *Path.cwd().parents] if (b / "src").is_dir() and (b / "dataset").is_dir()),
        PROJECT_ROOT,
    )
    if str(raiz) not in sys.path:
        sys.path.insert(0, str(raiz))
    venv_esperado = (raiz / ".venv").resolve()
    if strict_venv and venv_esperado.exists():
        assert Path(sys.prefix).resolve() == venv_esperado, (
            f"Seleccioná el kernel .venv ({venv_esperado}); actual: {sys.prefix}"
        )
    assert RAW_DATA_PATH.is_file(), f"No se encontró el dataset crudo en {RAW_DATA_PATH}"

    pd.set_option("display.max_columns", 50)
    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", lambda v: f"{v:,.4f}".replace(",", "X").replace(".", ",").replace("X", "."))
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 115, "axes.spines.top": False, "axes.spines.right": False})
    return raiz


def formatear_numero(valor: float, decimales: int = 2) -> str:
    """Formatea un número en notación en español (coma decimal y punto de miles)."""
    if pd.isna(valor):
        return "NaN"
    return f"{valor:,.{decimales}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def guardar_artefactos_split(
    clean_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    raw_path: Path = RAW_DATA_PATH,
) -> dict[str, Any]:
    """Persiste los datasets procesados en Parquet y registra el manifiesto SHA-256."""
    assert list(clean_df.columns) == ALL_COLUMNS
    assert list(train_df.columns) == ALL_COLUMNS
    assert list(test_df.columns) == ALL_COLUMNS
    assert set(train_df.index).isdisjoint(test_df.index), "Solapamiento de índices entre train y test."
    assert len(train_df) + len(test_df) == len(clean_df), "Train y test no particionan clean_df."
    assert int(clean_df.duplicated().sum()) == 0, "clean_df contiene filas duplicadas."
    assert pd.merge(train_df[ALL_FEATURES], test_df[ALL_FEATURES], how="inner").empty, "Fuga exacta entre train y test."

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(CLEAN_PARQUET, index=True)
    train_df.to_parquet(TRAIN_PARQUET, index=True)
    test_df.to_parquet(TEST_PARQUET, index=True)
    folds_df.to_parquet(FOLDS_PARQUET, index=False)

    huellas_folds = [
        {
            "fold": int(f),
            "train": huella_indices(train_df.index[folds_df["fold"].to_numpy() != f]),
            "validacion": huella_indices(train_df.index[folds_df["fold"].to_numpy() == f]),
            "n_train": int((folds_df["fold"] != f).sum()),
            "n_val": int((folds_df["fold"] == f).sum()),
            "fraudes_val": int(train_df.loc[folds_df["fold"].to_numpy() == f, TARGET_COL].sum()),
        }
        for f in range(1, N_SPLITS + 1)
    ]

    metadata = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "n_splits": N_SPLITS,
        "target": TARGET_COL,
        "predictoras": ALL_FEATURES,
        "tipos_predictoras": train_df[ALL_FEATURES].dtypes.astype(str).to_dict(),
        "raw_csv_sha256": sha_archivo(raw_path),
        "clean_parquet_sha256": sha_archivo(CLEAN_PARQUET),
        "train_parquet_sha256": sha_archivo(TRAIN_PARQUET),
        "test_parquet_sha256": sha_archivo(TEST_PARQUET),
        "folds_parquet_sha256": sha_archivo(FOLDS_PARQUET),
        "train_indices_sha256": huella_indices(train_df.index),
        "test_indices_sha256": huella_indices(test_df.index),
        "filas_clean": int(len(clean_df)),
        "filas_train": int(len(train_df)),
        "filas_test": int(len(test_df)),
        "fraudes_clean": int(clean_df[TARGET_COL].sum()),
        "fraudes_train": int(train_df[TARGET_COL].sum()),
        "fraudes_test": int(test_df[TARGET_COL].sum()),
        "folds": huellas_folds,
    }
    SCHEMA_METADATA_PATH.write_text(json_canonico(metadata) + "\n", encoding="utf-8")
    return metadata


def _validar_integridad_df(df: pd.DataFrame, nombre: str) -> None:
    assert list(df.columns) == ALL_COLUMNS, f"Esquema inesperado en {nombre}."
    assert int(df.isna().sum().sum()) == 0, f"Nulos detectados en {nombre}."
    assert np.isfinite(df.to_numpy()).all(), f"Valores no finitos en {nombre}."
    assert int(df.duplicated().sum()) == 0, f"Duplicados detectados en {nombre}."
    assert set(df[TARGET_COL].unique()) == {0, 1}, f"Valores inesperados en {TARGET_COL} ({nombre})."


def cargar_train_contrato() -> tuple[pd.DataFrame, pd.Series, list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Carga train.parquet y folds.parquet verificando SHA-256 y contratos anti-fuga."""
    for ruta in (TRAIN_PARQUET, FOLDS_PARQUET, SCHEMA_METADATA_PATH):
        assert ruta.is_file(), f"Falta artefacto requerido: {ruta}. Ejecutá 02_Preparacion_y_Split.ipynb."

    metadata = json.loads(SCHEMA_METADATA_PATH.read_text(encoding="utf-8"))
    assert sha_archivo(TRAIN_PARQUET) == metadata["train_parquet_sha256"], "SHA-256 inválido en train.parquet."
    assert sha_archivo(FOLDS_PARQUET) == metadata["folds_parquet_sha256"], "SHA-256 inválido en folds.parquet."

    train_df = pd.read_parquet(TRAIN_PARQUET)
    folds_df = pd.read_parquet(FOLDS_PARQUET)
    _validar_integridad_df(train_df, "train")

    assert len(train_df) == metadata["filas_train"], "Cantidad de filas inconsistente en train.parquet."
    assert huella_indices(train_df.index) == metadata["train_indices_sha256"], "Índices alterados en train."
    assert len(folds_df) == len(train_df), "folds.parquet no coincide en largo con train."
    assert np.array_equal(folds_df["orig_index"].to_numpy(), train_df.index.to_numpy()), "Desalineación folds vs train."

    fold_vals = folds_df["fold"].to_numpy()
    folds = [
        (np.flatnonzero(fold_vals != f), np.flatnonzero(fold_vals == f))
        for f in range(1, metadata["n_splits"] + 1)
    ]
    for f_meta, (tr_idx, val_idx) in zip(metadata["folds"], folds, strict=True):
        assert huella_indices(train_df.index[tr_idx]) == f_meta["train"], f"Huella train alterada en fold {f_meta['fold']}."
        assert huella_indices(train_df.index[val_idx]) == f_meta["validacion"], f"Huella val alterada en fold {f_meta['fold']}."

    X_train = train_df[ALL_FEATURES].copy()
    y_train = train_df[TARGET_COL].astype("int64").copy()
    return X_train, y_train, folds, metadata


def cargar_test_contrato() -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Carga test.parquet verificando SHA-256 y disyunción total respecto a train."""
    for ruta in (TEST_PARQUET, TRAIN_PARQUET, SCHEMA_METADATA_PATH):
        assert ruta.is_file(), f"Falta artefacto requerido: {ruta}. Ejecutá 02_Preparacion_y_Split.ipynb."

    metadata = json.loads(SCHEMA_METADATA_PATH.read_text(encoding="utf-8"))
    assert sha_archivo(TEST_PARQUET) == metadata["test_parquet_sha256"], "SHA-256 inválido en test.parquet."

    test_df = pd.read_parquet(TEST_PARQUET)
    train_idx = pd.read_parquet(TRAIN_PARQUET, columns=[]).index
    _validar_integridad_df(test_df, "test")

    assert len(test_df) == metadata["filas_test"], "Cantidad de filas inconsistente en test.parquet."
    assert huella_indices(test_df.index) == metadata["test_indices_sha256"], "Índices alterados en test."
    assert set(test_df.index).isdisjoint(train_idx), "Fuga de índices entre train y test."

    X_test = test_df[ALL_FEATURES].copy()
    y_test = test_df[TARGET_COL].astype("int64").copy()
    return X_test, y_test, metadata
