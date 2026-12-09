# Credit_Card_Fraud_Detection

Detección de fraude en transacciones con tarjetas de crédito (`mlg-ulb/creditcardfraud`), integrando análisis exploratorio profundo, preparación sin *data leakage* mediante contratos intermedios en Parquet, clustering no supervisado, evaluación de estrategias de desbalanceo con auditoría por *fold*, parsimonia comparativa enfocada en **maximizar desempeño sin *overfitting*** y tracking local verificable en **MLflow**.

## Requisitos previos e instalación

Se recomienda **Python 3.12** para garantizar compatibilidad binaria de `mlflow`, `xgboost`, `imbalanced-learn`, `kmedoids` y `pyarrow`.

> **Nota para macOS (Apple Silicon):** `xgboost` requiere el runtime OpenMP:
> ```bash
> brew install libomp
> ```

### macOS / Linux / Git Bash

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

## Descarga del dataset

Ubicá `creditcard.csv` en `dataset/raw/creditcard.csv`:

```bash
mkdir -p dataset/raw && \
curl -fL -o dataset/raw/creditcardfraud.zip \
  https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud && \
unzip -o dataset/raw/creditcardfraud.zip -d dataset/raw && \
rm dataset/raw/creditcardfraud.zip
```

## Tracking local con MLflow

1. Inicializar la base SQLite local y los 3 experimentos (`01_Clustering`, `02_Clasificacion_Benchmarks`, `03_Tuning_Test_y_Outliers`):

```bash
python -m src.setup_mlflow
```

2. Levantar la interfaz web de MLflow:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Flujo secuencial en 5 notebooks (`notebook/`)

Cada etapa vive en su propio notebook con contratos de entrada/salida validados por SHA-256 e integridad de índices:

1. **[01_EDA.ipynb](notebook/01_EDA.ipynb):** Auditoría completa de calidad, duplicados por clase y conflictos de etiqueta, análisis univariado (`Time`, `Amount`, `V1–V28`), análisis bivariado frente a `Class` (evidencia de concentración de *outliers* en fraudes, tasas por intervalo de importe y horario) y relaciones multivariadas (Pearson vs. Spearman y Mutual Information diagnóstico).
2. **[02_Preparacion_y_Split.ipynb](notebook/02_Preparacion_y_Split.ipynb):** Flujo en 3 pasos (*diagnosticar → limpiar y dividir → verificar y guardar*). Deduplicación exacta previa al split (`284.807` → `283.726` registros únicos), partición estratificada `80/20` (`random_state=42`), definición canónica de `StratifiedKFold(5)` y guardado en `dataset/processed/` (`clean.parquet`, `train.parquet`, `test.parquet`, `folds.parquet` y `schema_metadata.json`).
3. **[03_Clustering.ipynb](notebook/03_Clustering.ipynb):** Análisis no supervisado exclusivamente sobre `train.parquet` comparando `K-Means`, `K-Medoids` (`FasterPAM`, Manhattan vs. Euclídea) y `DBSCAN` (*k-distance* y captura de fraudes en ruido `-1`) en `30D`, `PCA 10D` y `Top-8`, con proyecciones `PCA 2D` y `t-SNE 2D` superponiendo transacciones legítimas reales y fraudes reales, más registro en MLflow (`01_Clustering`).
4. **[04_Benchmark_Balanceo_y_Parsimonia.ipynb](notebook/04_Benchmark_Balanceo_y_Parsimonia.ipynb):** Diseño en 2 etapas dentro de `imblearn.pipeline.Pipeline` con auditoría por *fold*:
   - **Etapa A (`30D`):** 7 modelos supervisados (`LogisticRegression`, `KNeighborsClassifier`, `BaggingClassifier`, `RandomForestClassifier`, `AdaBoostClassifier`, `GradientBoostingClassifier`, `XGBClassifier`) × 7 estrategias (`none`, `class_weight`/`scale_pos_weight`, `RUS 0.10`, `RUS 1.00`, `SMOTE 0.50`, `SMOTE 1.00`, `SMOTE 0.05 + RUS 1.00`), diagnóstico OOF (calibración, `Brier`, `Log Loss`, `PR-AUC`, `AP`, `F1`, `F2`, `MCC`, matrices de confusión y puntos operativos).
   - **Etapa B:** Parsimonia comparativa (`Top15`/`Top10`/`Top5` y grilla `L1 Lasso`), control explícito de *overfitting* (brechas `Train − Validación` y curvas de aprendizaje), prueba de *feature engineering* con `K-Means` y contraste 2D entre agrupamiento no supervisado y clasificación supervisada (`02_Clasificacion_Benchmarks`).
5. **[05_Tuning_Test_y_Outliers.ipynb](notebook/05_Tuning_Test_y_Outliers.ipynb):** Optimización de hiperparámetros con control de regularización, calibración y ajuste de umbrales OOF ($\tau^*_{\text{F2}}$ prioritario para detección y $\tau^*_{\text{F1}}$ equilibrado), evaluación única sobre `test.parquet` intacto con impacto económico en `Amount`, y experimento controlado **Con vs. Sin Outliers** (`3,0×IQR` y `1,5×IQR` en `X_train` sobre el mismo `X_test` intacto), registrando el modelo ganador en `03_Tuning_Test_y_Outliers`.

## Reproducibilidad completa por CLI

```bash
python -m src.setup_mlflow
for nb in 01_EDA 02_Preparacion_y_Split 03_Clustering 04_Benchmark_Balanceo_y_Parsimonia 05_Tuning_Test_y_Outliers; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 "notebook/${nb}.ipynb"
done
```

## Estructura del proyecto

- `dataset/raw/creditcard.csv`: dataset original (ignorado por Git).
- `dataset/processed/`: artefactos `.parquet` intermedios y `schema_metadata.json` generados por `02_Preparacion_y_Split.ipynb` (ignorados por Git).
- `notebook/`: los 5 notebooks secuenciales del flujo.
- `src/`: módulos reutilizables (`config.py`, `setup_mlflow.py`, `data_contracts.py`, `auditoria_resampling.py`, `evaluacion.py`, `pipelines.py`).
- `reports/`: tablas CSV, candidatos JSON y gráficos exportados por etapa (`reports/figures/`).
