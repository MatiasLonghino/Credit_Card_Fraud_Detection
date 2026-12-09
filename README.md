# Credit Card Fraud Detection — Detección de Fraude en Tarjetas de Crédito

## Segundo Parcial — Introducción al Análisis de Datos

### Datos institucionales

- **Universidad:** Universidad Tecnológica Nacional — Facultad Regional Tucumán (UTN-FRT).
- **Carrera:** Ingeniería en Sistemas de Información.
- **Asignatura:** Introducción al Análisis de Datos.
- **Integrantes:**
  - Longhino, Matías.
  - Montilla, Tomas.

## 1. Descripción del proyecto

El proyecto desarrolla un flujo completo y reproducible de análisis exploratorio, preparación sin fuga de datos (*data leakage*), aprendizaje no supervisado, comparación de estrategias frente al desbalance extremo de clases, control de *overfitting*, evaluación estadística en prueba y diseño de políticas operativas para la detección bancaria de fraude con tarjetas de crédito.

El objetivo principal es estudiar y comparar técnicas de aprendizaje no supervisado y supervisado para identificar operaciones fraudulentas en un contexto de desbalance extremo de clases. En función de ello, se plantea la pregunta central del trabajo:

> **¿Cuál es el mejor algoritmo —junto con el esquema de tratamiento del desbalanceo, selección de variables y umbral de decisión— para detectar fraudes en transacciones con tarjetas de crédito maximizando la capacidad de generalización y el control de falsas alarmas?**

Para responderla, se integran contratos intermedios en Parquet validados por SHA-256, auditoría por *fold* dentro de `imblearn.pipeline.Pipeline`, barridos desde distribuciones naturales hasta **Micro-SMOTE** (`0,005–0,025`) y sobremuestreo clásico (`0,50–1,00`), optimización regularizada de `XGBClassifier` con diagnóstico de *Early Stopping*, intervalos de confianza por **Bootstrap estratificado (`n = 2.000`, IC 95 %)**, análisis forense de errores por importe y un experimento controlado **Con vs. Sin Outliers**.

## 2. Dataset utilizado

Se trabaja con el dataset público de Kaggle *Credit Card Fraud Detection* (`mlg-ulb/creditcardfraud`, archivo `creditcard.csv`), que reúne transacciones realizadas con tarjetas de crédito durante un período de ~48 horas (`Time` entre `0` y `172.792 s`).

| Aspecto | Detalle en `creditcard.csv` |
|---|---|
| Fuente pública | [Kaggle · `mlg-ulb/creditcardfraud`](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| Registros y columnas | `284.807` transacciones y `31` columnas |
| Desbalance de `Class` | `492` fraudes (`0,1727 %`) frente a `284.315` operaciones legítimas (`99,8273 %`) |
| Variables predictoras | `V1–V28` (componentes principales anonimizadas), `Time` (segundos) y `Amount` (importe de la transacción) |
| Variable objetivo | `Class` (`1 = fraude`, `0 = legítima`) |

## 3. Organización del proyecto

| Ruta | Contenido |
|---|---|
| `notebook/` | Flujo secuencial de 5 notebooks autocontenidos (`01_EDA.ipynb` → `05_Tuning_Test_y_Outliers.ipynb`). |
| `src/` | Módulos reutilizables sin fuga de datos (`config.py`, `setup_mlflow.py`, `data_contracts.py`, `auditoria_resampling.py`, `evaluacion.py`, `pipelines.py`). |
| `dataset/raw/` | CSV crudo original (ignorado por Git). |
| `dataset/processed/` | Contratos `.parquet` intermedios y `schema_metadata.json` validados por SHA-256 (ignorados por Git). |
| `reports/` | Tablas CSV, candidatos JSON (`paso4_candidatos.json`) y gráficos exportados por etapa (`reports/figures/`). |
| `.env.example` | Plantilla opcional de variables de entorno para activar tracking remoto en DagsHub. |
| `requirements.txt` | Dependencias fijadas para reproducibilidad en Python `3.12`. |
| `mlflow.db` / `mlartifacts/` | Base SQLite y artefactos locales generados automáticamente cuando no hay credenciales DagsHub (ignorados por Git). |

## 4. Flujo secuencial del análisis (5 notebooks)

1. **[01_EDA.ipynb](notebook/01_EDA.ipynb) — Análisis Exploratorio:** Inspección integral de calidad de datos, distribución de importes y horarios, concentración de valores extremos en los fraudes y relaciones entre variables.
2. **[02_Preparacion_y_Split.ipynb](notebook/02_Preparacion_y_Split.ipynb) — Preparación y Partición:** Limpieza de duplicados previa a la división, separación estratificada `80/20`, generación de *folds* canónicos y persistencia de contratos intermedios sin fuga de datos.
3. **[03_Clustering.ipynb](notebook/03_Clustering.ipynb) — Aprendizaje No Supervisado:** Estudio de separabilidad geométrica y por densidad (`K-Means`, `K-Medoids` y `DBSCAN`) sobre el conjunto de entrenamiento con visualización 2D contrastando operaciones legítimas y fraudes reales.
4. **[04_Benchmark_Balanceo_y_Parsimonia.ipynb](notebook/04_Benchmark_Balanceo_y_Parsimonia.ipynb) — Benchmark, Balanceo y Parsimonia:** Comparación controlada de familias de clasificación, estrategias frente al desbalanceo (desde distribución natural y **Micro-SMOTE** hasta técnicas clásicas), calibración de probabilidades y control de sobreajuste.
5. **[05_Tuning_Test_y_Outliers.ipynb](notebook/05_Tuning_Test_y_Outliers.ipynb) — Tuning, Validación Final y Outliers:** Optimización regularizada de hiperparámetros, calibración de umbrales operativos, evaluación estadística única en prueba (*Bootstrap*, matriz bancaria y análisis de errores) y ablación controlada sobre valores atípicos.

## 5. Reproducibilidad e instalación

### 5.1 Requisitos previos y entorno virtual

Se requiere **Python 3.12** para compatibilidad binaria con `mlflow`, `xgboost`, `imbalanced-learn`, `kmedoids` y `pyarrow`.

> **Nota para macOS (Apple Silicon):** `xgboost` requiere el runtime OpenMP:
> ```bash
> brew install libomp
> ```

**macOS / Linux / Git Bash:**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### 5.2 Descarga del dataset

Descargá y ubicá el archivo en `dataset/raw/creditcard.csv`:

```bash
mkdir -p dataset/raw && \
curl -fL -o dataset/raw/creditcardfraud.zip \
  https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud && \
unzip -o dataset/raw/creditcardfraud.zip -d dataset/raw && \
rm dataset/raw/creditcardfraud.zip
```

### 5.3 Ejecución secuencial completa por CLI

Con el entorno activado (`.venv`), inicializá MLflow y ejecutá los 5 notebooks en orden:

```bash
python -m src.setup_mlflow
for nb in 01_EDA 02_Preparacion_y_Split 03_Clustering 04_Benchmark_Balanceo_y_Parsimonia 05_Tuning_Test_y_Outliers; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 "notebook/${nb}.ipynb"
done
```

> **Tiempos de referencia observados (Apple Silicon, Python 3.12):** `01_EDA` (~45 s), `02_Preparacion_y_Split` (~6,4 s), `03_Clustering` (~80 s), `04_Benchmark_Balanceo_y_Parsimonia` (~26,5 min) y `05_Tuning_Test_y_Outliers` (~16,2 min). Cada etapa pesada corre por debajo del tope de 30 minutos.

## 6. Seguimiento experimental con MLflow y DagsHub

El módulo [src/setup_mlflow.py](src/setup_mlflow.py) resuelve automáticamente el backend de registro sin modificar código ni notebooks:

[Consultar experimentos remotos en MLflow / DagsHub](https://dagshub.com/matiasgastonlonghino/Credit_Card_Fraud_Detection.mlflow)

- **Modo 1 — Tracking remoto en DagsHub (cuando hay credenciales configuradas):**
  1. Copiá `.env.example` a `.env` (ignorado por Git):
     ```bash
     cp .env.example .env
     ```
  2. Completá `MLFLOW_TRACKING_USERNAME` y `MLFLOW_TRACKING_PASSWORD` (token de DagsHub) en `.env` o exportalos en tu shell junto a `MLFLOW_TRACKING_URI=https://dagshub.com/matiasgastonlonghino/Credit_Card_Fraud_Detection.mlflow`.
  3. Al ejecutar `python -m src.setup_mlflow` o cualquiera de los notebooks `03`, `04` y `05`, el registro se sincronizará directamente contra DagsHub.

- **Modo 2 — *Fallback* automático a MLflow local (sin variables de entorno):**
  - Si no existe `.env` o las credenciales están vacías, `configurar_mlflow()` cambia automáticamente a la base local **`sqlite:///mlflow.db`** con artefactos en `mlartifacts/` y garantiza los 3 experimentos (`01_Clustering`, `02_Clasificacion_Benchmarks`, `03_Tuning_Test_y_Outliers`).
  - Para inspeccionar los resultados localmente en navegador:
    ```bash
    mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
    ```

## 7. Resultados comparativos y recomendación operativa para un banco

### 7.1 Evaluación única sobre `test.parquet` intacto (`56.746` transacciones · `95` fraudes)

| Configuración finalista | Variables | Test AP (AUPRC) | IC 95 % AP (Bootstrap) | ROC-AUC | $\tau^*_{\text{F2}}$ | F2 ($\tau^*_{\text{F2}}$) | Recall / Precision ($\tau^*_{\text{F2}}$) | TP / FP / FN | Recupero $ (%) |
|---|---:|---:|:---:|---:|---:|---:|:---:|:---:|---:|
| **`XGBClassifier_none_30D`** | `30` | **`0,8280`** | **`[0,7543, 0,8966]`** | `0,9767` | `0,125` | **`0,8030`** | `78,9 % / 86,2 %` | `75 / 12 / 20` | **`74,32 %` (`USD 10.974,75`)** |
| `XGBClassifier_smote_0.50_30D` | `30` | `0,8160` | `[0,7398, 0,8841]` | `0,9688` | `0,845` | `0,7952` | `76,8 % / 92,4 %` | `73 / 6 / 22` | `60,36 %` (`USD 8.912,65`) |
| `XGBClassifier_smote_0.005_30D` | `30` | `0,8141` | `[0,7404, 0,8814]` | **`0,9795`** | `0,340` | `0,7759` | `75,8 % / 85,7 %` | `72 / 12 / 23` | `72,69 %` (`USD 10.733,82`) |
| `XGBClassifier_smote_0.100_30D` | `30` | `0,8141` | `[0,7374, 0,8842]` | `0,9784` | `0,760` | `0,7969` | `76,8 % / 93,6 %` | `73 / 5 / 22` | `60,40 %` (`USD 8.919,38`) |
| `RandomForestClassifier_smote_0.010_30D` | `30` | `0,8007` | `[0,7239, 0,8710]` | `0,9761` | `0,390` | `0,7883` | `76,8 % / 88,0 %` | `73 / 10 / 22` | `74,32 %` (`USD 10.973,75`) |
| `KNeighborsClassifier_none_Top10` | `10` | `0,7980` | `[0,7186, 0,8703]` | `0,9103` | `0,205` | `0,7900` | `76,8 % / 89,0 %` | `73 / 9 / 22` | `74,32 %` (`USD 10.973,75`) |
| `BaggingClassifier_none_30D` | `30` | `0,7844` | `[0,7016, 0,8616]` | `0,9690` | `0,275` | `0,7792` | `75,8 % / 87,8 %` | `72 / 10 / 23` | `74,19 %` (`USD 10.954,71`) |
| `LogisticRegression_smote_0.005_L2_C1.0` | `30` | `0,6936` | `[0,5883, 0,7920]` | `0,9605` | `0,190` | `0,7799` | `76,8 % / 83,0 %` | `73 / 15 / 22` | `74,20 %` (`USD 10.956,93`) |

- **Impacto controlado de remover *outliers* (`V17, V14, V12, V10` en entrenamiento):** filtrar `3,0×IQR` elimina el `86,5 %` de los fraudes de Train y desploma el `Test AP` de `XGBClassifier_none_30D` desde **`0,8280`** hasta **`0,0625`** (`10 / 139 / 85`); filtrar `1,5×IQR` suprime el `92,9 %` de los fraudes y reduce el `Test AP` a **`0,0438`**.

### 7.2 Propuesta operativa bancaria

- **Algoritmo propuesto:** **`XGBClassifier_none_30D` regularizado** (`n_estimators=600`, `learning_rate=0,0215`, `max_depth=3`, `min_child_weight=2,04`, `gamma=0,417`, `reg_alpha=0,105`, `reg_lambda=1,787`, `subsample=0,594`, `colsample_bytree=0,844`), alimentado con `RobustScaler` solo en `['Time', 'Amount']` y sin remuestreo artificial para mantener probabilidades calibradas (`XGBClassifier_smote_0.005_30D` queda como alternativa competitiva si se prioriza menor brecha CV y `ROC-AUC = 0,9795`).
- **Política de decisión recomendada en dos bandas (calibradas en OOF):**
  1. **Banda primaria (`TH-02 · τ*F2 = 0,1250`) — Bloqueo / Alerta inmediata:** detiene **`75` de `95` fraudes (`78,95 %` Recall, `100 %` en el tramo `$10–$100`)** con **`86,21 %` de Precision**, apenas **`0,21` falsas alertas por cada `1.000` transacciones legítimas** (`12` sobre `56.651`) y recupero del **`74,32 %` (`USD 10.974,75`)**.
  2. **Banda secundaria (`TH-05 · τ = 0,0629`) — *Step-Up* (`OTP` / `3DS`):** alcanza **`80,00 %` de Recall** (`76 / 95`) manteniendo solo **`0,44` alertas cada `1.000` operaciones legítimas**. Forzar umbrales extremos (`0,0026`) eleva la fricción a `13,08` alertas cada `1.000` legítimas (`ΔFP/ΔTP = 61,5`).

