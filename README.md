# Credit_Card_Fraud_Detection

## Estructura del proyecto

- `dataset/` almacena localmente los datos originales en `raw/` y los procesados en `processed/`.
- `notebook/` contiene `01_EDA.ipynb`, `02_Classification.ipynb`, `03_XGBoost_Optimization.ipynb` y `04_Economic_Impact_Analysis.ipynb`.
- `scripts/` reúne los módulos reutilizables de experimentación, análisis, visualización y registro en MLflow.

Los notebooks localizan la raíz del proyecto y cargan sus funciones desde `scripts/`. Pueden iniciarse desde la raíz o desde `notebook/`. Los datos y el archivo `.env` conservan sus ubicaciones relativas a la raíz.

Los módulos históricos conservan sus nombres y contenido para que las huellas de código y la deserialización de modelos sigan siendo compatibles con los artefactos de MLflow.

