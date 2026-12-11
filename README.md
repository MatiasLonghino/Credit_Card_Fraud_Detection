# Credit Card Fraud Detection

**Universidad Tecnológica Nacional — Facultad Regional Tucumán (UTN-FRT)**

Ingeniería en Sistemas de Información · Introducción al Análisis de Datos · Segundo Parcial

**Integrantes** · Longhino, Matías y Montilla, Tomas

## 1. Descripción del proyecto

El proyecto estudia la detección de fraude en tarjetas de crédito con una prevalencia de apenas **0,173 %**. La pregunta central es qué combinación de modelo, preprocesamiento y umbral permite detectar fraudes en transacciones reservadas con un volumen manejable de falsas alertas. En un flujo bancario, cada alerta implica revisión y cada fraude omitido deja un importe expuesto.

El trabajo abarca la auditoría del dataset, una comparación de 48 experimentos de clasificación, la optimización dirigida de XGBoost, el congelamiento de umbrales, la evaluación final en Test y el análisis económico del punto operativo principal.

## 2. Dataset

| Característica | Descripción |
| --- | --- |
| Fuente | [Credit Card Fraud Detection, ULB y Worldline · Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| Tamaño original | 284.807 transacciones y 31 columnas, con 30 predictoras y una etiqueta |
| Operaciones legítimas | 284.315 (99,827 %) |
| Operaciones fraudulentas | 492 (0,173 %) |
| `V1`–`V28` | Componentes anonimizados mediante PCA |
| `Time` | Segundos transcurridos desde la primera transacción del dataset |
| `Amount` | Importe original de la transacción. La documentación consultada no especifica la moneda |
| `Class` | Variable objetivo. 0 indica operación legítima y 1 indica fraude |

La auditoría registró 1.081 copias completas posteriores a la primera y conservó todas las filas. La división estratificada 80/20 con semilla 42 produjo **227.845 observaciones de Train (394 fraudes)** y **56.962 de Test (98 fraudes)**. El escalado y el remuestreo se ajustaron exclusivamente con datos de entrenamiento. Validación y Test conservaron su distribución natural. El análisis económico lee `Amount` en su escala original.

## 3. Organización del proyecto

```text
.
├── dataset/                     # Datos locales
│   ├── raw/                     # creditcard.csv
│   └── processed/               # Archivos procesados locales, cuando corresponda
├── notebook/
│   ├── 01_EDA.ipynb
│   ├── 02_Classification.ipynb
│   ├── 03_XGBoost_Optimization.ipynb
│   └── 04_Economic_Impact_Analysis.ipynb
├── scripts/
├── presentacion_credit_card_fraud.html
├── .gitignore
├── .gitattributes
└── README.md
```

| Ruta | Función |
| --- | --- |
| `dataset/raw/`, `dataset/processed/` | Almacenamiento local excluido por [.gitignore](.gitignore). Los notebooks leen el CSV original desde `raw/` |
| [`notebook/`](notebook/) | Cuadernos versionados con código, tablas, gráficos y resultados históricos |
| [`scripts/`](scripts/) | Módulos reutilizables de experimentación y registro |
| [Presentación HTML](presentacion_credit_card_fraud.html) | Material de presentación del proyecto |
| [`.gitignore`](.gitignore), [`.gitattributes`](.gitattributes) | Exclusiones de datos, credenciales, modelos y archivos temporales, y normalización de archivos de texto |
| [`README.md`](README.md) | Metodología, resultados y guía de reproducción |

Los módulos se organizan en experimentación y métricas ([`experimentos.py`](scripts/experimentos.py)), escalado y balanceo ([`escalado_audit.py`](scripts/escalado_audit.py), [`remuestreo.py`](scripts/remuestreo.py), [`smote_audit.py`](scripts/smote_audit.py)), diagnóstico ([`diagnostico_balanceo.py`](scripts/diagnostico_balanceo.py), [`overfitting_xgboost.py`](scripts/overfitting_xgboost.py)), optimización ([`optuna_xgboost.py`](scripts/optuna_xgboost.py), [`early_stopping_xgboost.py`](scripts/early_stopping_xgboost.py), [`regularizacion_xgboost.py`](scripts/regularizacion_xgboost.py), [`threshold_xgboost.py`](scripts/threshold_xgboost.py)), evaluación y visualización ([`evaluacion_final_xgboost.py`](scripts/evaluacion_final_xgboost.py), [`evaluacion_final_informe.py`](scripts/evaluacion_final_informe.py), [`impacto_economico.py`](scripts/impacto_economico.py)) y registro ([`registro_mlflow.py`](scripts/registro_mlflow.py), [`optuna_registro.py`](scripts/optuna_registro.py), [`evaluacion_final_registro.py`](scripts/evaluacion_final_registro.py)).

## 4. Flujo de análisis

### 4.1. [Análisis exploratorio](notebook/01_EDA.ipynb)

Lee el CSV original, revisa tipos y cardinalidades, comprueba dominios y registra los duplicados. El notebook observó **0 filas con valores faltantes o infinitos** y mostró la frecuencia de la clase minoritaria en escalas lineal y logarítmica. Las salidas guardadas se centran en calidad y desbalance. El análisis bivariado, multivariado y de correlaciones queda fuera de ese cuaderno.

### 4.2. [Experimentos de clasificación](notebook/02_Classification.ipynb)

Compara KNN, regresión logística y árbol de decisión, junto con Bagging, Random Forest, AdaBoost, Gradient Boosting y XGBoost. Usa cinco folds estratificados de Train y pipelines de `imbalanced-learn`. El escalado robusto inicial se aplica a `Time` y `Amount`. Cada estrategia de remuestreo actúa dentro del fold. Las predicciones fuera de fold (OOF) se reúnen para analizar discriminación, errores y carga de revisión. Las brechas Train–validación y las curvas de aprendizaje apoyan el diagnóstico del ajuste.

### 4.3. [Optimización de XGBoost](notebook/03_XGBoost_Optimization.ipynb)

Parte de XGBoost Baseline y de una referencia con SMOTE. Evalúa el escalado completo, la proporción de SMOTE y el número de vecinos. Sigue con Optuna, diagnóstico de sobreajuste, Early Stopping y regularización estructural. Elige cinco puntos operativos a partir de OOF y fija **TH-02** como principal al maximizar F2. Finalmente, recupera el pipeline de Trial_035 ajustado sobre Train completo y aplica los umbrales congelados a Test.

### 4.4. [Impacto económico](notebook/04_Economic_Impact_Analysis.ipynb)

Verifica las predicciones registradas del SET 9 y las cruza por identificador con los importes originales. Calcula la matriz monetaria, la cobertura del fraude por importe y la carga operativa de TH-02. El informe remoto contiene resultados agregados. El ranking individual de fraudes omitidos se consulta al ejecutar la celda local correspondiente.

## 5. Instalación y reproducibilidad

**Windows PowerShell**

```powershell
git clone https://github.com/MatiasLonghino/Credit_Card_Fraud_Detection.git
cd Credit_Card_Fraud_Detection
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux y macOS**

```bash
git clone https://github.com/MatiasLonghino/Credit_Card_Fraud_Detection.git
cd Credit_Card_Fraud_Detection
python3.13 -m venv .venv
source .venv/bin/activate
```

1. Usá el checkout que contiene los cuatro notebooks. Para verificar las identidades históricas, reproducí el entorno registrado de **Python 3.13.7** e instalá estas dependencias dentro del entorno virtual.

   ```bash
   python -m pip install numpy==2.4.2 pandas==3.0.3 scipy==1.18.1 scikit-learn==1.9.1 imbalanced-learn==0.14.2 sklearn-compat==0.1.6 xgboost==3.4.1 matplotlib==3.11.0 mlflow-skinny==3.17.1 python-dotenv==1.2.4 cloudpickle==3.1.2 threadpoolctl==3.7.0 optuna==4.6.0 plotly==6.5.0 seaborn==0.13.2 jupyterlab ipykernel==7.4.0
   ```

2. Descargá el dataset desde Kaggle y guardá el CSV original en `dataset/raw/creditcard.csv`. Las verificaciones históricas dependen de su contenido y del orden original de las filas.
3. Creá un archivo `.env` local en la raíz y completá las siguientes variables con tus credenciales de DagsHub.

   ```dotenv
   MLFLOW_TRACKING_USERNAME=
   MLFLOW_TRACKING_PASSWORD=
   ```

4. Iniciá JupyterLab con `python -m jupyterlab` y abrí los notebooks en orden 01–04. Las rutas se resuelven desde la raíz o desde `notebook/`. Para consultar los resultados existentes, usá las salidas guardadas y los runs enlazados. Los cuadernos de experimentación pueden iniciar ajustes cuando falta la evidencia esperada en el registro.

## 6. Seguimiento con MLflow y DagsHub

El experimento se llama `Credit_Card_Fraud_Detection`. [`registro_mlflow.py`](scripts/registro_mlflow.py) configura el tracking remoto en `https://dagshub.com/matiasgastonlonghino/Credit_Card_Fraud_Detection.mlflow`. Los runs guardan configuraciones efectivas, métricas por fold y agregadas, auditorías, gráficos y artefactos. Optuna, Early Stopping y regularización agrupan sus variantes mediante un run principal y runs hijos. La identidad experimental, las huellas SHA-256 y las verificaciones de recuperación permiten vincular los resultados con los datos, las particiones y el código.

| Evidencia | Registro |
| --- | --- |
| Estudio de optimización | [Optuna](https://dagshub.com/matiasgastonlonghino/Credit_Card_Fraud_Detection.mlflow/#/experiments/0/runs/815240dddaf74713937601362b80f7c9) |
| Modelo seleccionado y pipeline histórico | [Trial_035](https://dagshub.com/matiasgastonlonghino/Credit_Card_Fraud_Detection.mlflow/#/experiments/0/runs/39bacb23212e4af5af5c7ed0494351a3) |
| Umbrales congelados | [SET 8](https://dagshub.com/matiasgastonlonghino/Credit_Card_Fraud_Detection.mlflow/#/experiments/0/runs/bb0766ab16d84a43bba6a2c3368fca0a) |
| Evaluación independiente | [SET 9 · Test](https://dagshub.com/matiasgastonlonghino/Credit_Card_Fraud_Detection.mlflow/#/experiments/0/runs/25a6c0e0c5e645ada55e3f1c49311e57) |
| Impacto económico | [Informe agregado de TH-02](https://dagshub.com/matiasgastonlonghino/Credit_Card_Fraud_Detection.mlflow/#/experiments/0/runs/ad9326b5fa5345b1b2f42d5281a5cee2) |

[Proyecto en DagsHub](https://dagshub.com/matiasgastonlonghino/Credit_Card_Fraud_Detection)

## 7. Resultados experimentales

### 7.1. Baseline

PR-AUC media de validación en los principales experimentos sin remuestreo. [Comparación de clasificación](notebook/02_Classification.ipynb)

| Algoritmo | Experimento | PR-AUC media |
| --- | --- | ---: |
| KNN | EXP-01 | **0,8560** |
| XGBoost | EXP-15 | 0,8478 |
| Random Forest | EXP-09 | 0,8363 |
| Bagging | EXP-07 | 0,8257 |

### 7.2. Tratamiento del desbalance

Resultados representativos de XGBoost en la primera fase, bajo el mismo protocolo de validación. [Comparación de los 48 experimentos](notebook/02_Classification.ipynb)

| Estrategia | PR-AUC media de validación |
| --- | ---: |
| Baseline | 0,8478 |
| Random Undersampling 0,10 | 0,7682 |
| Random Undersampling 1,00 | 0,7292 |
| SMOTE 0,50 | 0,8327 |
| SMOTE 1,00 | 0,8247 |
| SMOTE 0,05 + Random Undersampling 1,00 | 0,7707 |

El aumento de Recall con remuestreo agresivo elevó la carga de falsas alertas. En XGBoost, RUS 1,00 detectó 55 fraudes adicionales y generó 7.956 falsos positivos más que el Baseline en OOF al umbral de 0,50. La segunda fase exploró proporciones de SMOTE más conservadoras.

### 7.3. Selección de XGBoost

KNN lideró la PR-AUC de validación y obtuvo el menor desvío reportado en la comparación con RUS. XGBoost Baseline logró el mayor F2 de esa comparación (**0,8058**) al umbral de 0,50 y lideró las variantes SMOTE 0,50 y 1,00. Su curva de aprendizaje mostró una mejora sostenida al aumentar los datos reales de ajuste. La selección combinó esa evidencia con el compromiso entre detección, alertas y potencial de ajuste. [Diagnóstico y selección de candidatos](notebook/02_Classification.ipynb)

### 7.4. Optimización y decisión final

| Etapa | Configuración o resultado | PR-AUC media de validación |
| --- | --- | ---: |
| Escalado completo, control sin balanceo | EXP-49 | 0,8416 |
| Ajuste de SMOTE y verificación de vecinos | EXP-51, ratio 0,005 y 5 vecinos | 0,851433 |
| Optuna | Trial_035, mejor de 50 trials | **0,857049** |
| Early Stopping | EXP-63, mejor variante de la etapa | 0,853188 |
| Regularización estructural | EXP-67, profundidad 5, mejor variante de la etapa | 0,855334 |

El diagnóstico mostró una brecha de generalización persistente y una mejora de validación al incorporar más datos reales. Early Stopping y la regularización lograron reducir la brecha en algunas variantes, con pérdidas de PR-AUC superiores al margen descriptivo de 0,001. Se conservó Trial_035 con 500 árboles. El ajuste del punto operativo se realizó sobre OOF antes de abrir Test. [Detalle de la optimización](notebook/03_XGBoost_Optimization.ipynb)

## 8. Modelo final

**Trial_035** usa XGBoost con objetivo `binary:logistic`, método `hist`, semilla 42 y `scale_pos_weight=1`. RobustScaler se aplica a las 30 predictoras. SMOTE usa `sampling_strategy=0.005` y `k_neighbors=5` durante el ajuste. El pipeline tiene 500 árboles y Early Stopping desactivado. El umbral principal **TH-02** clasifica como fraude cuando la probabilidad es al menos **`0.16290046274662018`**. [Configuración y pipeline históricos](https://dagshub.com/matiasgastonlonghino/Credit_Card_Fraud_Detection.mlflow/#/experiments/0/runs/39bacb23212e4af5af5c7ed0494351a3)

| Hiperparámetro | Valor | Hiperparámetro | Valor |
| --- | ---: | --- | ---: |
| `max_depth` | 6 | `min_child_weight` | 1.8407484218276102 |
| `gamma` | 0.3168129597008831 | `reg_alpha` | 0.001 |
| `reg_lambda` | 1.1178183602258136 | `subsample` | 0.5077967801834917 |
| `colsample_bytree` | 0.9653039840478496 | `learning_rate` | 0.03082519278153801 |
| `n_estimators` | 500 | | |

### 8.1. Discriminación y calidad probabilística

Train CV y validación CV son medias entre folds. OOF agrega predicciones de validación sobre Train. Train completo mide el ajuste dentro de la muestra. Test mide el rendimiento reservado. PR-AUC usa integración trapezoidal y Average Precision se calcula por separado. [Tablas verificadas del SET 9](notebook/03_XGBoost_Optimization.ipynb)

| Métrica | Train CV | Validación CV | OOF | Train completo | Test |
| --- | ---: | ---: | ---: | ---: | ---: |
| PR-AUC | 0,997467 | 0,857049 | 0,856431 | 0,999059 | **0,871055** |
| Average Precision | 0,997470 | 0,857267 | 0,856475 | 0,999060 | 0,871319 |
| ROC-AUC | 0,999993 | 0,983716 | 0,983103 | 0,999998 | 0,979082 |
| Log Loss | 0,000389 | 0,002569 | 0,002569 | 0,000388 | 0,002400 |
| Brier Score | 0,000061 | 0,000418 | 0,000418 | 0,000060 | 0,000388 |

### 8.2. Clasificación con TH-02

| Métrica | Validación CV | OOF | Train completo | Test |
| --- | ---: | ---: | ---: | ---: |
| Precision | 84,18 % | 83,93 % | 95,39 % | **82,18 %** |
| Recall | 83,50 % | 83,50 % | 99,75 % | **84,69 %** |
| Specificity | 99,9723 % | 99,9723 % | 99,9916 % | 99,9683 % |
| F1 | 0,837388 | 0,837150 | 0,975186 | 0,834171 |
| F2 | 0,835704 | 0,835874 | 0,988431 | **0,841785** |
| Accuracy | 99,9438 % | 99,9438 % | 99,9912 % | 99,9421 % |
| Balanced Accuracy | 0,917356 | 0,917374 | 0,998689 | 0,923311 |
| MCC | 0,837622 | 0,836871 | 0,975386 | 0,833976 |

Las métricas binarias de Train CV a TH-02 están sin estimar porque faltan las probabilidades históricas del entrenamiento de cada fold. El intervalo bootstrap estratificado del 95 % para PR-AUC de Test fue **0,801625–0,931406** (2.000 réplicas). La brecha de PR-AUC entre Train completo y Test fue 0,128004. [Evaluación definitiva](https://dagshub.com/matiasgastonlonghino/Credit_Card_Fraud_Detection.mlflow/#/experiments/0/runs/25a6c0e0c5e645ada55e3f1c49311e57)

### 8.3. Matriz de confusión en Test

Los porcentajes se calculan dentro de cada clase real. TH-02 detectó **83 de 98 fraudes**, omitió 15 y generó 18 falsas alertas, para un total de 101 alertas. [SET 9](notebook/03_XGBoost_Optimization.ipynb)

| Clase real | Predicción legítima | Predicción de fraude |
| --- | ---: | ---: |
| Legítima | 56.846 TN (99,97 %) | 18 FP (0,03 %) |
| Fraudulenta | 15 FN (15,31 %) | 83 TP (84,69 %) |

## 9. Impacto económico y aplicación bancaria

El análisis aplica TH-02 a las mismas predicciones de Test. La moneda del dataset queda sin confirmar. Los importes se expresan en unidades monetarias. [Documentación de ULB y Worldline](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

| Indicador | Resultado en Test |
| --- | ---: |
| Importe fraudulento total | 10.644,93 |
| Importe fraudulento detectado y potencialmente protegible | **8.713,22** |
| Importe fraudulento no detectado | **1.931,71** |
| Recall monetario | **81,85 %** |
| Precision monetaria | 87,06 % |
| Alertas totales / falsas alertas | 101 / 18 |
| Importe legítimo alertado | 1.294,84 |
| Importe detectado por alerta | 86,27 |
| Costo máximo teórico de revisión por alerta | 86,27 |

El Recall monetario quedó 2,84 puntos porcentuales por debajo del Recall por operaciones. Los tres fraudes omitidos de mayor importe concentraron el 87,18 % de la exposición residual. El importe legítimo alertado mide el volumen sometido a revisión. El punto de equilibrio supone que se evita todo el fraude detectado y que la revisión es el único costo. Para estimar ahorro efectivo y beneficio neto hacen falta tasas de prevención, costos de revisión, fricción de clientes y costos de implementación. [Notebook del impacto](notebook/04_Economic_Impact_Analysis.ipynb) · [Artefactos verificados](https://dagshub.com/matiasgastonlonghino/Credit_Card_Fraud_Detection.mlflow/#/experiments/0/runs/ad9326b5fa5345b1b2f42d5281a5cee2)

## 10. Conclusiones

El proyecto identificó un punto operativo que detectó **84,69 % de los fraudes** reservados con 18 falsas alertas. Optuna elevó la PR-AUC media de validación respecto de EXP-51 y el modelo alcanzó **0,871055** en Test. El umbral congelado definió el compromiso entre cobertura y carga de revisión. La brecha frente a Train completo y la concentración de los importes omitidos muestran que la discriminación global y la cobertura económica aportan información distinta.

La evaluación corresponde a una división aleatoria del mismo dataset, con solo 98 fraudes en Test. Para extender el análisis a una operación bancaria convendría validar en un período independiente, medir cambios de prevalencia y acordar los costos de intervención. El beneficio observado dependería de qué alertas puedan verificarse y de cuánto fraude pueda impedirse en la práctica.
