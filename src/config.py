"""Configuración centralizada y constantes reproducibles del proyecto."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "dataset" / "raw" / "creditcard.csv"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
CLEAN_PARQUET = PROCESSED_DIR / "clean.parquet"
TRAIN_PARQUET = PROCESSED_DIR / "train.parquet"
TEST_PARQUET = PROCESSED_DIR / "test.parquet"
FOLDS_PARQUET = PROCESSED_DIR / "folds.parquet"
SCHEMA_METADATA_PATH = PROCESSED_DIR / "schema_metadata.json"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
DEFAULT_THRESHOLD = 0.50
BETA_F2 = 2

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
SCALE_FEATURES = ["Time", "Amount"]
ALL_FEATURES = ["Time", *PCA_FEATURES, "Amount"]
TARGET_COL = "Class"
ALL_COLUMNS = [*ALL_FEATURES, TARGET_COL]

# Paleta accesible (Okabe-Ito adaptada) compartida en todos los notebooks
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#332288"]
COLOR_CLASE = {0: "#0072B2", 1: "#D55E00"}
ETIQUETAS_CLASE = {0: "0 · Legítima", 1: "1 · Fraude"}

MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"
MLFLOW_LOCAL_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH}"
MLFLOW_TRACKING_URI = MLFLOW_LOCAL_TRACKING_URI
MLFLOW_ARTIFACTS_DIR = PROJECT_ROOT / "mlartifacts"
DAGSHUB_MLFLOW_URI = "https://dagshub.com/matiasgastonlonghino/Credit_Card_Fraud_Detection.mlflow"

EXP_CLUSTERING = "01_Clustering"
EXP_BENCHMARK = "02_Clasificacion_Benchmarks"
EXP_TUNING_OUTLIERS = "03_Tuning_Test_y_Outliers"
MLFLOW_EXPERIMENTS = (
    EXP_CLUSTERING,
    EXP_BENCHMARK,
    EXP_TUNING_OUTLIERS,
)
