import hashlib
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

SEED = 9002
HOLDOUT_CLASS = "bcu"
TEST_SIZE = 0.15
DATA_FILE = "4FLG_ProcesadoFisico.parquet"  # mismo archivo para los 3 modelos
STUDY_VERSION = "v2"                        # cambiar si cambian datos o espacio de busqueda

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "saved_models"


def _is_holdout(df, holdout=HOLDOUT_CLASS):
    return df["CLASS1"].astype(str).str.strip().str.lower() == holdout


def load_data(task_type, name=DATA_FILE):
    path = ROOT / "data" / "processed" / name
    if not path.exists():
        raise FileNotFoundError(f"El archivo {name} no se encuentra en la carpeta data/processed.")

    df = pd.read_parquet(path)

    if task_type == "binary":
        y = df["BlazarDist"].astype("int")
        class_names = ["other", "blazar"]
    elif task_type == "multiclass":
        df = df[~_is_holdout(df)].reset_index(drop=True)
        encoder = LabelEncoder().fit(df["CLASS1"])
        y = pd.Series(encoder.transform(df["CLASS1"]))
        class_names = list(encoder.classes_)
    else:
        raise ValueError("task_type debe ser 'binary' o 'multiclass'.")

    X = df.drop(columns=["CLASS1", "BlazarDist"]).astype("float32")
    X = X.replace([np.inf, -np.inf], np.nan)
    return X, y, class_names


def get_splits(task_type):
    """Particion train/test unica para todos los modelos."""
    X, y, class_names = load_data(task_type)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)
    return X_train, X_test, y_train, y_test, class_names


def apply_imbalance(strategy, Xtr, ytr):
    """Devuelve (Xtr, ytr, sample_weight|None)."""
    if strategy == "smote":
        Xtr, ytr = SMOTE(random_state=SEED).fit_resample(Xtr, ytr)
        return Xtr, ytr, None
    if strategy == "weights":
        return Xtr, ytr, compute_sample_weight("balanced", ytr)
    return Xtr, ytr, None


def data_fingerprint(X_test, y_test):
    h = hashlib.sha256()
    h.update(",".join(X_test.columns).encode())
    h.update(np.ascontiguousarray(X_test.to_numpy("float32")).tobytes())
    h.update(np.asarray(y_test, "int64").tobytes())
    return h.hexdigest()


def save_model(model_name, task_type, model, study, X_test, y_test, class_names, scaler=None):
    """Guarda el modelo final y lo necesario para evaluarlo despues."""
    folder = MODELS_DIR / task_type
    folder.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_name": model_name,
        "task_type": task_type,
        "scaler": scaler,
        "features": list(X_test.columns),
        "class_names": list(class_names),
        "best_params": study.best_params,
        "cv_score": study.best_value,
        "cv_std": study.best_trial.user_attrs.get("cv_std"),
        "fingerprint": data_fingerprint(X_test, y_test),
    }
    if model_name == "nn":
        model.save(folder / "nn.keras")  # Keras en su formato nativo
    else:
        bundle["model"] = model
    joblib.dump(bundle, folder / f"{model_name}.joblib")
    print("Modelo guardado en", folder)


def load_model(model_name, task_type):
    folder = MODELS_DIR / task_type
    bundle = joblib.load(folder / f"{model_name}.joblib")
    if model_name == "nn":
        from tensorflow import keras
        bundle["model"] = keras.models.load_model(folder / "nn.keras")
    return bundle


def predict_proba(bundle, X):
    """Probabilidades (n_muestras, n_clases) para cualquiera de los 3 modelos."""
    Xa = np.asarray(X[bundle["features"]], "float32")
    if bundle["scaler"] is not None:
        Xa = bundle["scaler"].transform(Xa)
    if bundle["model_name"] == "nn":
        proba = bundle["model"].predict(Xa, verbose=0)
        return np.hstack([1 - proba, proba]) if proba.shape[1] == 1 else proba
    return bundle["model"].predict_proba(Xa)
