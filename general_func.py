import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

SEED = 9002
HOLDOUT_CLASS = "bcu"

def _is_holdout(df, holdout=HOLDOUT_CLASS):
    return df["CLASS1"].astype(str).str.strip().str.lower() == holdout


def load_data(name, task_type):
    if not os.path.exists(f"data/processed/{name}"):
        raise FileNotFoundError(f"El archivo {name} no se encuentra en la carpeta data/processed.")

    df = pd.read_parquet(f"data/processed/{name}")

    if task_type == "binary":
        y = df["BlazarDist"].astype("int")
        class_names = ["other", "blazar"]
    elif task_type == "multiclass":
        df = df[~_is_holdout(df, HOLDOUT_CLASS)].reset_index(drop=True)
        encoder = LabelEncoder().fit(df["CLASS1"])
        y = pd.Series(encoder.transform(df["CLASS1"]))
        class_names = list(encoder.classes_)
    else:
        raise ValueError("task_type debe ser 'binary' o 'multiclass'.")
    
    X = df.drop(columns=["CLASS1", "BlazarDist"]).astype("float32")
    return X, y, class_names

def apply_imbalance(strategy, Xtr, ytr):
    """Devuelve (Xtr, ytr, sample_weight|None)."""
    if strategy == "smote":
        Xtr, ytr = SMOTE(random_state=SEED).fit_resample(Xtr, ytr)
        return Xtr, ytr, None
    if strategy == "weights":
        return Xtr, ytr, compute_sample_weight("balanced", ytr)
    return Xtr, ytr, None
