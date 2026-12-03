"""Modelo de riesgo transaccional (herramienta determinista del Agente 2).

HistGradientBoosting entrenado SÓLO con la Base Histórica (días < history_cutoff_day) sobre las
variables anonimizadas de IEEE-CIS (C, D, M, V, monto, producto, tarjeta, email, dispositivo).
Se valida con split temporal (entrena días < cutoff-20, valida en los últimos 20 días del histórico).

El Agente 2 lo aplica sobre el detalle transaccional (`detalle_transaccional.parquet`) consultado
por transaction_id, igual que el analista consulta el dashboard de micro-transacciones.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from fraudguard import config

log = logging.getLogger(__name__)

CAT_COLS = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "DeviceType",
            *[f"M{i}" for i in range(1, 10)]]
NUM_COLS = (["TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1"]
            + [f"C{i}" for i in range(1, 15)] + [f"D{i}" for i in range(1, 16)]
            + [f"V{i}" for i in [*range(12, 138), *range(279, 322)]])
FEATURES = NUM_COLS + CAT_COLS
# Tipos del HistGradientBoosting que skops (formato de MLflow 3) pide declarar como confiables.
SKOPS_CONFIABLES = ["functools.partial", "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
                    "sklearn.utils.validation.check_array"]
MODEL_PATH = config.PROCESSED_DIR / "modelo_riesgo.joblib"
DETAIL_PATH = config.PROCESSED_DIR / "detalle_transaccional.parquet"
# Demo con datos sintéticos: scores ya calculados por transacción, sin modelo entrenado.
SCORES_PATH = config.PROCESSED_DIR / "scores_transacciones.parquet"
# Copia del campeón de MLflow para operar si MLflow no está disponible al arrancar.
CACHE_PATH = Path(os.getenv("FRAUDGUARD_CACHE_MODELO", config.LOGS_DIR / "modelo_campeon.joblib"))


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    X[NUM_COLS] = X[NUM_COLS].astype("float32")
    for c in CAT_COLS:
        X[c] = X[c].astype("category")
    return X


def _model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=63,
                                          min_samples_leaf=50, l2_regularization=1.0,
                                          categorical_features="from_dtype", random_state=42)


def train(hist: pd.DataFrame) -> dict:
    """Entrena con validación temporal y luego reentrena con todo el histórico."""
    cutoff = config.rules()["dataset"]["history_cutoff_day"]
    X, y = prepare(hist), hist["isFraud"].to_numpy()
    tr = (hist["day"] < cutoff - 20).to_numpy()
    m = _model().fit(X[tr], y[tr])
    p = m.predict_proba(X[~tr])[:, 1]
    metrics = {"val_auc": round(float(roc_auc_score(y[~tr], p)), 4),
               "val_avg_precision": round(float(average_precision_score(y[~tr], p)), 4),
               "n_train": int(tr.sum()), "n_val": int((~tr).sum())}
    final = _model().fit(X, y)
    # Las categorías vistas en entrenamiento se guardan para alinear datos nuevos.
    cats = {c: X[c].cat.categories.tolist() for c in CAT_COLS}
    joblib.dump({"model": final, "categories": cats, "metrics": metrics}, MODEL_PATH)
    return metrics


def save_detail(sim: pd.DataFrame) -> None:
    """Detalle transaccional del periodo simulado (sin la etiqueta isFraud)."""
    cols = ["TransactionID", *FEATURES]
    sim[cols].rename(columns={"TransactionID": "transaction_id"}).to_parquet(DETAIL_PATH, index=False)


_MODELO: dict = {}  # bundle vigente: {"model", "categories", "metrics", "version"}


@lru_cache(maxsize=1)
def _detalle() -> pd.DataFrame:
    return pd.read_parquet(DETAIL_PATH).set_index("transaction_id")


def _desde_mlflow() -> dict | None:
    """Campeón del Model Registry (alias @campeon). None si MLflow no está o no hay campeón."""
    if not config.MLFLOW_TRACKING_URI:
        return None
    try:
        from fraudguard import observabilidad

        if not observabilidad.ping(max_edad_s=0)[0]:
            return None
        import mlflow
        from mlflow import MlflowClient

        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        mv = MlflowClient().get_model_version_by_alias(config.MODELO_REGISTRADO, config.ALIAS_CAMPEON)
        modelo = mlflow.sklearn.load_model(f"models:/{config.MODELO_REGISTRADO}@{config.ALIAS_CAMPEON}")
        cats = mlflow.artifacts.load_dict(f"runs:/{mv.run_id}/categorias.json")
        run = MlflowClient().get_run(mv.run_id)
        return {"model": modelo, "categories": cats, "metrics": dict(run.data.metrics),
                "version": f"{config.MODELO_REGISTRADO} v{mv.version} (@{config.ALIAS_CAMPEON})"}
    except Exception as e:  # noqa: BLE001 - sin campeón o MLflow caído: se usa la copia local
        log.warning("modelo de riesgo desde MLflow no disponible: %s", e)
        return None


def cargar(forzar: bool = False) -> dict:
    """Carga el campeón de MLflow; si no hay, la copia local (data/processed/modelo_riesgo.joblib).
    La copia local se reemplaza con el campeón para que el servicio arranque aunque MLflow caiga."""
    if _MODELO and not forzar:
        return _MODELO
    bundle = _desde_mlflow()
    if bundle is not None:
        try:
            joblib.dump(bundle, CACHE_PATH)
        except OSError:
            pass
    elif CACHE_PATH.exists():
        bundle = joblib.load(CACHE_PATH)
        bundle["version"] = bundle.get("version", "local") + " [copia local]"
    elif MODEL_PATH.exists():
        bundle = joblib.load(MODEL_PATH)
        bundle["version"] = "local (data_prep)"
    else:
        return {}
    _MODELO.clear()
    _MODELO.update(bundle)
    return _MODELO


def version() -> str:
    if DETAIL_PATH.exists() and cargar():
        return cargar().get("version", "local")
    return "scores precalculados (demo)" if SCORES_PATH.exists() else "sin modelo"


def disponible() -> bool:
    return (DETAIL_PATH.exists() and bool(cargar())) or SCORES_PATH.exists()


@lru_cache(maxsize=1)
def _scores_precalculados() -> pd.Series:
    return pd.read_parquet(SCORES_PATH).set_index("transaction_id")["score"]


def score_transacciones(transaction_ids: list[int]) -> pd.Series:
    """Probabilidad de fraude por transacción. NaN si la transacción no está en el detalle."""
    ids = pd.Index(transaction_ids)
    bundle = cargar() if DETAIL_PATH.exists() else {}
    if not bundle:
        return _scores_precalculados().reindex(ids).astype(float)
    detail = _detalle()
    found = ids[ids.isin(detail.index)]
    out = pd.Series(np.nan, index=ids, dtype=float)
    if len(found):
        X = detail.loc[found, FEATURES].copy()
        X[NUM_COLS] = X[NUM_COLS].astype("float32")
        for c in CAT_COLS:
            X[c] = pd.Categorical(X[c], categories=bundle["categories"][c])
        out.loc[found] = bundle["model"].predict_proba(X)[:, 1]
    return out


def metricas_modelo() -> dict:
    return cargar().get("metrics", {}) if (MODEL_PATH.exists() or CACHE_PATH.exists() or _MODELO) else {}


if __name__ == "__main__":
    print(json.dumps(metricas_modelo(), indent=2))
