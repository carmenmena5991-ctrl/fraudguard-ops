"""Registra el modelo de riesgo en el Model Registry de MLflow y, si corresponde, lo promueve a @campeon.

    python scripts/registrar_modelo.py                 # registra el modelo de data_prep; campeón si no hay
    python scripts/registrar_modelo.py --promover      # lo promueve aunque ya exista un campeón

El modelo se entrena con `python -m fraudguard.data_prep` (HistGradientBoosting, validación temporal).
Se registran hiperparámetros, métricas de validación, el modelo sklearn y las categorías vistas en
entrenamiento (necesarias para alinear datos nuevos). La API carga siempre `models:/<nombre>@campeon`.
Idempotente: si ya hay un campeón y no se pide --promover, no hace nada (lo usa el arranque de Docker).
"""
from __future__ import annotations

import argparse
import sys

import joblib
import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from fraudguard import config, risk_model


def campeon_actual(client: MlflowClient):
    try:
        return client.get_model_version_by_alias(config.MODELO_REGISTRADO, config.ALIAS_CAMPEON)
    except MlflowException:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--promover", action="store_true", help="Promover a @campeon aunque ya exista uno")
    ap.add_argument("--descripcion", default="Modelo inicial de data_prep (Base Histórica, días < 120)")
    a = ap.parse_args()

    if not config.MLFLOW_TRACKING_URI:
        print("MLFLOW_TRACKING_URI no está definido"); return 1
    if not risk_model.MODEL_PATH.exists():
        print(f"No existe {risk_model.MODEL_PATH} (¿datos de demo?). Nada que registrar."); return 0

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient()
    actual = campeon_actual(client)
    if actual and not a.promover:
        print(f"Ya hay campeón: {config.MODELO_REGISTRADO} v{actual.version}. Nada que hacer."); return 0

    bundle = joblib.load(risk_model.MODEL_PATH)
    modelo = bundle["model"]
    mlflow.set_experiment("fraudguard-modelo-riesgo")
    with mlflow.start_run(run_name="registro-modelo-riesgo") as run:
        mlflow.log_params({k: v for k, v in modelo.get_params().items() if k != "categorical_features"})
        mlflow.log_params({"n_features": len(risk_model.FEATURES),
                           "history_cutoff_day": config.rules()["dataset"]["history_cutoff_day"]})
        mlflow.log_metrics({k: float(v) for k, v in bundle["metrics"].items()})
        mlflow.log_dict(bundle["categories"], "categorias.json")
        mlflow.set_tag("descripcion", a.descripcion)
        # MLflow 3 serializa con skops: los tipos internos del HistGradientBoosting se declaran confiables
        # porque el modelo lo entrenamos nosotros (data_prep), no viene de una fuente externa.
        info = mlflow.sklearn.log_model(modelo, name="modelo", registered_model_name=config.MODELO_REGISTRADO,
                                        skops_trusted_types=risk_model.SKOPS_CONFIABLES)
    version = info.registered_model_version
    client.set_registered_model_alias(config.MODELO_REGISTRADO, config.ALIAS_CAMPEON, version)
    client.update_model_version(config.MODELO_REGISTRADO, version, description=a.descripcion)
    print(f"{config.MODELO_REGISTRADO} v{version} registrado y promovido a @{config.ALIAS_CAMPEON} "
          f"(run {run.info.run_id}, métricas {bundle['metrics']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
