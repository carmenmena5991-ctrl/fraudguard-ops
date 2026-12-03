"""La demo en línea corre con los datos sintéticos de demo/data/ (versionados)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo" / "data"

# Se corre en otro proceso: config fija las rutas al importarse.
SCRIPT = """
import collections, json, pandas as pd
from fraudguard import config, risk_model
from fraudguard.orchestrator import run_pipeline
idx = pd.read_csv(config.REPORTS_DIR / "_indice_reportes.csv")
cats = collections.Counter()
for r in idx.itertuples():
    res = run_pipeline(r.archivo, (config.REPORTS_DIR / r.archivo).read_bytes(), corte_declarado=r.corte)
    cats.update(d.categoria for d in res.clasificacion.dictamenes)
print(json.dumps({"demo": config.DEMO, "llm": config.llm_enabled(), "modelo": risk_model.disponible(),
                  "reportes": len(idx), "categorias": cats}))
"""


def test_demo_completa(tmp_path):
    env = {**os.environ, "FRAUDGUARD_DATA_DIR": str(DEMO), "FRAUDGUARD_AUDIT_DB": str(tmp_path / "demo.sqlite"),
           "PYTHONPATH": str(ROOT / "src")}
    for k in ("FRAUDGUARD_DB_URL", "MLFLOW_TRACKING_URI", "OPENROUTER_API_KEY"):
        env.pop(k, None)
    # Explícito: load_dotenv no pisa variables ya definidas, así la clave del .env no activa el LLM real.
    env["FRAUDGUARD_LLM"] = "off"
    out = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, check=True)
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert res["demo"] is True and res["llm"] is False and res["modelo"] is True
    assert res["reportes"] == 15
    assert set(res["categorias"]) == {"Sin Anomalía (Falso Positivo)", "Requiere Seguimiento Menor",
                                      "Posible Fraude Confirmado"}
