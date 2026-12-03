"""Comparación de modelos LLM (OpenRouter) para el Agente 3 en la zona gris, contra el fraude real.

1. Corre Ingesta y Auditor (deterministas) sobre los cortes de las semanas elegidas y se queda con
   los casos de zona gris: los que las reglas no resuelven y irían al LLM.
2. Para cada modelo, corre el Clasificador real (mismo prompt, misma política de gobernanza) sólo
   con ese modelo, sin respaldo, y compara contra `isFraud` (un caso es fraude si alguna de sus
   transacciones lo es). El LLM nunca ve la etiqueta.
3. Registra cada modelo como un run de MLflow (experimento `fraudguard-comparacion-llm`) con
   métricas, parámetros y la tabla caso a caso, y escribe un resumen en evaluacion/resultados/.

Métricas (sobre los casos de zona gris):
- recall_final: fraudes reales que NO terminan como Falso Positivo tras la política (meta 100 %).
- fraude_auto_pct: fraudes reales que el sistema marca solo como Posible Fraude (sin analista).
- precision_fraude_auto: de los Posible Fraude que el LLM decidió solo, cuántos son fraude.
- fp_auto_pct: casos legítimos que el LLM descarta solo como FP (alivia al analista).
- llm_aceptado_pct: casos donde la política acepta la categoría del LLM (confianza ≥ 85 %). Ojo: si es
  Fraude o Seguimiento igual va al analista; sólo FP auto le quita trabajo.
- auc_sugerencia: qué tan bien ordena el riesgo la sugerencia del LLM (fraude → conf, FP → 1−conf).
- latencia por llamada (p50/p95), costo total y por 1,000 casos, llamadas fallidas.

Uso (dentro del contenedor de la API, que tiene datos, clave y MLflow):
    docker compose run --rm -v "$(pwd)/evaluacion:/app/evaluacion" api \\
        python evaluacion/comparar_modelos.py --semanas 2018-W19
    ... --modelos openai/gpt-6-luna anthropic/claude-haiku-5.5 --max-reportes 3   # prueba corta
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraudguard import config  # noqa: E402
from fraudguard.agents import AuditorAgent, ClasificadorAgent, IngestaAgent  # noqa: E402
from fraudguard.agents.clasificador import decidir_por_reglas  # noqa: E402
from fraudguard.audit import AuditLog  # noqa: E402
from fraudguard.llm import LLMClient  # noqa: E402
from fraudguard.schemas import AuditorOutput, IngestaInput  # noqa: E402

MODELOS = [
    "openai/gpt-6-luna",
    "anthropic/claude-haiku-5.5",
    "deepseek/deepseek-v4.1-flash",
    "google/gemini-3.8-flash",
    "anthropic/claude-sonnet-5.5",
    "openai/gpt-6.2-sol",
]
SALIDA = Path(__file__).resolve().parent / "resultados"


def preparar(semanas: list[str], max_reportes: int | None, audit: AuditLog):
    """Auditorías (deterministas) de los cortes y etiqueta real por caso de zona gris."""
    idx = pd.read_csv(config.REPORTS_DIR / "_indice_reportes.csv")
    idx = idx[idx["semana_iso"].isin(semanas)].sort_values("archivo")
    if max_reportes:
        idx = idx.head(max_reportes)
    gt = pd.read_parquet(config.GROUND_TRUTH_DIR / "etiquetas_transacciones.parquet")
    cfg = config.rules()["clasificador"]
    auditorias, etiquetas, base = [], {}, []
    for row in idx.itertuples():
        path = config.REPORTS_DIR / row.archivo
        ing = IngestaAgent(audit, "eval").run(IngestaInput(nombre_archivo=row.archivo, corte_declarado=row.corte,
                                                           contenido_csv=path.read_bytes()))
        aud = AuditorAgent(audit, "eval").run(ing)
        gris = [c for c in aud.casos if decidir_por_reglas(c, cfg) is None]
        if not gris:
            continue
        tx = pd.read_csv(path, usecols=["transaction_id", "cliente_id"]).merge(gt[["transaction_id", "isFraud"]])
        fraude = tx.groupby("cliente_id")["isFraud"].max()
        for c in gris:
            etiquetas[(aud.id_alerta, c.cliente_id)] = int(fraude.get(c.cliente_id, 0))
            base.append((int(fraude.get(c.cliente_id, 0)), c.metricas.score_modelo_max, c.score_reglas))
        # El Clasificador sólo recibe la zona gris: los casos claros no cambian entre modelos.
        auditorias.append(AuditorOutput(id_alerta=aud.id_alerta, corte=aud.corte, casos=gris))
    return idx, auditorias, etiquetas, pd.DataFrame(base, columns=["fraude_real", "score_modelo", "score_reglas"])


def _riesgo(sugerencia, confianza) -> float:
    if sugerencia is None or confianza is None:
        return 0.5
    if sugerencia == config.CAT_FRAUDE:
        return 0.5 + confianza / 2
    if sugerencia == config.CAT_FP:
        return 0.5 - confianza / 2
    return 0.5


def _auc(y: np.ndarray, s: np.ndarray) -> float | None:
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    mayor = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(mayor / (len(pos) * len(neg)))


def evaluar_modelo(modelo: str, auditorias, etiquetas, audit: AuditLog) -> tuple[dict, pd.DataFrame]:
    run_id = f"cmp-{modelo.split('/')[-1]}"[:32]
    llm = LLMClient(audit, run_id, enabled=True, modelo=modelo, modelo_respaldo="")
    filas, t0 = [], time.perf_counter()
    for aud in auditorias:
        cla = ClasificadorAgent(audit, run_id, llm).run(aud)
        for d in cla.dictamenes:
            filas.append({"id_alerta": aud.id_alerta, "cliente_id": d.cliente_id, "categoria": d.categoria,
                          "fuente": d.fuente, "sugerencia_llm": d.sugerencia_llm, "confianza_llm": d.confianza_llm,
                          "fraude_real": etiquetas[(aud.id_alerta, d.cliente_id)]})
    df = pd.DataFrame(filas)
    ll = audit.table("llamadas_llm", run_id)
    ok = ll[ll["stop_reason"] == "ok"]
    y = df["fraude_real"].to_numpy()
    fraude, legit = df[df["fraude_real"] == 1], df[df["fraude_real"] == 0]
    auto_fraude = df[(df["fuente"] == "llm") & (df["categoria"] == config.CAT_FRAUDE)]
    costo = float(ll["costo_usd"].fillna(0).sum())
    m = {
        "casos": len(df), "fraudes_reales": int(y.sum()),
        "cobertura_pct": 100 * df["sugerencia_llm"].notna().mean(),
        "recall_final_pct": 100 * (fraude["categoria"] != config.CAT_FP).mean() if len(fraude) else 100.0,
        "fraude_auto_pct": 100 * (fraude["categoria"] == config.CAT_FRAUDE).mean() if len(fraude) else 0.0,
        "precision_fraude_auto_pct": 100 * auto_fraude["fraude_real"].mean() if len(auto_fraude) else float("nan"),
        "fp_auto_pct": 100 * ((legit["categoria"] == config.CAT_FP) & (legit["fuente"] == "llm")).mean()
        if len(legit) else 0.0,
        "llm_aceptado_pct": 100 * (df["fuente"] == "llm").mean(),
        "auc_sugerencia": _auc(y, np.array([_riesgo(s, c) for s, c in zip(df["sugerencia_llm"], df["confianza_llm"])])),
        "llamadas": len(ll), "llamadas_fallidas": int((ll["stop_reason"] != "ok").sum()),
        "latencia_p50_s": float(ok["latencia_ms"].median() / 1000) if len(ok) else float("nan"),
        "latencia_p95_s": float(ok["latencia_ms"].quantile(.95) / 1000) if len(ok) else float("nan"),
        "tokens_salida": int(ll["output_tokens"].fillna(0).sum()),
        "costo_usd": costo, "costo_por_1000_casos_usd": 1000 * costo / max(len(df), 1),
        "duracion_total_s": time.perf_counter() - t0,
    }
    errores = ll.loc[ll["stop_reason"] != "ok", "error"].dropna().str.replace(r"\[.*\]$", "", regex=True)
    m["error_tipico"] = errores.str[:120].value_counts().index[0] if len(errores) else ""
    return m, df


def registrar_mlflow(modelo: str, m: dict, df: pd.DataFrame, semanas: list[str], n_reportes: int) -> str | None:
    if not config.MLFLOW_TRACKING_URI:
        return None
    try:
        import mlflow

        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        mlflow.set_experiment("fraudguard-comparacion-llm")
        with mlflow.start_run(run_name=modelo) as run:
            mlflow.log_params({"modelo": modelo, "semanas": ",".join(semanas), "reportes": n_reportes,
                               "confianza_minima": config.rules()["clasificador"]["confianza_minima"],
                               "casos_por_llamada": config.rules()["clasificador"]["max_casos_por_llamada_llm"]})
            mlflow.log_metrics({k: float(v) for k, v in m.items()
                                if isinstance(v, (int, float)) and not pd.isna(v)})
            if m.get("error_tipico"):
                mlflow.set_tag("error_tipico", m["error_tipico"])
            mlflow.log_table(df, "casos_zona_gris.json")
            return run.info.run_id
    except Exception as e:  # noqa: BLE001 - la comparación no se pierde si MLflow falla
        print(f"  (MLflow no disponible: {e})")
        return None


def _markdown(df: pd.DataFrame) -> str:
    filas = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    filas += ["| " + " | ".join("—" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(filas)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--semanas", nargs="+", default=["2018-W19"])
    ap.add_argument("--modelos", nargs="+", default=MODELOS)
    ap.add_argument("--max-reportes", type=int)
    ap.add_argument("--agregar-a", help="CSV de una comparación anterior: se reemplazan sólo los modelos corridos ahora")
    a = ap.parse_args()
    if not config.OPENROUTER_API_KEY:
        print("Falta OPENROUTER_API_KEY"); return 1

    SALIDA.mkdir(exist_ok=True)
    fecha = datetime.now().strftime("%Y%m%d_%H%M")
    # La bitácora (cada llamada, latencia, costo y error) queda junto a los resultados (no se versiona).
    audit = AuditLog(SALIDA / f"bitacora_{fecha}.sqlite")
    idx, auditorias, etiquetas, base = preparar(a.semanas, a.max_reportes, audit)
    y = base["fraude_real"].to_numpy()
    lineas_base = [{"modelo": "línea base: modelo de riesgo (sin LLM)",
                    "auc_sugerencia": _auc(y, base["score_modelo"].fillna(0).to_numpy())},
                   {"modelo": "línea base: score de reglas (sin LLM)",
                    "auc_sugerencia": _auc(y, base["score_reglas"].to_numpy())}]
    for lb in lineas_base:
        print(f"{lb['modelo']}: AUC {lb['auc_sugerencia']:.2f}")
    n_gris, n_fraude = len(etiquetas), sum(etiquetas.values())
    print(f"{len(idx)} cortes de {a.semanas}: {n_gris} casos de zona gris, {n_fraude} con fraude real\n")

    resultados = []
    for modelo in a.modelos:
        print(f"→ {modelo} ...", flush=True)
        m, df = evaluar_modelo(modelo, auditorias, etiquetas, audit)
        run = registrar_mlflow(modelo, m, df, a.semanas, len(idx))
        resultados.append({"modelo": modelo, **m, "mlflow_run": run})
        print(f"  recall {m['recall_final_pct']:.0f}% · fraude auto {m['fraude_auto_pct']:.0f}% · "
              f"FP auto {m['fp_auto_pct']:.0f}% · AUC {m['auc_sugerencia'] or float('nan'):.2f} · "
              f"p50 {m['latencia_p50_s']:.1f}s · ${m['costo_usd']:.4f} · fallidas {m['llamadas_fallidas']}", flush=True)

    res = pd.DataFrame(resultados)
    if a.agregar_a:
        previo = pd.read_csv(a.agregar_a)
        res = pd.concat([previo[~previo["modelo"].isin(res["modelo"])], res], ignore_index=True)
    res = pd.concat([res[~res["modelo"].str.startswith("línea base")], pd.DataFrame(lineas_base)], ignore_index=True)
    res.to_csv(SALIDA / f"comparacion_{fecha}.csv", index=False)
    cols = {"modelo": "Modelo", "recall_final_pct": "Recall final %", "fraude_auto_pct": "Fraude auto %",
            "precision_fraude_auto_pct": "Precisión fraude auto %", "fp_auto_pct": "FP auto %",
            "llm_aceptado_pct": "LLM aceptado %", "auc_sugerencia": "AUC sugerencia",
            "latencia_p50_s": "p50 s", "latencia_p95_s": "p95 s", "costo_por_1000_casos_usd": "US$ / 1000 casos",
            "llamadas_fallidas": "Fallidas"}
    tabla = res.reindex(columns=list(cols)).rename(columns=cols).round(2)
    md = (f"# Comparación de modelos LLM: zona gris del Clasificador\n\n"
          f"Semanas {', '.join(a.semanas)} · {len(idx)} cortes · {n_gris} casos de zona gris · "
          f"{n_fraude} con fraude real · {datetime.now():%Y-%m-%d %H:%M}\n\n"
          + _markdown(tabla) + "\n")
    (SALIDA / f"comparacion_{fecha}.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(json.dumps({"csv": str(SALIDA / f'comparacion_{fecha}.csv')}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
