"""Genera los datos SINTÉTICOS de la demo en línea (demo/data/).

Los datos de IEEE-CIS no se pueden redistribuir (reglas de la competencia de Kaggle), así que la demo
pública usa datos inventados con la misma estructura que produce `fraudguard.data_prep`:

- reports/: una semana ficticia (lunes a viernes, cortes 09:00, 12:00 y 16:00) = 15 reportes.
- processed/perfiles_clientes.parquet y listas_bloqueo.json: Base Histórica ficticia.
- processed/scores_transacciones.parquet: score del modelo de riesgo ya calculado por transacción
  (en la demo no hay modelo entrenado, porque el modelo real usa columnas de Kaggle).

Nada sale de IEEE-CIS: los clientes, montos, horarios y scores se generan con distribuciones
paramétricas y una semilla fija, así que el resultado es reproducible.

Uso:
    python scripts/generar_demo.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "demo" / "data"
SEMILLA = 20261123
LUNES = datetime(2026, 11, 23)          # semana ficticia
N_CLIENTES = 900
TX_ID_INICIAL = 9_000_000

# Ventanas de cada corte: (horas desde las 00:00 del día del corte; la de 09:00 empieza el día anterior)
VENTANAS = {"09:00": (-8, 9), "12:00": (9, 12), "16:00": (12, 16)}
# Clientes por reporte: el corte de las 09:00 acumula la noche y es el más grande
CLIENTES_POR_CORTE = {"09:00": (45, 110), "12:00": (2, 8), "16:00": (15, 40)}

DOMINIOS = ["gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "icloud.com", "aol.com",
            "comcast.net", "anonymous.com", "protonmail.com", "mail.com"]
DOMINIOS_RIESGO = ["anonymous.com", "protonmail.com", "mail.com"]
PRODUCTOS, P_PRODUCTOS = ["W", "C", "H", "R", "S"], [0.70, 0.10, 0.08, 0.08, 0.04]


def _hex(prefijo: str, i: int) -> str:
    return hashlib.sha256(f"demo|{prefijo}|{i}".encode()).hexdigest()[:16]


def _clientes(rng: np.random.Generator) -> pd.DataFrame:
    n = N_CLIENTES
    tipo = rng.choice(["normal", "pico_legitimo", "fraude"], size=n, p=[0.83, 0.11, 0.06])
    con_historial = rng.random(n) < np.where(tipo == "fraude", 0.30, 0.55)
    return pd.DataFrame({
        "cliente_id": [_hex("cliente", i) for i in range(n)],
        "tipo": tipo,
        "con_historial": con_historial,
        "monto_medio": np.round(rng.lognormal(np.log(80), 0.7, n), 2),
        "tx_diarias_media": np.round(rng.uniform(1.0, 4.0, n), 2),
        "tarjetas": [[_hex("tarjeta", i * 10 + k) for k in range(1 + int(rng.random() < 0.15))] for i in range(n)],
        "dispositivo": [_hex("dispositivo", i) if rng.random() < 0.35 else None for i in range(n)],
        "dominio": rng.choice(DOMINIOS, size=n, p=[0.36, 0.16, 0.12, 0.08, 0.06, 0.04, 0.04, 0.08, 0.03, 0.03]),
        "tipo_tarjeta": rng.choice(["debit", "credit"], size=n, p=[0.72, 0.28]),
        "red": rng.choice(["visa", "mastercard", "american express", "discover"], size=n,
                          p=[0.62, 0.30, 0.05, 0.03]),
        "region": rng.integers(100, 540, n).astype(float),
    })


def _perfiles(cl: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    h = cl[cl["con_historial"]]
    dias = rng.integers(2, 110, len(h))
    media = h["tx_diarias_media"].to_numpy()
    monto = h["monto_medio"].to_numpy()
    sin = cl[~cl["con_historial"]].sample(frac=0.4, random_state=SEMILLA)  # 0-1 días: cuentan como sin historial
    return pd.concat([
        pd.DataFrame({"cliente_id": h["cliente_id"], "dias_activos": dias,
                      "tx_diarias_media": media, "tx_diarias_std": np.round(media * rng.uniform(0.3, 0.8, len(h)), 2),
                      "tx_total": np.round(dias * media).astype(int), "monto_medio": monto,
                      "monto_std": np.round(monto * rng.uniform(0.3, 0.9, len(h)), 2),
                      "monto_max": np.round(monto * rng.uniform(2.0, 4.0, len(h)), 2),
                      "ultima_fecha": pd.Timestamp(LUNES - timedelta(days=1))}),
        pd.DataFrame({"cliente_id": sin["cliente_id"], "dias_activos": 1,
                      "tx_diarias_media": sin["tx_diarias_media"], "tx_diarias_std": 1.0,
                      "tx_total": 2, "monto_medio": sin["monto_medio"], "monto_std": 1.0,
                      "monto_max": sin["monto_medio"], "ultima_fecha": pd.Timestamp(LUNES - timedelta(days=1))}),
    ], ignore_index=True)


def _listas(cl: pd.DataFrame, rng: np.random.Generator) -> dict:
    fraude = cl[cl["tipo"] == "fraude"]
    return {
        "clientes": fraude.sample(frac=0.15, random_state=SEMILLA)["cliente_id"].tolist(),
        "tarjetas": [t[0] for t in fraude.sample(frac=0.10, random_state=SEMILLA + 1)["tarjetas"]],
        "dispositivos": fraude["dispositivo"].dropna().sample(frac=0.15, random_state=SEMILLA + 2).tolist(),
        "dominios_email_riesgo": DOMINIOS_RIESGO,
        "tasa_fraude_global_historica": 0.035,
    }


def _transacciones(c: pd.Series, inicio: datetime, fin: datetime, rng: np.random.Generator,
                   tx_id: int) -> tuple[list[dict], list[float]]:
    tipo = c["tipo"]
    if tipo == "normal":
        n = int(rng.choice([3, 3, 3, 4, 4, 5, 6]))
        montos = rng.lognormal(np.log(c["monto_medio"]), 0.35, n)
    elif tipo == "pico_legitimo":       # quincena, promoción: más volumen y montos altos, pero legítimo
        n = int(rng.integers(5, 12))
        montos = rng.lognormal(np.log(c["monto_medio"] * 2.5), 0.4, n)
    else:
        n = int(rng.integers(3, 10))
        montos = rng.lognormal(np.log(c["monto_medio"] * 3), 0.6, n)
    segundos = (fin - inicio).total_seconds()
    if tipo != "normal" and rng.random() < 0.5:     # ráfaga: varias tx en pocos minutos
        t0 = rng.uniform(0, segundos - 600)
        offsets = np.sort(t0 + rng.uniform(0, 540, n))
    else:
        offsets = np.sort(rng.uniform(0, segundos, n))
    producto_cliente = rng.choice(PRODUCTOS, p=P_PRODUCTOS)
    filas, scores = [], []
    for k in range(n):
        filas.append({
            "transaction_id": tx_id + k,
            "fecha_hora": (inicio + timedelta(seconds=float(offsets[k]))).strftime("%Y-%m-%d %H:%M:%S"),
            "cliente_id": c["cliente_id"],
            "tarjeta_id": c["tarjetas"][k % len(c["tarjetas"])],
            "monto": round(float(montos[k]), 2),
            "producto": producto_cliente if rng.random() < 0.85 else rng.choice(PRODUCTOS, p=P_PRODUCTOS),
            "tipo_tarjeta": c["tipo_tarjeta"], "red_tarjeta": c["red"], "region": c["region"],
            "distancia": float(rng.integers(0, 40)) if rng.random() < 0.6 else None,
            "dominio_email": c["dominio"],
            "tipo_dispositivo": ("mobile" if rng.random() < 0.5 else "desktop") if c["dispositivo"] else None,
            "dispositivo_id": c["dispositivo"],
        })
        # Score del modelo: bajo para legítimos (con algo de cola), más alto y disperso para fraude
        if tipo == "fraude":
            scores.append(float(np.clip(rng.beta(1.6, 5.0), 0, 1)))
        elif rng.random() < 0.25:
            scores.append(float(rng.uniform(0.0003, 0.004)))
        else:
            scores.append(float(np.clip(rng.lognormal(np.log(0.015), 1.0), 0, 0.6)))
    return filas, scores


def main() -> None:
    rng = np.random.default_rng(SEMILLA)
    cl = _clientes(rng)
    if DEST.exists():
        shutil.rmtree(DEST)
    (DEST / "reports").mkdir(parents=True)
    (DEST / "processed").mkdir(parents=True)

    _perfiles(cl, rng).to_parquet(DEST / "processed" / "perfiles_clientes.parquet", index=False)
    (DEST / "processed" / "listas_bloqueo.json").write_text(json.dumps(_listas(cl, rng), indent=1), "utf-8")

    indice, scores, tx_id = [], [], TX_ID_INICIAL
    for d in range(5):
        dia = LUNES + timedelta(days=d)
        for corte, (h0, h1) in VENTANAS.items():
            inicio, fin = dia + timedelta(hours=h0), dia + timedelta(hours=h1)
            lo, hi = CLIENTES_POR_CORTE[corte]
            elegidos = cl.sample(n=int(rng.integers(lo, hi + 1)), random_state=int(rng.integers(1e9)))
            id_alerta = f"ALR-{dia:%Y%m%d}-{corte.replace(':', '')}"
            filas = []
            for _, c in elegidos.iterrows():
                f, s = _transacciones(c, inicio, fin, rng, tx_id)
                tx_id += len(f) + 1
                filas += f
                scores += [{"transaction_id": r["transaction_id"], "score": round(v, 5)} for r, v in zip(f, s)]
            rep = pd.DataFrame(filas).sort_values("fecha_hora")
            rep.insert(0, "corte", corte)
            rep.insert(0, "id_alerta", id_alerta)
            archivo = f"alerta_{dia:%Y%m%d}_{corte.replace(':', '')}.csv"
            rep.to_csv(DEST / "reports" / archivo, index=False)
            semana = f"{dia.isocalendar()[0]}-W{dia.isocalendar()[1]:02d}"
            indice.append({"archivo": archivo, "id_alerta": id_alerta, "fecha": f"{dia:%Y-%m-%d}",
                           "semana_iso": semana, "corte": corte, "n_transacciones": len(rep),
                           "n_clientes": rep["cliente_id"].nunique()})

    pd.DataFrame(indice).to_csv(DEST / "reports" / "_indice_reportes.csv", index=False)
    pd.DataFrame(scores).to_parquet(DEST / "processed" / "scores_transacciones.parquet", index=False)
    print(f"{len(indice)} reportes, {len(scores)} transacciones -> {DEST}")


if __name__ == "__main__":
    main()
