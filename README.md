# FraudGuard Ops

**Triaje multiagente de alertas de fraude, en producción.** Proyecto final de Product Development
(Universidad Galileo, 2026).

Cada día, a las 09:00, 12:00 y 16:00, la plataforma de monitoreo de una institución financiera deja un
reporte de corte con los clientes que superaron umbrales de volumen transaccional: unos 23 casos por
reporte, en su mayoría falsos positivos. Hoy un analista los revisa uno por uno. FraudGuard Ops los
procesa solo, resuelve los casos claros con reglas y un modelo de riesgo, usa un LLM únicamente en la
zona gris, y le entrega al analista una lista priorizada. Las decisiones del analista quedan como
etiquetas para medir y mejorar el sistema.

```
 bandeja de cortes ──► Airflow (09:00 · 12:00 · 16:00, L-V) ──► FastAPI  POST /cortes/siguiente
                                                                   │
        ┌──────────────────────────── 4 agentes ───────────────────┴──────────────────────────────┐
        │ 1 Ingesta y segmentación ─► 2 Auditor de reglas e historial ─► 3 Clasificador ─► 4 Sintetizador │
        │   Pydantic · SHA-256          Z-scores · listas · modelo de       umbrales + LLM     informe +  │
        │   (rechaza CSV inválidos)     riesgo (MLflow @campeon)            en zona gris       resumen LLM│
        └─────────────────────────────────────────────────────────────────────────────────────────┘
                      │                                       │
            PostgreSQL: ejecuciones, casos,          MLflow: trazas de cada corte y cada llamada
            llamadas al LLM, decisiones del          al LLM, Model Registry del modelo de riesgo,
            analista (etiquetas)                     KPIs diarios (DAG fraudguard_monitoreo_diario)
```

| Herramienta | Por qué está (y no por estar) |
|---|---|
| **FastAPI** | Contrato del producto: cortes, alertas, casos, revisión del analista, métricas, salud |
| **Docker Compose** | Todo el producto con un comando: API, PostgreSQL, MLflow y Airflow |
| **Airflow** | Hay procesos periódicos reales: 3 cortes por día y el registro diario de KPIs |
| **MLflow** | Model Registry (la API sirve siempre `fraudguard-riesgo@campeon`), trazas de los agentes y del LLM, KPIs |
| **LangChain + OpenRouter** | Salida estructurada (Pydantic) para dictámenes y resumen, con modelo de respaldo de otro proveedor |
| **Git** | Versiones del código y de las reglas (`config/rules.json`) |

Decisiones y alternativas: [`DECISIONES.md`](DECISIONES.md).

## Levantar

Requisitos: Docker con Compose v2, ~5 GB de RAM libres, puertos 8000, 5000, 8080 y 5433 libres.

```bash
git clone https://github.com/carmenmena5991-ctrl/fraudguard-ops.git && cd fraudguard-ops
cp .env.example .env        # poner TU clave de OpenRouter en OPENROUTER_API_KEY (opcional)
docker compose up -d --build
curl localhost:8000/health
```

- API y documentación interactiva: http://localhost:8000/docs
- MLflow: http://localhost:5000
- Airflow: http://localhost:8080 (usuario `admin`, contraseña `AIRFLOW_ADMIN_PASSWORD` del `.env`)

En el primer arranque, el servicio `bootstrap` registra el modelo de riesgo en MLflow y lo promueve a
`@campeon`. Si ya hay un campeón, no hace nada.

### Datos

- **Sin datos de Kaggle:** la API usa la demo sintética versionada en `demo/data/` (15 cortes ficticios,
  scores precalculados). Sirve para probar todo el flujo, pero no registra un modelo en MLflow.
- **Con IEEE-CIS (Kaggle):** descargar `train_transaction.csv.zip` y `train_identity.csv.zip` de
  https://www.kaggle.com/competitions/ieee-fraud-detection/data y preparar los datos:

  ```bash
  python3 -m venv .venv && .venv/bin/pip install -r docker/api/requirements.txt
  .venv/bin/python scripts/extract_data.py ~/Downloads/train_transaction.csv.zip ~/Downloads/train_identity.csv.zip
  PYTHONPATH=src .venv/bin/python -m fraudguard.data_prep      # ~3 min, ~4 GB RAM
  ```

  Esto genera `data/processed/` (base histórica, listas, modelo), `data/reports/` (131 cortes simulados)
  y `data/ground_truth/`. Los datos no se versionan, por la licencia de la competencia.

### LLM (opcional, cada integrante con su clave)

Sin `OPENROUTER_API_KEY` el sistema funciona en **modo determinista**: los casos de zona gris pasan al
analista y el informe usa la plantilla. `/health` lo informa como `degradado`. Con clave, el
Clasificador consulta `FRAUDGUARD_MODELO` (por defecto `openai/gpt-6-luna`) y, si falla o alcanza su
límite de ritmo, `FRAUDGUARD_MODELO_RESPALDO` (`anthropic/claude-haiku-5.5`). Las cuentas nuevas de
OpenRouter admiten 20 solicitudes por minuto por modelo.

## Demo en 5 pasos

```bash
# 1. Airflow procesa los cortes pendientes (o esperar al cron de las 09:00/12:00/16:00)
docker compose exec airflow-scheduler airflow dags trigger fraudguard_cortes -c '{"n_cortes": 3}'

# 2. Estado: salud, corridas de Airflow y cortes procesados
./scripts/estado_demo.sh

# 3. Detalle de un corte: casos ordenados por prioridad (fraude, seguimiento alta, normal, FP)
curl -s localhost:8000/alertas?limite=1 | python3 -m json.tool
curl -s localhost:8000/alertas/<run_id>/informe

# 4. El analista revisa: corrige los casos que quiere y el resto se aprueba en bloque
curl -s -X POST localhost:8000/alertas/<run_id>/revision -H 'Content-Type: application/json' \
  -d '{"analista": "ana", "segundos": 95, "decisiones": [{"cliente_id": "<id>", "decision_analista": "Posible Fraude Confirmado"}]}'

# 5. KPIs (también quedan en MLflow, experimento fraudguard-monitoreo)
curl -s localhost:8000/metricas | python3 -m json.tool
```

## Endpoints

| Método | Ruta | Qué hace |
|---|---|---|
| GET | `/health` | Base, MLflow, LLM y versión del modelo de riesgo; `degradado` con motivos |
| GET | `/bandeja` | Cortes que dejó la plataforma de monitoreo y si ya se procesaron |
| POST | `/cortes/siguiente` | Procesa el siguiente corte pendiente (lo llama Airflow) |
| POST | `/cortes/bandeja/{archivo}` | Procesa un corte específico de la bandeja |
| POST | `/cortes` | Sube un CSV de corte y lo procesa (422 si el archivo es inválido) |
| GET | `/alertas`, `/alertas/{run_id}` | Cortes procesados; detalle con casos priorizados |
| GET | `/alertas/{run_id}/informe` | Informe ejecutivo en Markdown |
| GET | `/clientes/{cliente_id}/casos` | Historial del cliente en todos los cortes, con decisiones del analista |
| POST | `/alertas/{run_id}/revision` | Revisión del analista (etiquetas) |
| GET | `/metricas` · POST `/metricas/registrar` | KPIs; foto de los KPIs en MLflow |
| POST | `/modelo/recargar` | Vuelve a leer el campeón del Model Registry |

## Pruebas

```bash
docker compose run --rm --no-deps -v "$PWD:/app" api python -m pytest -q
```

Las pruebas no dependen del LLM, de MLflow ni de los datos de Kaggle: usan datos sintéticos, un LLM
simulado y SQLite temporal.

## Estructura

```
src/fraudguard/
  agents/          4 agentes con contrato Pydantic y herramientas permitidas
  orchestrator.py  Ingesta → Auditor → Clasificador → Sintetizador (con spans de MLflow)
  llm.py           LangChain + OpenRouter: salida estructurada, reintentos, respaldo, límite duro
  risk_model.py    modelo de riesgo: campeón de MLflow → copia local → modelo de data_prep
  audit.py         base del producto (SQLAlchemy: PostgreSQL / SQLite)
  observabilidad.py trazas en MLflow que nunca bloquean la API
  api.py           FastAPI
dags/              fraudguard_cortes (3 cortes/día) y fraudguard_monitoreo_diario
config/rules.json  umbrales y pesos de reglas (calibrables sin tocar código)
scripts/           registrar_modelo.py, evaluate.py, data_prep auxiliares, estado_demo.sh
```

Basado en [FraudGuard MultiAgent](https://github.com/carmenmena5991-ctrl/fraudguard_multiagent)
(Data Science at Work), llevado a producción con lo trabajado en los laboratorios de Product
Development: Airflow, DVC y MLflow (Lab 1), servicio FastAPI con PostgreSQL y reentrenamiento (Lab 2)
y LangChain con OpenRouter y trazas en MLflow (Lab 3).
