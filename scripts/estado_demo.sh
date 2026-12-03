#!/usr/bin/env bash
# Muestra el estado del producto para la demo: salud, últimas corridas de Airflow y últimos cortes.
#   ./scripts/estado_demo.sh
set -euo pipefail
cd "$(dirname "$0")/.."
API=${API:-http://localhost:8000}

echo "== Salud de la API"
curl -s "$API/health" | python3 -m json.tool

echo; echo "== Últimas corridas del DAG fraudguard_cortes"
docker compose exec -T airflow-scheduler airflow dags list-runs fraudguard_cortes -o plain 2>/dev/null | head -6 || true

echo; echo "== Últimos cortes procesados"
curl -s "$API/alertas?limite=5" | python3 -c "
import json, sys
for a in json.load(sys.stdin):
    print('{:<26} {:<8} {:<11} {:6.1f}s  {:<30} {}'.format(a['archivo'], a['origen'] or '', a['estado'],
          a['latencia_s'] or 0, a['dictamen_reporte'] or '', a['conteo_por_categoria'] or a['error']))
"
