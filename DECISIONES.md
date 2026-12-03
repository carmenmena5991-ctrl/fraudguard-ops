# Decisiones técnicas

Cada decisión con su alternativa y el motivo. Sirve para la sección "Decisiones técnicas y elección
de modelos" de la presentación y para que cualquier integrante pueda defenderla.

## 1. El LLM sólo decide la zona gris

**Decisión.** Reglas (listas de bloqueo, Z-scores, ráfagas) y el modelo de riesgo resuelven los casos
claros. El LLM sólo ve los casos entre `umbral_fp` y `umbral_fraude` (`config/rules.json`), y recibe
métricas ya calculadas. Nunca calcula nada.
**Alternativa.** Mandar todos los casos al LLM.
**Por qué.** Es más barato y más rápido, y además es auditable: una métrica inventada no puede llegar al
dictamen. Si el LLM cita una regla que no se activó, el dictamen se descarta. Con confianza menor a 85%
el caso va al analista. Un cliente sin historial nunca se descarta como falso positivo.

## 2. LangChain + OpenRouter con modelo de respaldo (patrón del Lab 3)

**Decisión.** `ChatOpenRouter.with_structured_output(<esquema Pydantic>, include_raw=True)`. Primero el
modelo principal con reintentos; si se agota o hay un 429/402, un intento con el respaldo de otro
proveedor. Cada intento tiene un límite duro de tiempo.
**Alternativa.** SDK directo de un proveedor, como en FraudGuard original (Anthropic).
**Por qué.** OpenRouter permite comparar y cambiar de modelo con una variable de entorno. El respaldo
evita que una caída de un proveedor detenga los cortes. El límite duro existe porque en el Lab 3 un
proveedor dejó una conexión abierta sin responder, y en FraudGuard una llamada colgada llevó un corte a
132 s.

## 3. Airflow llama a la API en lugar de importar el código

**Decisión.** El DAG `fraudguard_cortes` hace `POST /cortes/siguiente`. La imagen de Airflow es la
oficial, sin dependencias del producto.
**Alternativa.** Instalar `fraudguard` en la imagen de Airflow y correr los agentes en la tarea, como en
el Lab 1.
**Por qué.** Hay una sola implementación del procesamiento: la misma que usa un analista al subir un CSV.
Airflow programa, reintenta y deja historial. Además, no hay que construir una imagen de Airflow de 3.7
GB.

## 4. El modelo de riesgo se sirve desde el Model Registry (`@campeon`)

**Decisión.** `bootstrap` registra el modelo de `data_prep` en MLflow y lo promueve a `@campeon`. La API
lo carga de MLflow y guarda una copia local. Si MLflow no responde al arrancar, usa la copia.
`POST /modelo/recargar` toma un campeón nuevo sin reiniciar.
**Alternativa.** Leer el `.joblib` del disco.
**Por qué.** Se sabe qué versión dictaminó cada corte (`ejecuciones.version_modelo_riesgo`), y cambiar
de modelo es mover un alias, no desplegar.

**Modelo.** HistGradientBoosting sobre las variables de IEEE-CIS, entrenado sólo con la base histórica
(días < 120) y validado con split temporal: AUC 0.93 y precisión promedio 0.63 en validación.

## 5. Las decisiones del analista son etiquetas

**Decisión.** `POST /alertas/{run_id}/revision` guarda una decisión por caso. Los que el analista no
corrige se aprueban en bloque con la categoría del sistema.
**Por qué.** Así se mide la tasa de corrección y los falsos positivos del sistema que el analista
escala, y esas etiquetas alimentan el reentrenamiento (siguiente etapa). Revisar por prioridad (score
del modelo) bajó el tiempo del analista un 78% en FraudGuard.

## 6. La API no depende de MLflow ni del LLM

**Decisión.** Las trazas se exportan de forma asíncrona, sin reintentos y con timeout corto. Un vigía
configura MLflow cuando aparece. Sin LLM, la zona gris va al analista. `/health` dice `degradado` y por
qué.
**Por qué.** Un corte de fraude no puede quedarse sin procesar porque se cayó el servidor de
experimentos o un proveedor de LLM.

## 7. PostgreSQL para el producto, base separada para Airflow

Igual que en el Lab 2: los datos del negocio no se mezclan con los metadatos del orquestador. El código
usa SQLAlchemy, así que las pruebas corren con SQLite temporal.

## 8. Datos: IEEE-CIS adaptado a reportes de corte

Los datos de la empresa no se pueden usar, por política. IEEE-CIS se adapta así: tiempo anclado a
2017-12-01, cliente ≈ `card1 + addr1 + (día − D1)` anonimizado con SHA-256, y cortes simulados con la
regla de la plataforma de monitoreo (≥ 3 transacciones o ≥ 1,000 de monto en la ventana). `isFraud`
nunca llega a los agentes. Los datos de Kaggle no se versionan, por licencia; para quien no los tiene
está la demo sintética.

## 9. Elección del modelo LLM: comparación contra fraude real

**Cómo.** `evaluacion/comparar_modelos.py` corre el Clasificador real (mismo prompt, misma política)
con cada modelo, sin respaldo, sobre la zona gris de la semana **2018-W19**. Esa semana no se usó para
calibrar las reglas. Fueron 15 cortes, **451 casos de zona gris y 25 con fraude real**, comparados
contra `isFraud`. El LLM nunca ve la etiqueta. Cada modelo es un run de MLflow (experimento
`fraudguard-comparacion-llm`) con la tabla caso a caso. Resultado:
`evaluacion/resultados/comparacion_20261203_0244.md`.

| Modelo | Recall final | Fraude que marca solo | Precisión de esas marcas | AUC sugerencia | p50 / p95 por llamada | US$ / 1000 casos | Llamadas fallidas |
|---|---|---|---|---|---|---|---|
| **openai/gpt-6-luna** | 100 % | 16 % | 44 % | 0.57 | 9.3 / 13.1 s | **0.07** | 0 |
| anthropic/claude-haiku-5.5 | 100 % | 0 % | — | 0.59 | 9.6 / 12.5 s | 0.11 | 0 |
| deepseek/deepseek-v4.1-flash | 100 % | 4 % | 50 % | 0.58 | 9.5 / 32.3 s | 0.32 | 13 (salida inválida) |
| google/gemini-3.8-flash | 100 % | 16 % | 44 % | 0.50 | 26.6 / 44.2 s | 1.04 | 3 |
| openai/gpt-6.2-sol | 100 % | 8 % | 100 % | 0.58 | 19.6 / 24.2 s | 1.48 | 0 |
| anthropic/claude-sonnet-5.5 | 100 % | 12 % | 75 % | 0.53 | 16.8 / 28.1 s | 2.41 | 0 |
| *Línea base: modelo de riesgo, sin LLM* | | | | **0.77** | | | |
| *Línea base: score de reglas, sin LLM* | | | | 0.60 | | | |

**Hallazgos.**
1. **Ningún modelo pierde fraude.** El recall es 100 % en todos porque la política no deja que el LLM
   descarte como FP a un cliente sin historial o con una regla dura. Ningún modelo filtró falsos
   positivos por sí solo (FP auto 0 %).
2. **En la zona gris el LLM no distingue mejor el fraude que el modelo de riesgo.** El modelo de riesgo
   ordena el fraude con AUC 0.77; los LLM, entre 0.50 y 0.59, aunque reciben ese mismo score entre sus
   métricas. Los modelos más caros (Sonnet, Sol) no ordenan mejor que los baratos.
3. **Su aporte es explicar.** Cada dictamen y el informe ejecutivo dan una justificación legible que
   cita sólo reglas activadas. Por eso el analista prioriza con el score del modelo (decisión 5) y el
   LLM explica.

**Decisión.** Se mantienen **`openai/gpt-6-luna` como principal** y **`anthropic/claude-haiku-5.5` como
respaldo**. Luna es el más barato, tiene la latencia más baja junto con Haiku y no tuvo fallas. Haiku
es de otro proveedor y tampoco falló. Descartados: DeepSeek, por 13 salidas inválidas y una cola de
32 s; Gemini, por lento y con fallas; Sonnet y Sol, porque cuestan entre 20 y 35 veces más sin ordenar
mejor el riesgo.

**Nota técnica.** Claude Sonnet 5.5 en OpenRouter rechaza `tool_choice` forzado (400), así que usa
`json_schema` como método de salida estructurada (`config.METODO_SO_POR_MODELO`).

**Costo de la comparación:** unos US$2.50 (los 6 modelos, más la repetición de Sonnet y DeepSeek).

## Pendiente (si hay tiempo)

- DAG semanal de reentrenamiento con las etiquetas del analista: el retador se compara con el campeón y
  sólo se promueve si mejora.
- Servidor MCP con herramientas para el analista (`buscar_cliente`, `explicar_caso`, `registrar_decision`).
