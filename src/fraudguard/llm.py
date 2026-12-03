"""Cliente LLM: LangChain + OpenRouter con salida estructurada, reintentos y modelo de respaldo.

El LLM sólo se usa para razonamiento contextual (Agente 3, zona gris) y síntesis del informe
(Agente 4). Cualquier error, límite de ritmo o salida inválida devuelve ``None`` y el agente aplica
su ruta determinista / escalamiento humano. Nunca se le pide al LLM calcular métricas.

Cada intento (modelo, latencia, tokens, costo, error) queda en la tabla ``llamadas_llm`` y, si
MLflow está disponible, en sus trazas (``mlflow.langchain.autolog`` en ``observabilidad.py``).
"""
from __future__ import annotations

import contextvars
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as TiempoAgotado
from typing import Callable, Optional, TypeVar

from pydantic import BaseModel

from fraudguard import config
from fraudguard.audit import AuditLog, now

T = TypeVar("T", bound=BaseModel)

# (modelo, esquema, max_tokens) -> objeto con .invoke(mensajes) que devuelve
# {"raw": AIMessage, "parsed": esquema | None, "parsing_error": ...}
FabricaCadena = Callable[[str, type, int], object]

_HILOS_LLM = ThreadPoolExecutor(max_workers=32, thread_name_prefix="llm")


def fabrica_openrouter(modelo: str, schema: type, max_tokens: int):
    from langchain_openrouter import ChatOpenRouter  # import diferido: las pruebas no lo necesitan

    llm = ChatOpenRouter(
        model=modelo,
        openrouter_api_key=config.OPENROUTER_API_KEY,
        temperature=0,
        max_tokens=max_tokens,
        # langchain-openrouter 0.3 pasa request_timeout al SDK en milisegundos (ver Lab 3).
        request_timeout=int(config.LLM_TIMEOUT_S * 1000),
        max_retries=1,
        app_title="FraudGuard Ops",
    )
    return llm.with_structured_output(schema, method=config.metodo_salida_estructurada(modelo), include_raw=True)


class LLMClient:
    def __init__(self, audit: AuditLog, run_id: str, enabled: Optional[bool] = None,
                 modelo: Optional[str] = None, modelo_respaldo: Optional[str] = None,
                 fabrica: Optional[FabricaCadena] = None):
        self.audit = audit
        self.run_id = run_id
        self.model = modelo or config.LLM_MODEL
        respaldo = config.LLM_MODELO_RESPALDO if modelo_respaldo is None else modelo_respaldo
        self.modelos = [self.model] + ([respaldo] if respaldo and respaldo != self.model else [])
        self.enabled = config.llm_enabled() if enabled is None else enabled
        self.fabrica = fabrica or fabrica_openrouter
        self.limite_duro_s = config.LLM_TIMEOUT_S + 5
        self._cadenas: dict[tuple, object] = {}

    def _cadena(self, modelo: str, schema: type, max_tokens: int):
        clave = (modelo, schema, max_tokens)
        if clave not in self._cadenas:
            self._cadenas[clave] = self.fabrica(modelo, schema, max_tokens)
        return self._cadenas[clave]

    def parse(self, agente: str, system: str, user: str, schema: type[T], max_tokens: int = 8000) -> Optional[T]:
        """Modelo principal con reintentos; si se agota, un intento con el modelo de respaldo."""
        if not self.enabled:
            return None
        mensajes = [("system", system), ("human", user)]
        for i, modelo in enumerate(self.modelos):
            intentos = 1 + config.LLM_MAX_RETRIES if i == 0 else 1
            for n in range(1, intentos + 1):
                inicio, t0 = now(), time.perf_counter()
                etiqueta = f"[{'respaldo' if i else 'principal'} intento {n}/{intentos}]"
                try:
                    cadena = self._cadena(modelo, schema, max_tokens)
                    r = self._invocar(cadena, mensajes)
                except Exception as e:  # red, timeout, proveedor, límite de ritmo, credenciales
                    self._log(agente, modelo, inicio, t0, error=f"{type(e).__name__}: {str(e)[:300]} {etiqueta}")
                    if _es_limite(e):
                        break  # reintentar el mismo modelo no sirve: pasar al respaldo
                    if n < intentos:
                        time.sleep(min(2 ** (n - 1), 4))
                    continue
                tok_in, tok_out, costo = _uso(r.get("raw"))
                parsed = r.get("parsed")
                if isinstance(parsed, schema):
                    self._log(agente, modelo, inicio, t0, tok_in, tok_out, "ok", costo,
                              error=None if (i == 0 and n == 1) else f"ok {etiqueta}")
                    return parsed
                self._log(agente, modelo, inicio, t0, tok_in, tok_out, "invalida", costo,
                          error=f"salida inválida: {str(r.get('parsing_error'))[:300]} {etiqueta}")
        return None

    def _invocar(self, cadena, mensajes):
        """invoke con límite de tiempo duro (el timeout del SDK no corta una conexión que el
        proveedor deja abierta, lección del Lab 3). Copia el contexto para que las trazas de
        MLflow queden anidadas bajo el span del corte."""
        ctx = contextvars.copy_context()
        futuro = _HILOS_LLM.submit(ctx.run, cadena.invoke, mensajes)
        try:
            return futuro.result(timeout=self.limite_duro_s)
        except TiempoAgotado:
            raise TimeoutError(f"sin respuesta del modelo en {self.limite_duro_s:.0f} s") from None

    def _log(self, agente, modelo, inicio, t0, in_tok=None, out_tok=None, stop=None, costo=None, error=None):
        self.audit.log_llm(self.run_id, agente, modelo, inicio, (time.perf_counter() - t0) * 1000,
                           in_tok, out_tok, stop, error, costo)


def _es_limite(e: Exception) -> bool:
    t = str(e).lower()
    return "rate limit" in t or "429" in t or "credits" in t or "402" in t


def _uso(raw) -> tuple[Optional[int], Optional[int], Optional[float]]:
    if raw is None:
        return None, None, None
    um = getattr(raw, "usage_metadata", None) or {}
    meta = getattr(raw, "response_metadata", None) or {}
    costo = None
    for fuente in (meta.get("token_usage") or {}, meta.get("usage") or {}, meta):
        if isinstance(fuente, dict) and fuente.get("cost") is not None:
            costo = float(fuente["cost"])
            break
    return um.get("input_tokens"), um.get("output_tokens"), costo
