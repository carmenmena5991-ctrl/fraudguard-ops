"""Trazas de los agentes en MLflow que nunca bloquean ni tumban el servicio (patrón del Lab 3).

- Las llamadas HTTP de MLflow se configuran sin reintentos y con timeout corto.
- Las trazas se exportan de forma asíncrona.
- Un hilo vigila el servidor: configura el experimento cuando MLflow responde por primera vez
  (aunque al arrancar no estuviera) y registra caídas y recuperaciones.
"""
from __future__ import annotations

import logging
import os
import threading
import time
import urllib.request
from contextlib import contextmanager

from fraudguard import config

log = logging.getLogger(__name__)

# Deben fijarse antes de importar mlflow.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
os.environ.setdefault("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "true")
os.environ.setdefault("MLFLOW_ASYNC_TRACE_LOGGING_RETRY_TIMEOUT", "10")

_estado = {"configurado": False, "ultimo": False, "ping": (0.0, False, "sin verificar")}
_lock = threading.Lock()
_detener = threading.Event()


def ping(max_edad_s: float = 2.0) -> tuple[bool, str | None]:
    """(disponible, motivo). Consulta /health de MLflow con timeout corto (cache breve)."""
    uri = config.MLFLOW_TRACKING_URI.rstrip("/")
    if not uri:
        return False, "MLFLOW_TRACKING_URI no configurado"
    t, ok, motivo = _estado["ping"]
    if time.monotonic() - t < max_edad_s:
        return ok, motivo
    try:
        with urllib.request.urlopen(f"{uri}/health", timeout=1.5) as r:
            ok, motivo = r.status == 200, None if r.status == 200 else f"MLflow respondió {r.status}"
    except Exception as e:  # noqa: BLE001
        ok, motivo = False, f"MLflow no disponible en {uri} ({type(e).__name__})"
    _estado["ping"] = (time.monotonic(), ok, motivo)
    return ok, motivo


def activo() -> bool:
    return _estado["configurado"]


def iniciar(intervalo_s: float = 5.0) -> None:
    verificar()
    if config.MLFLOW_TRACKING_URI:
        threading.Thread(target=_vigilar, args=(intervalo_s,), name="vigia-mlflow", daemon=True).start()


def detener() -> None:
    _detener.set()


def _vigilar(intervalo_s: float) -> None:
    while not _detener.wait(intervalo_s):
        try:
            verificar()
        except Exception:  # noqa: BLE001 - el vigía nunca debe morir
            log.exception("error verificando MLflow")


def verificar() -> None:
    ok, motivo = ping(max_edad_s=0)
    if _estado["configurado"]:
        if ok != _estado["ultimo"]:
            (log.info if ok else log.warning)("MLflow %s", "disponible" if ok else f"no disponible: {motivo}")
            _estado["ultimo"] = ok
        return
    if not ok:
        return
    with _lock:
        if _estado["configurado"]:
            return
        import mlflow

        try:
            mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
            mlflow.set_experiment(config.MLFLOW_EXPERIMENTO)
            mlflow.langchain.autolog()
            _estado.update(configurado=True, ultimo=True)
            log.info("MLflow configurado en %s; trazado activo", config.MLFLOW_TRACKING_URI)
        except Exception as e:  # noqa: BLE001
            log.warning("no se pudo configurar MLflow: %s", e)


@contextmanager
def span(nombre: str, activo_: bool, **entradas):
    """Span de MLflow si el trazado está activo; si no, no hace nada. Nunca lanza por MLflow."""
    if not activo_:
        yield None
        return
    try:
        import mlflow

        cm = mlflow.start_span(name=nombre)
        s = cm.__enter__()
    except Exception:  # noqa: BLE001
        yield None
        return
    try:
        if entradas:
            _seguro(lambda: s.set_inputs(entradas))
        yield s
    except BaseException as e:
        _seguro(lambda: cm.__exit__(type(e), e, e.__traceback__))
        raise
    else:
        _seguro(lambda: cm.__exit__(None, None, None))


def salidas(s, **valores) -> None:
    if s is not None:
        _seguro(lambda: s.set_outputs(valores))


def _seguro(f) -> None:
    try:
        f()
    except Exception:  # noqa: BLE001
        log.debug("fallo menor de MLflow ignorado", exc_info=True)
