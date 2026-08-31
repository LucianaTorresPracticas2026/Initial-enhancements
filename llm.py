"""Cliente común para las llamadas al LLM.

Unifica lo que hoy está duplicado entre simulacion_ner_ollama.ipynb y
metadata.ipynb: reintentos con espera incremental, timeout real por hilo y
parseo defensivo del JSON que devuelve el modelo.

Soporta tres backends vía `llm_type`: "ovh" (por defecto, requiere token),
"vllm" y "ollama" (sin token, para correr local).
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturoTimeout
from typing import Any, Callable

import requests

from . import config

logger = logging.getLogger(__name__)


class ErrorLLM(RuntimeError):
    """La inferencia agotó los reintentos disponibles."""


# --------------------------------------------------------------------------- #
# Llamada cruda
# --------------------------------------------------------------------------- #
def enviar(prompt: str,
           *,
           modelo: str | None = None,
           url: str | None = None,
           llm_type: str = "vllm",
           temperatura: float | None = None,
           max_tokens: int | None = None,
           timeout: int | None = None) -> str:
    """Una petición al endpoint. Devuelve el contenido del mensaje, sin parsear.

    `llm_type` decide el formato de la petición y si hace falta token:
        - "ollama": POST a `url` (por defecto localhost:11434/api/generate),
          payload {model, prompt, stream=False}, sin autenticación.
        - "vllm":   POST a `url`, payload estilo chat {messages, ...}, sin token.
        - cualquier otro valor (por defecto, "ovh"): comportamiento original,
          requiere OVH_TOKEN_ENV_VAR en el entorno.
    """
    temperatura = config.LLM_TEMPERATURE if temperatura is None else temperatura
    max_tokens = max_tokens or config.LLM_MAX_TOKENS
    timeout = timeout or config.LLM_TIMEOUT_S

    if llm_type == "ollama":
        destino = url or "http://localhost:11434/api/generate"
        payload = {
            "model": modelo or "llama3.1",
            "prompt": prompt,
            "temperature": temperatura,
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        resp = requests.post(destino, json=payload, headers=headers, timeout=timeout)
        resp.raise_for_status()
        return resp.json()["response"]

    if llm_type == "vllm":
        if not url:
            raise ErrorLLM("llm_type='vllm' requiere pasar 'url'.")
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperatura,
            "max_tokens": max_tokens,
        }
        headers = {"Content-Type": "application/json"}
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    # Rama por defecto: OVH (comportamiento original, sin cambios)
    token = os.getenv(config.OVH_TOKEN_ENV_VAR)
    if not token:
        raise ErrorLLM(
            f"{config.OVH_TOKEN_ENV_VAR} no está en el entorno. "
            "Llama antes a config.cargar_entorno()."
        )
    payload = {
        "model": modelo or config.OVH_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperatura,
        "max_tokens": max_tokens,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }
    resp = requests.post(url or config.OVH_URL, json=payload, headers=headers,
                         timeout=timeout)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


# --------------------------------------------------------------------------- #
# Parseo
# --------------------------------------------------------------------------- #
def extraer_json(texto: str) -> Any:
    """Recupera el JSON de una respuesta del modelo.

    Tolera los tres fallos habituales: bloque markdown ```json ... ```,
    texto introductorio antes del JSON, y comas finales sobrantes.
    """
    if texto is None:
        raise ValueError("respuesta vacía")

    s = texto.strip()

    # 1. bloque markdown
    bloque = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    if bloque:
        s = bloque.group(1).strip()

    # 2. recortar hasta el primer { o [ y desde el último } o ]
    inicios = [i for i in (s.find("{"), s.find("[")) if i != -1]
    if inicios:
        s = s[min(inicios):]
    finales = [i for i in (s.rfind("}"), s.rfind("]")) if i != -1]
    if finales:
        s = s[:max(finales) + 1]

    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # 3. comas finales antes de } o ]
        s2 = re.sub(r",\s*([}\]])", r"\1", s)
        return json.loads(s2)


# --------------------------------------------------------------------------- #
# Con reintentos y timeout
# --------------------------------------------------------------------------- #
def _con_timeout(fn: Callable[[], Any], timeout_s: int) -> Any:
    """Ejecuta fn en un hilo aparte para poder abortarla por tiempo.

    `requests` ya tiene su propio timeout, pero este envoltorio cubre además
    el tiempo de parseo y cualquier bloqueo de la cadena de langchain.
    """
    with ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(fn).result(timeout=timeout_s)


def pedir_json(prompt: str,
               *,
               max_reintentos: int | None = None,
               timeout: int | None = None,
               **kwargs) -> Any:
    """Pide al LLM una respuesta JSON, con reintentos y espera incremental.

    Cualquier kwarg adicional (modelo, url, llm_type, temperatura, max_tokens)
    se reenvía tal cual a `enviar()`.
    """
    reintentos = max_reintentos or config.LLM_MAX_RETRIES
    timeout_s = timeout or config.LLM_TIMEOUT_S
    ultimo_error: Exception | None = None

    for intento in range(1, reintentos + 1):
        logger.info("[LLM] intento %d/%d", intento, reintentos)
        try:
            crudo = _con_timeout(lambda: enviar(prompt, timeout=timeout_s, **kwargs),
                                 timeout_s + 5)
            return extraer_json(crudo)
        except FuturoTimeout as exc:
            ultimo_error = exc
            logger.warning("[LLM] intento %d superó %ds", intento, timeout_s)
        except Exception as exc:                       # noqa: BLE001
            ultimo_error = exc
            logger.error("[LLM] intento %d falló: %s", intento, exc)

        if intento < reintentos:
            espera = 2 * intento
            logger.info("[LLM] reintentando en %ds", espera)
            time.sleep(espera)

    raise ErrorLLM(
        f"La inferencia falló tras {reintentos} intentos. Último error: {ultimo_error}"
    )
