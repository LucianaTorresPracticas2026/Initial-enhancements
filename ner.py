"""F1 · Reconocimiento de entidades clínicas.

Envoltorio fino sobre el handler de producción (`handler.py`). No reimplementa
nada: solo prepara la entrada, invoca el handler y comprueba que la salida
tiene la forma que esperan las fases siguientes.
"""
from __future__ import annotations

import copy
import logging
from typing import Any

from . import config
from .handler import handle
from .utils import contar, iterar_entidades       # noqa: F401  (reexportadas)

logger = logging.getLogger(__name__)

CLAVES_ENTIDAD = ("entity", "start", "end")


def ejecutar(data: dict, *, vllm_url: str = "", llm_type: str = "vllm") -> dict:
    """Aplica el NER sobre el `data` que llega del front.

    Args:
        data: dict con las secciones `text*` y los metadatos del episodio.
        vllm_url: URL del backend; se ignora si el handler usa la API de OVH.
        llm_type: 'vllm' u 'ollama'.

    Returns:
        El mismo dict con cada sección `text*` sustituida por
        {'diag': [...], 'proc': [...], 'morph': [...]} y con `_raw_texts`
        conteniendo los textos originales.
    """
    cuerpo = copy.deepcopy(data)
    salida = handle(cuerpo, vllm_url, llm_type)
    _validar(salida)
    return salida


def _validar(salida: dict) -> None:
    """Comprueba la forma de la salida y avisa de lo que falte.

    No lanza excepción salvo que falten los textos originales: el resto de
    fases toleran secciones vacías, pero sin `_raw_texts` la fase 2 se queda
    sin contexto y la 5 sin justificación.
    """
    if "_raw_texts" not in salida:
        raise ValueError(
            "El handler no devolvió '_raw_texts'. Las fases 2 y 5 lo necesitan "
            "como contexto; revisa la versión del handler."
        )

    for seccion in config.SECCIONES:
        bloque = salida.get(seccion)
        if bloque is None or not isinstance(bloque, dict):
            continue
        for categoria in ("diag", "proc", "morph"):
            if categoria not in bloque:
                continue
            for item in bloque[categoria]:
                faltan = [k for k in CLAVES_ENTIDAD if k not in item]
                if faltan:
                    logger.warning(
                        "Entidad sin %s en %s/%s: %r",
                        faltan, seccion, categoria, item.get("entity", "?")
                    )
