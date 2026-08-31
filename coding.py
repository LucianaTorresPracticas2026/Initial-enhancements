"""F5 · Selección del código CIE-10 definitivo.

Una llamada al LLM por procedimiento, con la shortlist de la fase 4 como
única fuente posible de respuesta.

La validación posterior es lo que hace fiable esta fase: el código devuelto
debe estar literalmente en la shortlist. Si el modelo inventa uno que no
estaba, se descarta y se marca con confianza nula. Es una comprobación de
tres líneas que elimina de raíz la alucinación de códigos.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from . import config, llm
from .utils import iterar_entidades

logger = logging.getLogger(__name__)

PROMPT = """Eres un codificador clínico experto en CIE-10-PCS (procedimientos).

Debes asignar UN código a la entidad indicada, eligiéndolo EXCLUSIVAMENTE de la lista \
de candidatos que se te proporciona. No puedes proponer ningún código que no esté en \
esa lista.

CONTEXTO CLÍNICO:
{contexto}

PROCEDIMIENTO A CODIFICAR: "{entidad}"

METADATOS EXTRAÍDOS:
{metadatos}

CÓDIGOS CANDIDATOS:
{candidatos}

INSTRUCCIONES:
1. Elige el candidato cuya descripción se ajuste mejor al procedimiento, respetando \
la localización anatómica, la lateralidad y el abordaje que indican los metadatos y \
el contexto.
2. Si la lateralidad de los metadatos es "izquierdo" o "derecho", el código elegido \
DEBE corresponder a ese lado.
3. Si ningún candidato describe realmente el procedimiento, devuelve codigo null. Es \
preferible no codificar a codificar mal.
4. La confianza es "alta" si la descripción coincide en localización, tipo y abordaje; \
"media" si coincide en localización y tipo pero el abordaje es dudoso; "baja" si solo \
coincide de forma aproximada.

Responde ÚNICAMENTE con este JSON, sin markdown ni texto adicional:

{{"codigo": "0SR9019", "confianza": "alta", "justificacion": "una frase breve"}}"""


def _formatear_candidatos(candidatos: list[dict]) -> str:
    return "\n".join(
        f"{i}. {c['codigo']} — {c['descripcion']}"
        for i, c in enumerate(candidatos, 1)
    )


def codificar_uno(entidad: str,
                  metadata: dict | None,
                  candidatos: list[dict],
                  contexto: str = "") -> dict:
    """Pide al LLM que elija un código de la shortlist y valida la respuesta."""
    if not candidatos:
        return {"codigo": None, "descripcion": None, "confianza": "nula",
                "justificacion": "No se obtuvieron códigos candidatos."}

    prompt = PROMPT.format(
        contexto=(contexto or "")[:3000],
        entidad=entidad,
        metadatos=json.dumps(metadata or {}, ensure_ascii=False, indent=2),
        candidatos=_formatear_candidatos(candidatos),
    )

    try:
        respuesta = llm.pedir_json(prompt)
    except Exception as exc:                                   # noqa: BLE001
        logger.error("Codificación fallida para %r: %s", entidad, exc)
        return {"codigo": None, "descripcion": None, "confianza": "nula",
                "justificacion": f"Error en la inferencia: {exc}"}

    if not isinstance(respuesta, dict):
        return {"codigo": None, "descripcion": None, "confianza": "nula",
                "justificacion": "El modelo no devolvió un objeto JSON."}

    codigo = respuesta.get("codigo")
    if codigo is None:
        return {"codigo": None, "descripcion": None,
                "confianza": "nula",
                "justificacion": respuesta.get("justificacion")
                or "El modelo no encontró ningún candidato adecuado."}

    # --- validación anti-alucinación ------------------------------------- #
    permitidos = {c["codigo"]: c["descripcion"] for c in candidatos}
    codigo = str(codigo).strip().upper()
    if codigo not in permitidos:
        logger.warning("El modelo devolvió %r, que no estaba en la shortlist de %r",
                       codigo, entidad)
        return {
            "codigo": None,
            "descripcion": None,
            "confianza": "nula",
            "justificacion": (
                f"Descartado: el modelo propuso '{codigo}', que no figura entre "
                f"los {len(candidatos)} candidatos."
            ),
            "codigo_descartado": codigo,
        }

    confianza = str(respuesta.get("confianza", "")).strip().lower()
    if confianza not in ("alta", "media", "baja"):
        confianza = "baja"

    return {
        "codigo": codigo,
        "descripcion": permitidos[codigo],
        "confianza": confianza,
        "justificacion": respuesta.get("justificacion"),
    }


def ejecutar(datos: dict,
             *,
             campo_candidatos: str = "candidatos",
             campo_salida: str = "codificacion",
             usar_dask: bool = True) -> dict:
    """Asigna el código definitivo a cada procedimiento con shortlist."""
    raw = datos.get("_raw_texts", {})

    pendientes = []
    for seccion, _categoria, item in iterar_entidades(datos, ("proc",)):
        pendientes.append((item, seccion))

    if not pendientes:
        logger.info("No hay procedimientos que codificar")
        return datos

    def trabajo(item: dict, seccion: str) -> dict:
        return codificar_uno(
            item.get("entity", ""),
            item.get("metadata"),
            item.get(campo_candidatos) or [],
            contexto=raw.get(seccion, "") or "",
        )

    if usar_dask:
        try:
            import dask
            tareas = [dask.delayed(trabajo)(i, s) for i, s in pendientes]
            resultados = list(dask.compute(*tareas))
        except ImportError:
            logger.warning("Dask no disponible; se procesa en serie")
            resultados = [trabajo(i, s) for i, s in pendientes]
    else:
        resultados = [trabajo(i, s) for i, s in pendientes]

    asignados = 0
    for (item, _), resultado in zip(pendientes, resultados):
        item[campo_salida] = resultado
        if resultado.get("codigo"):
            asignados += 1

    logger.info("Códigos asignados: %d de %d procedimientos", asignados, len(pendientes))
    return datos
