"""Orquestador del pipeline de codificación clínica.

Encadena las cinco fases sobre un mismo documento. Ninguna fase reescribe lo
que produjo la anterior: solo añade claves, de modo que el resultado se puede
inspeccionar tras cualquier paso.

Uso típico:

    from pipeline import pipeline
    salida = pipeline.run(data)

O desde terminal:

    python -m pipeline.pipeline entrada.json -o salida.json
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from . import cie10, coding, config, metadata, ner, siglas

logger = logging.getLogger(__name__)

FASES = ("ner", "metadata", "siglas", "cie10", "coding")


def configurar_logging(nivel: int = logging.INFO) -> None:
    logging.basicConfig(
        level=nivel,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )


def run(data: dict,
        *,
        hasta: str = "coding",
        usar_dask: bool = True,
        vllm_url: str = "",
        llm_type: str = "vllm",
        requerir_token: bool = True) -> dict:
    """Ejecuta el pipeline completo o hasta la fase indicada.

    Args:
        data: dict del front con las secciones `text*`.
        hasta: última fase a ejecutar ('ner', 'metadata', 'siglas', 'cie10',
            'coding'). Útil para depurar sin gastar llamadas al LLM.
        usar_dask: paraleliza las fases 2 y 5.
        requerir_token: ponlo a False si solo vas a ejecutar fases
            deterministas sobre un JSON ya procesado.

    Returns:
        El documento consolidado.
    """
    if hasta not in FASES:
        raise ValueError(f"'hasta' debe ser una de {FASES}, no {hasta!r}")
    limite = FASES.index(hasta)

    # Solo se exige token si alguna fase con LLM va a ejecutarse.
    necesita_llm = limite >= FASES.index("ner")
    config.cargar_entorno(requerir_token=requerir_token and necesita_llm)

    doc = copy.deepcopy(data)
    tiempos: dict[str, float] = {}

    def cronometrar(nombre: str, fn):
        t0 = time.perf_counter()
        resultado = fn()
        tiempos[nombre] = round(time.perf_counter() - t0, 2)
        logger.info("Fase '%s' completada en %.2fs", nombre, tiempos[nombre])
        return resultado

    # F1 — NER
    doc = cronometrar("ner", lambda: ner.ejecutar(doc, vllm_url=vllm_url,
                                                  llm_type=llm_type))
    logger.info("Entidades detectadas: %s", ner.contar(doc))
    if limite == 0:
        doc["_tiempos"] = tiempos
        return doc

    # F2 — metadatos
    doc = cronometrar("metadata", lambda: metadata.ejecutar(doc, usar_dask=usar_dask))
    if limite == 1:
        doc["_tiempos"] = tiempos
        return doc

    # F3 — siglas
    doc = cronometrar("siglas", lambda: siglas.ejecutar(doc))
    if limite == 2:
        doc["_tiempos"] = tiempos
        return doc

    # F4 — shortlist CIE-10
    doc = cronometrar("cie10", lambda: cie10.ejecutar(doc))
    if limite == 3:
        doc["_tiempos"] = tiempos
        return doc

    # F5 — código final
    doc = cronometrar("coding", lambda: coding.ejecutar(doc, usar_dask=usar_dask))
    doc["_tiempos"] = tiempos
    return doc


def run_deterministas(doc: dict) -> dict:
    """Solo las fases 3 y 4, sobre un documento que ya tiene metadatos.

    Sirve para iterar los diccionarios de mapeo de cie10.py sin gastar una
    sola llamada al LLM.
    """
    doc = copy.deepcopy(doc)
    doc = siglas.ejecutar(doc)
    return cie10.ejecutar(doc)


# --------------------------------------------------------------------------- #
# Resumen legible
# --------------------------------------------------------------------------- #
def resumir(doc: dict) -> str:
    """Vista compacta del resultado, para revisar de un vistazo."""
    lineas: list[str] = []
    for seccion, categoria, item in ner.iterar_entidades(doc, ("diag", "proc")):
        meta = item.get("metadata") or {}
        cod = (item.get("codificacion") or {}).get("codigo")
        matches = item.get("matches") or []
        cand = item.get("candidatos") or []
        lineas.append(
            f"[{categoria}] {item.get('entity')}\n"
            f"     sección: {seccion}\n"
            f"     site={meta.get('site')!r} lat={meta.get('laterality')!r} "
            f"temporal={meta.get('temporal_state')!r} initials={meta.get('initials')!r}\n"
            f"     siglas: {len(matches)} | candidatos: {len(cand)} | código: {cod}"
        )
    return "\n".join(lineas) if lineas else "(sin entidades)"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(
        description="Pipeline de codificación clínica: NER → metadatos → siglas "
                    "→ shortlist CIE-10 → código."
    )
    p.add_argument("entrada", type=Path, help="JSON con el 'data' del front")
    p.add_argument("-o", "--salida", type=Path, help="JSON de salida (por defecto stdout)")
    p.add_argument("--hasta", default="coding", choices=FASES,
                   help="última fase a ejecutar")
    p.add_argument("--sin-dask", action="store_true", help="procesa en serie")
    p.add_argument("--resumen", action="store_true",
                   help="imprime el resumen legible en vez del JSON")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()

    configurar_logging(logging.DEBUG if args.verbose else logging.INFO)

    data = json.loads(args.entrada.read_text(encoding="utf-8"))
    doc = run(data, hasta=args.hasta, usar_dask=not args.sin_dask)

    if args.resumen:
        print(resumir(doc))
        return

    texto = json.dumps(doc, ensure_ascii=False, indent=2, default=str)
    if args.salida:
        args.salida.write_text(texto, encoding="utf-8")
        print(f"Escrito: {args.salida}", file=sys.stderr)
    else:
        print(texto)


if __name__ == "__main__":
    main()
