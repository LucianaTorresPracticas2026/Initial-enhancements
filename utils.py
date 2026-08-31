"""Utilidades de recorrido del documento, sin dependencias pesadas.

Vive aparte de `ner.py` a propósito: las fases deterministas (siglas, cie10)
necesitan recorrer entidades, pero no deben arrastrar el handler del NER ni,
con él, dask y requests. Así los módulos 3 y 4 se pueden importar y testear
en un entorno mínimo con solo pandas.
"""
from __future__ import annotations

from typing import Iterator

from . import config


def iterar_entidades(doc: dict,
                     categorias: tuple[str, ...] = ("diag", "proc")
                     ) -> Iterator[tuple[str, str, dict]]:
    """Genera (seccion, categoria, entidad) sobre todo el documento."""
    for seccion in config.SECCIONES:
        bloque = doc.get(seccion)
        if not isinstance(bloque, dict):
            continue
        for categoria in categorias:
            for item in bloque.get(categoria, []) or []:
                if isinstance(item, dict):
                    yield seccion, categoria, item


def contar(doc: dict) -> dict[str, int]:
    """Cuántas entidades hay por categoría."""
    conteo = {"diag": 0, "proc": 0, "morph": 0}
    for _, categoria, _ in iterar_entidades(doc, ("diag", "proc", "morph")):
        conteo[categoria] += 1
    return conteo
