"""F3 · Resolución de siglas contra el catálogo de servicios.

Reexporta la lógica de `SiglasServicio.py` (que ya recorre el JSON anidado y
sabe separar la sigla del texto descriptivo) y añade una API en memoria para
no tener que pasar por disco entre fases del pipeline.

El catálogo se carga una sola vez y se cachea: son 602 filas que se consultan
una vez por entidad.

Esta fase es determinista y no llama al LLM. Tampoco desambigua: si "DM"
corresponde a cinco entradas distintas, devuelve las cinco. Desambiguar es
trabajo de la fase 5, que sí tiene el contexto clínico.
"""
from __future__ import annotations

import importlib.util
import logging
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import config, matching

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Carga de SiglasServicio.py, que vive fuera del paquete
# --------------------------------------------------------------------------- #
_RUTA = config.RUTA_SIGLAS_SERVICIO


def _cargar_modulo():
    if not _RUTA.exists():
        raise FileNotFoundError(
            f"No se encontró SiglasServicio.py en {_RUTA}. "
            "Es la implementación de referencia de esta fase."
        )
    spec = importlib.util.spec_from_file_location("SiglasServicio", _RUTA)
    modulo = importlib.util.module_from_spec(spec)
    sys.modules["SiglasServicio"] = modulo
    spec.loader.exec_module(modulo)
    return modulo


_ss = _cargar_modulo()

# Reexportamos las funciones que usan otros módulos

normalizar = _ss.normalizar
parece_sigla = _ss.parece_sigla
extraer_siglas = _ss.extraer_siglas
es_afirmativo = _ss.es_afirmativo
recolectar_entidades = _ss.recolectar_entidades
buscar_matches = _ss.buscar_matches


# --------------------------------------------------------------------------- #
# Catálogo
# --------------------------------------------------------------------------- #
def _fila_cabecera(crudo, columna: str, max_filas: int = 15) -> int:
    """Localiza la fila que hace de cabecera buscando el nombre de la columna.

    El libro tiene un preámbulo con el título y filas en blanco cuyo número
    ha cambiado ya una vez. Detectarlo es más robusto que fijar un índice.
    """
    objetivo = normalizar(columna)
    for i in range(min(max_filas, len(crudo))):
        valores = [normalizar(v) for v in crudo.iloc[i].tolist()]
        if objetivo in valores:
            return i
    logger.warning("No se localizó la cabecera '%s'; se usa la fila %d por defecto",
                   columna, config.EXCEL_SIGLAS_HEADER)
    return config.EXCEL_SIGLAS_HEADER


@lru_cache(maxsize=4)
def cargar_catalogo(ruta: str | None = None,
                    hojas: tuple[str, ...] | None = None,
                    columna: str = config.EXCEL_SIGLAS_COLUMNA):
    """Carga y cachea el catálogo de siglas. Devuelve (filas, nombre_columna).

    No usa `SiglasServicio.cargar_excel` porque el libro dejó de tener una
    sola hoja con las cabeceras en la primera fila. Ahora reparte las siglas
    en dos hojas, con dos filas de preámbulo y una primera columna vacía, así
    que la carga se hace aquí y se entrega en el mismo formato que espera
    `buscar_matches`: lista de (fila_dict, clave_normalizada).
    """
    import pandas as pd

    destino = Path(ruta) if ruta else config.EXCEL_SIGLAS
    if not destino.exists():
        raise FileNotFoundError(
            f"No se encontró el Excel de siglas en {destino}. "
            "Ajusta config.EXCEL_SIGLAS."
        )

    libro = pd.ExcelFile(destino)
    objetivo = list(hojas) if hojas else config.EXCEL_SIGLAS_HOJAS
    # solo las hojas que existan de verdad, para tolerar renombrados
    presentes = [h for h in objetivo if h in libro.sheet_names]
    if not presentes:
        presentes = [h for h in libro.sheet_names if "sigla" in h.lower()]
    if not presentes:
        raise ValueError(
            f"No se encontró ninguna hoja de siglas en {destino.name}. "
            f"Hojas disponibles: {libro.sheet_names}"
        )

    trozos = []
    for hoja in presentes:
        crudo = libro.parse(hoja, header=None)
        fila_cab = _fila_cabecera(crudo, columna)
        df = libro.parse(hoja, header=fila_cab)
        df = df.dropna(axis=1, how="all")                 # columnas vacías
        df.columns = [str(c).strip() for c in df.columns]
        trozos.append(df)
        logger.debug("Hoja '%s': cabecera en fila %d, %d filas",
                     hoja, fila_cab, len(df))

    df = pd.concat(trozos, ignore_index=True)

    nombre = next((c for c in df.columns
                   if normalizar(c) == normalizar(columna)), None)
    if nombre is None:
        raise ValueError(
            f"No se encontró la columna '{columna}' en {destino.name}. "
            f"Columnas: {list(df.columns)}"
        )

    df = df[df[nombre].notna()]
    filas = [{k: _ss.limpiar_valor(v) for k, v in fila.items()}
             for fila in df.to_dict("records")]
    claves = [normalizar(f.get(nombre)) for f in filas]

    logger.info("Catálogo de siglas: %d filas de %d hoja(s), columna '%s'",
                len(filas), len(presentes), nombre)
    return list(zip(filas, claves)), nombre


# --------------------------------------------------------------------------- #
# API en memoria
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=2)
def cargar_servicios(ruta: str | None = None) -> dict[int, str]:
    """Maestro ID_servicio -> nombre, para cruzarlo con `data['service']`."""
    import pandas as pd

    destino = Path(ruta) if ruta else config.CSV_SERVICIOS
    if not destino.exists():
        logger.warning("No se encontró %s; no se podrá filtrar por servicio", destino)
        return {}
    df = pd.read_csv(destino)
    df.columns = [str(c).strip() for c in df.columns]
    mapa = {int(r["ID_servicio"]): str(r["Servicio"]).strip()
            for _, r in df.iterrows()
            if pd.notna(r.get("ID_servicio")) and pd.notna(r.get("Servicio"))}
    logger.info("Maestro de servicios: %d entradas", len(mapa))
    return mapa


def _marcar_servicio(coincidencias, servicio: str | None) -> None:
    """Anota en cada coincidencia si es compatible con el servicio del episodio.

    No descarta nada: solo marca y reordena. El 25% de las siglas del catálogo
    son ambiguas, y medido sobre los datos reales el servicio las separa por
    completo en el 31% de los casos y parcialmente en otro 16%. En el resto no
    ayuda, así que eliminar por servicio sería destructivo sin ser fiable.
    """
    if not servicio:
        return
    objetivo = matching.normalizar(servicio)
    for c in coincidencias:
        servicios = [matching.normalizar(c.fila.get(f"Servicio {i}"))
                     for i in (1, 2, 3)]
        servicios = [s for s in servicios if s]
        c.servicio_compatible = any(objetivo in s or s in objetivo
                                    for s in servicios) if servicios else None


def ejecutar(datos: Any,
             *,
             ruta_excel: str | None = None,
             hojas: tuple[str, ...] | None = None,
             columna: str = config.EXCEL_SIGLAS_COLUMNA,
             campo_salida: str = "matches",
             campo_detalle: str = "matches_detalle",
             solo_exactos: bool = False,
             usar_servicio: bool = True) -> Any:
    """Enriquece con siglas el dict del pipeline, sin tocar disco.

    Recorre las entidades con `metadata.initials` afirmativo, extrae las
    siglas de su `entity` y las empareja contra el catálogo con la jerarquía
    de niveles de `matching.py`.

    Escribe dos campos por entidad:
      - `matches`: las filas del catálogo, como siempre (compatible con lo
        que ya consuma este formato), ordenadas de más a menos probable.
      - `matches_detalle`: la misma información con nivel de coincidencia,
        puntuación y compatibilidad con el servicio del episodio.
    """
    filas, _ = cargar_catalogo(ruta_excel, hojas, columna)

    servicio = None
    if usar_servicio:
        id_servicio = datos.get("service") if isinstance(datos, dict) else None
        if isinstance(id_servicio, (int, float)):
            servicio = cargar_servicios().get(int(id_servicio))
            if servicio:
                logger.info("Servicio del episodio: %s (id %s)", servicio, id_servicio)
            else:
                logger.warning("El id de servicio %s no está en el maestro", id_servicio)

    entidades = recolectar_entidades(datos)
    con_siglas = 0

    for ent in entidades:
        meta = ent.get("metadata")
        if not isinstance(meta, dict) or not es_afirmativo(meta.get("initials")):
            continue

        encontradas = extraer_siglas(ent.get("entity"))
        coincidencias = matching.emparejar(encontradas, filas,
                                           solo_exactos=solo_exactos)
        _marcar_servicio(coincidencias, servicio)

        # las compatibles con el servicio primero, después por puntuación
        coincidencias.sort(key=lambda c: (c.servicio_compatible is not True, -c.score))

        ent[campo_salida] = [c.fila for c in coincidencias]
        ent[campo_detalle] = [c.a_dict() for c in coincidencias]
        if coincidencias:
            con_siglas += 1

    logger.info("Siglas resueltas en %d de %d entidades", con_siglas, len(entidades))
    return datos


def resumen(datos: Any, campo_detalle: str = "matches_detalle") -> list[dict]:
    """Lista compacta de qué sigla se resolvió en qué, para inspección rápida."""
    salida = []
    for ent in recolectar_entidades(datos):
        detalle = ent.get(campo_detalle) or []
        if not detalle:
            continue
        salida.append({
            "entity": ent.get("entity"),
            "siglas": extraer_siglas(ent.get("entity")),
            "n_matches": len(detalle),
            "nivel": detalle[0].get("nivel"),
            "compatibles": sum(1 for d in detalle
                               if d.get("servicio_compatible") is True),
            "descripciones": [d.get("descripcion") for d in detalle],
        })
    return salida
