"""F4 · Shortlist de códigos CIE-10-PCS para procedimientos.

El catálogo tiene ~79.000 códigos de 7 dígitos con las 16 columnas ya
desglosadas. Esta fase usa los metadatos de la fase 2 para filtrar por
columnas y dejar una lista corta de candidatos que quepa en un prompt.

Medido sobre el caso "artroplastia total de cadera izquierda":

    catálogo completo ................ 78.948
    + sistema (extremidades inf.) .... 14.884
    + localización contiene 'cadera' ..... 392
    + tipo 'sustitución' .................. 70
    + lateralidad 'izquierda' ............. ~35

El objetivo del diseño es que el LLM pase de *generar* un código de memoria
(donde alucina) a *seleccionar* uno de una lista cerrada (donde se puede
verificar).

Fase determinista: no llama al LLM y se puede testear por completo.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from . import config
from .utils import iterar_entidades

logger = logging.getLogger(__name__)

COLUMNAS_SALIDA = ["codigo", "descripcion", "seccion_nombre", "sistema_nombre",
                   "tipo_nombre", "localizacion_nombre", "abordaje_nombre"]


# --------------------------------------------------------------------------- #
# Normalización
# --------------------------------------------------------------------------- #
def normalizar(texto: Any) -> str:
    """Minúsculas, sin acentos, sin puntuación redundante, espacios colapsados."""
    if texto is None or (isinstance(texto, float) and pd.isna(texto)):
        return ""
    s = str(texto).strip().lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[.,;:()\[\]]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# --------------------------------------------------------------------------- #
# Diccionarios de mapeo
# --------------------------------------------------------------------------- #
# site (órgano) -> fragmento del sistema_nombre del catálogo.
# El catálogo tiene 31 sistemas; aquí solo hace falta un fragmento que los
# identifique de forma inequívoca al normalizar.
SITIO_A_SISTEMA: dict[str, str] = {
    # nervioso
    "cerebro": "nervioso central", "craneo": "nervioso central",
    "meninges": "nervioso central", "medula espinal": "nervioso central",
    "nervio": "nervioso periferico",
    # circulatorio
    "corazon": "corazon y grandes vasos", "coronaria": "corazon y grandes vasos",
    "arteria": "arterias", "vena": "venas", "aorta": "corazon y grandes vasos",
    # respiratorio
    "pulmon": "respiratorio", "bronquio": "respiratorio",
    "traquea": "respiratorio", "pleura": "respiratorio",
    "sistema respiratorio": "respiratorio",
    # digestivo
    "estomago": "gastrointestinal", "intestino": "gastrointestinal",
    "colon": "gastrointestinal", "apendice": "gastrointestinal",
    "esofago": "gastrointestinal", "recto": "gastrointestinal",
    "higado": "hepatobiliar", "vesicula": "hepatobiliar",
    "pancreas": "hepatobiliar",
    # urinario y genital
    "rinon": "urinario", "vejiga": "urinario", "uretra": "urinario",
    "ureter": "urinario",
    "prostata": "genital masculino", "testiculo": "genital masculino",
    "escroto": "genital masculino", "pene": "genital masculino",
    "utero": "genital femenino", "ovario": "genital femenino",
    "vagina": "genital femenino", "mama": "mama",
    # sentidos
    "ojo": "ojo", "retina": "ojo", "cornea": "ojo", "cristalino": "ojo",
    "oido": "oido", "nariz": "oido", "seno paranasal": "oido",
    # musculoesquelético
    "cadera": "articulaciones inferiores", "rodilla": "articulaciones inferiores",
    "tobillo": "articulaciones inferiores", "hombro": "articulaciones superiores",
    "codo": "articulaciones superiores", "muneca": "articulaciones superiores",
    "femur": "huesos inferiores", "tibia": "huesos inferiores",
    "perone": "huesos inferiores", "maleolo": "huesos inferiores",
    "peroneo": "huesos inferiores",
    "humero": "huesos superiores", "radio": "huesos superiores",
    "cubito": "huesos superiores", "costilla": "huesos superiores",
    "vertebra": "huesos superiores", "columna": "articulaciones superiores",
    "ligamento": "articulaciones inferiores",
    # otros
    "piel": "piel y mama", "tiroides": "endocrino",
    "bazo": "linfatico y hematico", "ganglio": "linfatico y hematico",
}

# Verbo o sustantivo del procedimiento -> fragmento de tipo_nombre (raíz operatoria).
# El catálogo tiene 108 raíces. Este es el eslabón más frágil del mapeo y hay
# que iterarlo con los casos de prueba.
VERBO_A_RAIZ: dict[str, str] = {
    "artroplastia": "sustitucion", "protesis": "sustitucion",
    "reemplazo": "sustitucion", "sustitucion": "sustitucion",
    "reseccion": "escision", "escision": "escision", "exeresis": "escision",
    "biopsia": "escision", "lobectomia": "escision", "mastectomia": "escision",
    "apendicectomia": "escision", "colecistectomia": "escision",
    "extirpacion": "extirpacion", "extraccion": "extraccion",
    "amputacion": "amputacion",
    "drenaje": "drenaje", "toracostomia": "drenaje", "paracentesis": "drenaje",
    "dilatacion": "dilatacion", "angioplastia": "dilatacion",
    "actp": "dilatacion",
    "derivacion": "derivacion", "bypass": "derivacion",
    "insercion": "insercion", "stent": "insercion", "implante": "insercion",
    "colocacion": "insercion", "cateter": "insercion",
    "reparacion": "reparacion", "herniorrafia": "reparacion",
    "ligamentoplastia": "reparacion", "reconstruccion": "reparacion",
    "osteosintesis": "reposicion", "rafi": "reposicion",
    "reduccion": "reposicion", "fijacion": "reposicion",
    "fusion": "fusion", "artrodesis": "fusion",
    "inspeccion": "inspeccion", "endoscopia": "inspeccion",
    "cistoscopia": "inspeccion", "laparoscopia": "inspeccion",
    "destruccion": "destruccion", "ablacion": "destruccion",
    "criopexia": "destruccion", "fotocoagulacion": "destruccion",
    "division": "division", "seccion": "division",
    "oclusion": "oclusion", "embolizacion": "oclusion",
    "liberacion": "liberacion",
    "transferencia": "transferencia", "trasplante": "trasplante",
    "vitrectomia": "escision", "cesarea": "extraccion",
    "rtu": "escision", "resecion": "escision",
    "control": "control", "revision": "revision",
    "irrigacion": "irrigacion", "transfusion": "transfusion",
    "cerclaje": "reparacion",
}

# Palabras del texto -> abordaje del catálogo (8 valores).
TEXTO_A_ABORDAJE: dict[str, str] = {
    "abierta": "abierto", "abierto": "abierto",
    "laparoscopica": "endoscopico percutaneo",
    "laparoscopico": "endoscopico percutaneo",
    "artroscopica": "endoscopico percutaneo",
    "artroscopico": "endoscopico percutaneo",
    "toracoscopica": "endoscopico percutaneo",
    "endoscopica": "orificio natural o artificial endoscopico",
    "endoscopico": "orificio natural o artificial endoscopico",
    "percutanea": "percutaneo", "percutaneo": "percutaneo",
    "transluminal": "percutaneo",
    "externa": "externo", "externo": "externo",
    "transuretral": "orificio natural o artificial",
    "transvaginal": "orificio natural o artificial",
    "rtu": "orificio natural o artificial",
}

LATERALIDAD_A_TEXTO = {
    "izquierdo": "izquierda",
    "derecho": "derecha",
}


# --------------------------------------------------------------------------- #
# Catálogo
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=2)
def cargar_catalogo(ruta: str | None = None) -> pd.DataFrame:
    """Carga el catálogo y añade columnas normalizadas para filtrar.

    Se cachea porque son ~79.000 filas y normalizar cuesta unos segundos.
    """
    destino = Path(ruta) if ruta else config.CATALOGO_PROC
    if not destino.exists():
        raise FileNotFoundError(f"No se encontró el catálogo en {destino}")

    df = pd.read_excel(destino, sheet_name=config.CATALOGO_PROC_HOJA)
    df["codigo"] = df["codigo"].astype(str)
    for col in ("descripcion", "sistema_nombre", "tipo_nombre",
                "localizacion_nombre", "abordaje_nombre", "seccion_nombre"):
        df[f"_{col}"] = df[col].map(normalizar)

    logger.info("Catálogo CIE-10-PCS: %d códigos", len(df))
    return df


# --------------------------------------------------------------------------- #
# Traducción de metadatos a filtros
# --------------------------------------------------------------------------- #
def inferir_sistema(site: str | None) -> str | None:
    """Deduce el fragmento de sistema_nombre a partir del site del metadato."""
    s = normalizar(site)
    if not s:
        return None
    for clave, sistema in SITIO_A_SISTEMA.items():
        if clave in s or s in clave:
            return sistema
    return None


def inferir_raiz(entidad: str) -> str | None:
    """Deduce la raíz operatoria (tipo_nombre) a partir del texto del procedimiento."""
    e = normalizar(entidad)
    if not e:
        return None
    # se prueba primero la coincidencia más larga, para que 'ligamentoplastia'
    # gane a 'plastia' si algún día se añade
    for clave in sorted(VERBO_A_RAIZ, key=len, reverse=True):
        if clave in e:
            return VERBO_A_RAIZ[clave]
    return None


def inferir_abordaje(entidad: str, contexto: str = "") -> str | None:
    """Deduce el abordaje a partir del texto de la entidad y su contexto."""
    texto = normalizar(f"{entidad} {contexto}")
    if not texto:
        return None
    for clave in sorted(TEXTO_A_ABORDAJE, key=len, reverse=True):
        if clave in texto:
            return TEXTO_A_ABORDAJE[clave]
    return None


# --------------------------------------------------------------------------- #
# Filtrado
# --------------------------------------------------------------------------- #
def _aplicar(df: pd.DataFrame, columna: str, valor: str | None) -> pd.DataFrame:
    if not valor:
        return df
    return df[df[columna].str.contains(re.escape(valor), na=False)]


def _similitud(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def shortlist(entidad: str,
              metadata: dict | None,
              *,
              contexto: str = "",
              sexo_biologico: bool | None = None,
              df: pd.DataFrame | None = None,
              max_candidatos: int = config.MAX_CANDIDATOS) -> dict:
    """Devuelve los códigos candidatos para un procedimiento.

    Los filtros se aplican en orden decreciente de fiabilidad y, si la
    intersección se queda vacía, se van soltando en orden inverso. Nunca se
    devuelve una lista vacía sin haber intentado ensanchar.

    Returns:
        dict con 'candidatos', los 'filtros' que quedaron aplicados y la
        'traza' de cuántos códigos sobrevivieron a cada paso.
    """
    catalogo = cargar_catalogo() if df is None else df
    meta = metadata or {}

    sistema = inferir_sistema(meta.get("site"))
    raiz = inferir_raiz(entidad)
    abordaje = inferir_abordaje(entidad, contexto)
    site_norm = normalizar(meta.get("site"))
    lateralidad = LATERALIDAD_A_TEXTO.get(meta.get("laterality"))

    traza: list[tuple[str, int]] = [("catalogo", len(catalogo))]
    base = catalogo

    # Sexo: descarta los códigos exclusivos del otro sexo.
    if sexo_biologico is True:
        base = base[base["mujer"].isna()]
        traza.append(("sexo", len(base)))
    elif sexo_biologico is False:
        base = base[base["hombre"].isna()]
        traza.append(("sexo", len(base)))

    # Filtros ordenados de más a menos fiable.
    pasos = [
        ("sistema", "_sistema_nombre", sistema),
        ("site", "_localizacion_nombre", site_norm),
        ("raiz", "_tipo_nombre", raiz),
        ("lateralidad", "_localizacion_nombre", lateralidad),
        ("abordaje", "_abordaje_nombre", abordaje),
    ]

    aplicados: dict[str, str] = {}
    actual = base
    for nombre, columna, valor in pasos:
        if not valor:
            continue
        siguiente = _aplicar(actual, columna, valor)
        if siguiente.empty:
            logger.debug("El filtro %s=%r vacía el resultado; se omite", nombre, valor)
            traza.append((f"{nombre} (omitido: vaciaba)", len(actual)))
            continue
        actual = siguiente
        aplicados[nombre] = valor
        traza.append((nombre, len(actual)))

    # Si no se pudo filtrar nada, se cae a búsqueda textual sobre la descripción.
    if len(actual) == len(base) and not aplicados:
        tokens = [t for t in normalizar(entidad).split() if len(t) > 3]
        for t in tokens[:2]:
            candidato = actual[actual["_descripcion"].str.contains(re.escape(t), na=False)]
            if not candidato.empty:
                actual = candidato
                aplicados.setdefault("texto", t)
                traza.append((f"texto:{t}", len(actual)))

    # Tope duro: se ordenan por parecido entre la entidad y la descripción.
    recortado = False
    if len(actual) > max_candidatos:
        objetivo = normalizar(entidad)
        puntuaciones = actual["_descripcion"].map(lambda d: _similitud(objetivo, d))
        actual = actual.assign(_score=puntuaciones).nlargest(max_candidatos, "_score")
        recortado = True
        traza.append((f"top-{max_candidatos} por similitud", len(actual)))

    candidatos = actual[COLUMNAS_SALIDA].to_dict("records")
    return {
        "candidatos": candidatos,
        "filtros": aplicados,
        "traza": traza,
        "recortado": recortado,
        "total_antes_de_recortar": int(len(actual)) if not recortado else None,
    }


# --------------------------------------------------------------------------- #
# Fase completa
# --------------------------------------------------------------------------- #
def ejecutar(datos: dict, *, campo_salida: str = "candidatos") -> dict:
    """Añade la shortlist a cada entidad de tipo 'proc'.

    Los diagnósticos se dejan intactos: todavía no hay catálogo de CIE-10-ES
    Diagnósticos desglosado con el que hacer lo mismo.
    """
    catalogo = cargar_catalogo()
    sexo = datos.get("biologicalSex")
    raw = datos.get("_raw_texts", {})
    n = 0

    for seccion, categoria, item in iterar_entidades(datos, ("proc",)):
        resultado = shortlist(
            item.get("entity", ""),
            item.get("metadata"),
            contexto=raw.get(seccion, "") or "",
            sexo_biologico=sexo if isinstance(sexo, bool) else None,
            df=catalogo,
        )
        item[campo_salida] = resultado["candidatos"]
        item["_shortlist_filtros"] = resultado["filtros"]
        n += 1
        logger.info("%s → %d candidatos (filtros: %s)",
                    item.get("entity"), len(resultado["candidatos"]),
                    resultado["filtros"] or "ninguno")

    logger.info("Shortlist calculada para %d procedimientos", n)
    return datos
