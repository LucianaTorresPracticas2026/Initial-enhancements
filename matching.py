"""Emparejamiento de siglas contra el catálogo, con puntuación por niveles.

Sustituye al match binario por substring de `SiglasServicio.buscar_matches`,
que sobre el catálogo real (2.798 filas) resultó ser ruido en su mayor parte:
12 siglas de prueba producían 158 coincidencias, de las que ~140 eran falsas.

La estrategia tiene tres piezas:

1. **Niveles de coincidencia.** No todo match vale lo mismo. Que la sigla
   buscada empiece por la del catálogo (DM2 → DM, IAMEST → IAM) es
   informativo; que la contenga por el medio (CPAP → AP) casi nunca lo es.

2. **Solo el mejor nivel.** Si hay coincidencias exactas, no se devuelven las
   aproximadas. Esto es lo que elimina el grueso del ruido: TAC tiene entrada
   propia, así que no hace falta ofrecer también TA.

3. **Longitud mínima según el nivel.** Las siglas de 1 y 2 caracteres (825 de
   las 2.798 del catálogo) generan casi todo el ruido, así que solo se admiten
   por coincidencia exacta.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable

# --------------------------------------------------------------------------- #
# Niveles
# --------------------------------------------------------------------------- #
EXACTO = "exacto"
PREFIJO = "prefijo"          # la buscada empieza por la del catálogo: DM2 → DM
EXTENSION = "extension"      # la del catálogo empieza por la buscada: RTU → RTUP
INFIJO = "infijo"            # contenida por el medio: CPAP → AP  (casi siempre ruido)

PUNTUACION = {EXACTO: 1.0, PREFIJO: 0.8, EXTENSION: 0.6, INFIJO: 0.3}
ORDEN = [EXACTO, PREFIJO, EXTENSION, INFIJO]

# Longitud mínima de la sigla del catálogo para admitirse en cada nivel
MIN_LARGO = {EXACTO: 1, PREFIJO: 2, EXTENSION: 3, INFIJO: 4}


def normalizar(texto: Any) -> str:
    """Minúsculas, sin acentos, sin puntos ni espacios."""
    if texto is None:
        return ""
    s = str(texto).strip().lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[.\s\-]", "", s)
    return s


@dataclass
class Coincidencia:
    """Una fila del catálogo que empareja con una sigla, con su puntuación."""
    fila: dict
    sigla_buscada: str
    sigla_catalogo: str
    nivel: str
    score: float
    servicio_compatible: bool | None = None

    def a_dict(self) -> dict:
        return {
            "sigla_buscada": self.sigla_buscada,
            "sigla_catalogo": self.sigla_catalogo,
            "descripcion": self.fila.get("Descripción"),
            "servicios": [self.fila.get(f"Servicio {i}") for i in (1, 2, 3)
                          if self.fila.get(f"Servicio {i}")],
            "nivel": self.nivel,
            "score": round(self.score, 3),
            "servicio_compatible": self.servicio_compatible,
        }


# --------------------------------------------------------------------------- #
def clasificar(buscada: str, catalogo: str) -> tuple[str, float] | None:
    """Determina el nivel de coincidencia entre dos siglas normalizadas.

    Devuelve (nivel, score) o None si no hay coincidencia admisible.
    """
    if not buscada or not catalogo:
        return None

    if buscada == catalogo:
        return EXACTO, PUNTUACION[EXACTO]

    if len(catalogo) < MIN_LARGO[PREFIJO]:
        # las siglas de 1 carácter solo valen por coincidencia exacta
        return None

    if buscada.startswith(catalogo) and len(catalogo) >= MIN_LARGO[PREFIJO]:
        # penaliza según cuánto sobra: DM2→DM (sobra 1) vale más que ABCDE→AB
        exceso = len(buscada) - len(catalogo)
        return PREFIJO, PUNTUACION[PREFIJO] * (0.9 ** (exceso - 1))

    if catalogo.startswith(buscada) and len(buscada) >= MIN_LARGO[EXTENSION]:
        exceso = len(catalogo) - len(buscada)
        return EXTENSION, PUNTUACION[EXTENSION] * (0.9 ** (exceso - 1))

    if catalogo in buscada and len(catalogo) >= MIN_LARGO[INFIJO]:
        return INFIJO, PUNTUACION[INFIJO]

    return None


def emparejar(siglas: Iterable[str],
              filas: list[tuple[dict, str]],
              *,
              solo_mejor_nivel: bool = True,
              solo_exactos: bool = False) -> list[Coincidencia]:
    """Empareja una lista de siglas contra el catálogo.

    Args:
        siglas: siglas extraídas de la entidad.
        filas: catálogo como lista de (fila, sigla_normalizada).
        solo_mejor_nivel: si hay coincidencias exactas, descarta las
            aproximadas. Es lo que quita el grueso del ruido.
        solo_exactos: desactiva por completo el match aproximado.

    Returns:
        Lista de Coincidencia ordenada por score descendente, sin filas
        repetidas.
    """
    encontradas: dict[int, Coincidencia] = {}

    for sigla in siglas:
        objetivo = normalizar(sigla)
        if not objetivo:
            continue
        for i, (fila, clave) in enumerate(filas):
            if not clave:
                continue
            resultado = clasificar(objetivo, clave)
            if resultado is None:
                continue
            nivel, score = resultado
            if solo_exactos and nivel != EXACTO:
                continue
            previa = encontradas.get(i)
            if previa is None or score > previa.score:
                encontradas[i] = Coincidencia(
                    fila=fila, sigla_buscada=sigla,
                    sigla_catalogo=fila.get("Sigla") or clave,
                    nivel=nivel, score=score,
                )

    coincidencias = list(encontradas.values())
    if not coincidencias:
        return []

    if solo_mejor_nivel:
        # 1. se conserva únicamente el nivel más alto que haya aparecido
        mejor = min(ORDEN.index(c.nivel) for c in coincidencias)
        coincidencias = [c for c in coincidencias if ORDEN.index(c.nivel) == mejor]

        # 2. dentro de un nivel aproximado, solo la coincidencia más larga.
        # Sin esto, CPAP dispara sobre CPA, CP y C a la vez, y de ellas solo
        # la más larga tiene alguna posibilidad de ser la correcta.
        if ORDEN[mejor] != EXACTO:
            largo_max = max(len(normalizar(c.sigla_catalogo)) for c in coincidencias)
            coincidencias = [c for c in coincidencias
                             if len(normalizar(c.sigla_catalogo)) == largo_max]

    coincidencias.sort(key=lambda c: (-c.score, c.sigla_catalogo or ""))
    return coincidencias
