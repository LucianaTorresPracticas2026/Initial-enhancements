"""Informe de cobertura del catálogo de siglas.

Recorre uno o varios episodios ya procesados y separa las siglas detectadas
en tres grupos:

  - **resueltas**: tienen entrada exacta en el catálogo;
  - **aproximadas**: solo emparejan por prefijo, así que la sigla concreta no
    está y se está usando una más corta como sustituta;
  - **ausentes**: no emparejan con nada.

Los dos últimos grupos son el trabajo pendiente de quien mantiene el Excel.
Sobre el catálogo actual ya se sabe que faltan al menos CPAP, IAMEST y SatO2.

Uso:

    python -m pipeline.cobertura salida1.json salida2.json -o informe.csv
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from . import matching, siglas

logger = logging.getLogger(__name__)


def analizar(documentos: Iterable[dict]) -> dict:
    """Clasifica las siglas de un lote de episodios según su cobertura."""
    filas, _ = siglas.cargar_catalogo()

    resueltas: Counter = Counter()
    aproximadas: dict[str, set[str]] = defaultdict(set)
    ausentes: Counter = Counter()
    contexto: dict[str, set[str]] = defaultdict(set)
    n_entidades = 0

    for doc in documentos:
        for ent in siglas.recolectar_entidades(doc):
            nombre = ent.get("entity") or ""
            meta = ent.get("metadata")
            if not isinstance(meta, dict) or not siglas.es_afirmativo(meta.get("initials")):
                continue
            n_entidades += 1

            for sigla in siglas.extraer_siglas(nombre):
                contexto[sigla].add(nombre)
                coincidencias = matching.emparejar([sigla], filas)
                if not coincidencias:
                    ausentes[sigla] += 1
                elif coincidencias[0].nivel == matching.EXACTO:
                    resueltas[sigla] += 1
                else:
                    aproximadas[sigla].add(coincidencias[0].sigla_catalogo)

    total = len(resueltas) + len(aproximadas) + len(ausentes)
    return {
        "n_entidades_con_siglas": n_entidades,
        "n_siglas_distintas": total,
        "resueltas": dict(resueltas.most_common()),
        "aproximadas": {k: sorted(v) for k, v in aproximadas.items()},
        "ausentes": dict(ausentes.most_common()),
        "contexto": {k: sorted(v)[:3] for k, v in contexto.items()},
        "cobertura_exacta": round(100 * len(resueltas) / total, 1) if total else 0.0,
    }


def imprimir(informe: dict) -> None:
    print("=" * 72)
    print("INFORME DE COBERTURA DEL CATÁLOGO DE SIGLAS")
    print("=" * 72)
    print(f"  entidades con siglas ...... {informe['n_entidades_con_siglas']}")
    print(f"  siglas distintas .......... {informe['n_siglas_distintas']}")
    print(f"  cobertura exacta .......... {informe['cobertura_exacta']}%")

    if informe["aproximadas"]:
        print(f"\n  APROXIMADAS ({len(informe['aproximadas'])}) — la sigla exacta no está "
              "en el catálogo; se usa una más corta")
        for sigla, sustitutas in sorted(informe["aproximadas"].items()):
            ctx = informe["contexto"].get(sigla, [])
            print(f"    {sigla:10} → {', '.join(sustitutas):12} "
                  f"(en: {'; '.join(c[:40] for c in ctx[:2])})")

    if informe["ausentes"]:
        print(f"\n  AUSENTES ({len(informe['ausentes'])}) — sin ninguna coincidencia")
        for sigla, n in informe["ausentes"].items():
            ctx = informe["contexto"].get(sigla, [])
            print(f"    {sigla:10} ×{n:<3} (en: {'; '.join(c[:40] for c in ctx[:2])})")

    if not informe["aproximadas"] and not informe["ausentes"]:
        print("\n  Sin huecos: todas las siglas tienen entrada exacta.")


def a_csv(informe: dict, destino: Path) -> None:
    """Vuelca los huecos a CSV, listo para pasárselo a quien mantiene el Excel."""
    import csv

    with destino.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sigla", "estado", "sustituta_usada", "veces", "ejemplo_contexto"])
        for sigla, sustitutas in sorted(informe["aproximadas"].items()):
            ctx = informe["contexto"].get(sigla, [""])
            w.writerow([sigla, "aproximada", "|".join(sustitutas), "", ctx[0] if ctx else ""])
        for sigla, n in informe["ausentes"].items():
            ctx = informe["contexto"].get(sigla, [""])
            w.writerow([sigla, "ausente", "", n, ctx[0] if ctx else ""])
    print(f"\nEscrito: {destino}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("entradas", nargs="+", type=Path,
                   help="JSON(s) de salida del pipeline")
    p.add_argument("-o", "--salida", type=Path, help="CSV con los huecos detectados")
    args = p.parse_args()

    logging.basicConfig(level=logging.WARNING)

    documentos = []
    for ruta in args.entradas:
        contenido = json.loads(ruta.read_text(encoding="utf-8"))
        documentos.extend(contenido if isinstance(contenido, list) else [contenido])

    informe = analizar(documentos)
    imprimir(informe)
    if args.salida:
        a_csv(informe, args.salida)


if __name__ == "__main__":
    main()
