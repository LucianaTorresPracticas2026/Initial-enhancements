"""F2 · Extracción de metadatos clínicos.

Para cada entidad de tipo `diag` o `proc` se obtienen 13 metadatos de
vocabulario cerrado. La estrategia es:

  1. agrupar las entidades por (sección, categoría) — una llamada al LLM por
     grupo, no por entidad;
  2. validar la respuesta contra el vocabulario permitido;
  3. aplicar reglas deterministas de corrección;
  4. inyectar el resultado en el JSON del NER.

El campo 13, `initials`, es híbrido: lo propone el LLM y el código lo corrige
al alza si detecta una sigla evidente que el modelo pasó por alto.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from . import config, llm
from .siglas import parece_sigla

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #
PROMPT = """Eres un asistente especializado en la extracción de metadatos clínicos y \
codificación médica a partir de historias clínicas.

Recibirás un texto clínico y una LISTA de entidades médicas ya extraídas. Para cada \
entidad de la lista debes determinar sus metadatos según las reglas siguientes.

VALORES PERMITIDOS:

1. site: localización anatómica exacta, SIEMPRE en español (ej. "tibia", "uretra", \
"ojo", "retina", "pulmón"). null si no se menciona o no aplica. No puede ser una \
persona, rol familiar, institución ni entidad no anatómica.
   * REGLA ESTRICTA: indica solo la estructura u órgano base. PROHIBIDO incluir \
lateralidad aquí (NO "ojo derecho", sí "ojo"). La lateralidad va exclusivamente en \
el campo 'laterality'.

2. etiology: infeccioso | traumatico | metabolico | neoplasico | autoinmune | \
congenito | iatrogenico | toxico | idiopatico | desconocido
   * traumatico: SOLO con evidencia explícita de impacto mecánico externo, golpe, \
accidente, agresión o caída. PROHIBIDO para roturas por esfuerzo interno del propio \
paciente (desprendimiento de retina por esfuerzo, hernia por cargar peso → \
"desconocido" o "idiopatico").
   * infeccioso: causado por bacterias, virus, hongos o parásitos.
   * neoplasico: tumores benignos o malignos y cáncer.
   * idiopatico: causa primaria, esencial o propia (ej. hipertensión arterial esencial).
   * desconocido: por defecto si no se menciona ninguna causa.
   * REGLA CRÍTICA: JAMÁS uses "laboral" aquí.

3. certainty: confirmado | sospechado | descartado | incidental
   * Los antecedentes resueltos o tratados quirúrgicamente son siempre "confirmado".

4. temporal_state: activo | secuela | antecedente | desconocido
   * "activo" para el proceso actual en curso. "antecedente" para lo pasado ya \
resuelto o remoto. JAMÁS uses "cronico" aquí.

5. course: agudo | cronico | agudo_sobre_cronico | desconocido
   * "cronico" para patologías de larga evolución o degenerativas estables \
(hipertensión esencial, EPID).

6. laterality: izquierdo | derecho | bilateral | ninguno
   * "ninguno" si el texto no especifica. Nunca metas la lateralidad en 'site'.

7. external_cause: si | no
   * "si" solo con causa externa explícita (caída, accidente, agresión, quemadura, \
intoxicación, laboral, autolesión).

8. pregnancy: embarazada | postparto | parto | no_aplica
   * Solo si la entidad ocurre sobre una mujer embarazada, de parto o en postparto.
   * "parto" estrictamente si el texto dice "en curso de parto", "trabajo de parto" \
o dilatación activa.
   * "no_aplica" OBLIGATORIO si es antecedente histórico, si el paciente es varón, \
o si la entidad describe al recién nacido.

9. neonatal: si | no
   * "si" solo si ocurre sobre el cuerpo del recién nacido (distrés respiratorio \
neonatal, CPAP nasal).
   * "no" para todo lo que afecte a la madre, INCLUIDOS los procedimientos del parto \
(cesárea, preeclampsia, labetalol son de la madre).

10. severity_complications: leve | moderado | grave | no_especificado
    * Solo si se mencionan complicaciones. Si no, "no_especificado".

11. complication_present: si | no

12. post_surgical: si | no
    * "si" si la entidad es consecuencia directa de una cirugía previa.

13. initials: si | no
    * "si" si el texto de la entidad contiene alguna SIGLA o ABREVIATURA médica \
(ej. CPAP, HTA, DM2, RAFI, TC, ACTP, IAMEST, PSA, RTU).
    * "no" si está escrita íntegramente en palabras completas.

REGLAS DE COHERENCIA:
1. Si un campo no aplica o no hay información suficiente, usa "desconocido" o null \
según el vocabulario permitido.
2. Devuelve ÚNICAMENTE JSON válido, sin bloques markdown ni texto introductorio.
3. Para valores nulos usa el null nativo de JSON, jamás la cadena "null".
4. AUTOREVISIÓN antes de responder: valida que cada valor esté dentro de las opciones \
permitidas. Si 'temporal_state' es "activo", comprueba si la enfermedad es crónica \
(asma, hipertensión) para que 'course' sea "cronico".
5. Una entidad NUNCA puede tener 'pregnancy' distinto de "no_aplica" y a la vez \
'neonatal' = "si".
6. Toda entidad de la sección 'textBackground' es temporal_state: "antecedente".
7. SIMETRÍA ANATÓMICA: si un procedimiento está motivado por un diagnóstico del mismo \
párrafo, DEBE heredar exactamente su 'site' y su 'laterality'. Ejemplo: "rotura del \
ligamento cruzado de la rodilla izquierda, tratada mediante ligamentoplastia" → la \
ligamentoplastia lleva site "rodilla" y laterality "izquierdo". Nunca dejes un \
procedimiento con laterality "ninguno" si el órgano fue lateralizado en el diagnóstico \
que lo motivó.

FORMATO DE SALIDA
Un JSON plano donde cada llave es el nombre exacto de la entidad y su valor es una \
lista con los 13 valores en el orden indicado:

{{"disuria": ["uretra", "desconocido", "confirmado", "activo", "agudo", "ninguno", \
"no", "no_aplica", "no", "no_especificado", "no", "no", "no"]}}

TEXTO CLÍNICO:
{clinical_text}

SECCIÓN DE ORIGEN: {source_section}

ENTIDADES:
{entities}

Genera los metadatos correspondientes."""


# --------------------------------------------------------------------------- #
# Agrupación
# --------------------------------------------------------------------------- #
def agrupar(ner_output: dict) -> list[dict]:
    """Agrupa entidades por (sección, categoría) con su texto clínico.

    La morfología se excluye: no lleva metadatos asociados.
    """
    raw = ner_output.get("_raw_texts", {})
    grupos: dict[tuple[str, str], dict] = {}

    for seccion in config.SECCIONES:
        bloque = ner_output.get(seccion)
        if not isinstance(bloque, dict):
            continue
        for categoria in config.CATEGORIAS_CON_METADATOS:
            for item in bloque.get(categoria, []) or []:
                nombre = item.get("entity")
                if not nombre:
                    continue
                clave = (seccion, categoria)
                grupo = grupos.setdefault(clave, {
                    "entity": [],
                    "category": categoria,
                    "source_section": seccion,
                    "clinical_text": raw.get(seccion, "") or "",
                })
                if nombre not in grupo["entity"]:
                    grupo["entity"].append(nombre)

    return [g for g in grupos.values() if g["entity"]]


# --------------------------------------------------------------------------- #
# Petición al LLM
# --------------------------------------------------------------------------- #
def pedir_metadatos(grupo: dict) -> dict:
    """Una llamada al LLM por grupo. Devuelve el resultado o el error."""
    if not grupo["entity"]:
        return {"status": "vacio", **grupo}

    prompt = PROMPT.format(
        clinical_text=grupo["clinical_text"],
        source_section=grupo["source_section"],
        entities=json.dumps(grupo["entity"], ensure_ascii=False),
    )
    try:
        mapa = llm.pedir_json(prompt)
        return {
            "source_section": grupo["source_section"],
            "category": grupo["category"],
            "metadata_map": mapa,
            "status": "success",
        }
    except Exception as exc:                                   # noqa: BLE001
        logger.error("Metadatos fallaron en %s/%s: %s",
                     grupo["source_section"], grupo["category"], exc)
        return {
            "source_section": grupo["source_section"],
            "category": grupo["category"],
            "status": "error",
            "error_message": str(exc),
        }


# --------------------------------------------------------------------------- #
# Validación y corrección
# --------------------------------------------------------------------------- #
def validar(valores: Any, seccion: str, entidad: str, categoria: str) -> dict | None:
    """Convierte la lista de 13 valores del LLM en un dict validado.

    Aplica primero las reglas deterministas de corrección y después fuerza
    todo valor fuera de vocabulario a su defecto. Esto no es cosmético: la
    fase 4 filtra el catálogo por estos valores y un 'left' en inglés
    rompería el filtro en silencio.
    """
    if isinstance(valores, dict):
        # algunos modelos devuelven ya el dict con nombres de campo
        meta = {c: valores.get(c) for c in config.METADATA_FIELDS}
    elif isinstance(valores, list):
        meta = {c: (valores[i] if i < len(valores) else None)
                for i, c in enumerate(config.METADATA_FIELDS)}
    else:
        logger.warning("Metadatos con forma inesperada para %r: %r", entidad, type(valores))
        return None

    nombre = (entidad or "").lower()

    # --- reglas deterministas -------------------------------------------- #
    if seccion == "textBackground":
        meta["temporal_state"] = "antecedente"
        meta["pregnancy"] = "no_aplica"
        meta["certainty"] = "confirmado"

    if meta.get("neonatal") == "si":
        meta["pregnancy"] = "no_aplica"

    if "cesárea" in nombre or "cesarea" in nombre:
        meta["neonatal"] = "no"

    if meta.get("temporal_state") == "cronico":
        meta["temporal_state"] = "activo"

    if "distrés respiratorio" in nombre or "taquipnea" in nombre:
        meta["site"] = "pulmón"
    if "cpap" in nombre:
        meta["site"] = "sistema respiratorio"
    if "fractura patológica" in nombre:
        meta["etiology"] = "neoplasico"
    if "diabetes" in nombre:
        meta["etiology"] = "metabolico"
    if "enfermedad pulmonar intersticial" in nombre or "fibrosis pulmonar" in nombre:
        meta["temporal_state"] = "activo"

    if categoria == "proc":
        meta["external_cause"] = "no"
        meta["etiology"] = "desconocido"
        meta["certainty"] = "confirmado"
        meta["course"] = "desconocido"

    if meta.get("certainty") == "sospechado" and categoria == "diag":
        meta["course"] = "desconocido"

    # --- initials: híbrido, el código solo puede subir a 'si' ------------- #
    # Un falso positivo cuesta una lista de matches vacía; un falso negativo
    # pierde la sigla para siempre. Por eso la corrección es asimétrica.
    if any(parece_sigla(p) for p in re.split(r"[\s,;/|()]+", entidad or "") if p):
        meta["initials"] = "si"

    # --- validación contra vocabulario ------------------------------------ #
    for campo, permitidos in config.VALORES_PERMITIDOS.items():
        valor = meta.get(campo)
        if isinstance(valor, str):
            valor = valor.strip().lower()
            meta[campo] = valor
        if valor not in permitidos:
            if valor is not None:
                logger.debug("Valor inválido en %s.%s: %r", entidad, campo, valor)
            meta[campo] = config.DEFECTOS.get(campo, config.DEFECTO_GENERICO)

    # site es texto libre: solo se normaliza el 'null' textual
    if isinstance(meta.get("site"), str):
        s = meta["site"].strip()
        meta["site"] = None if s.lower() in ("", "null", "none", "n/a") else s

    return meta


# --------------------------------------------------------------------------- #
# Fusión
# --------------------------------------------------------------------------- #
def fusionar(ner_output: dict, metadatos: dict[str, dict]) -> dict:
    """Inyecta los metadatos en las entidades del JSON del NER.

    Trabaja sobre el mismo objeto (el pipeline ya hizo la copia) y deja
    `metadata = None` en las entidades para las que no se calculó nada.
    """
    for seccion in config.SECCIONES:
        bloque = ner_output.get(seccion)
        if not isinstance(bloque, dict):
            continue
        for categoria in config.CATEGORIAS_CON_METADATOS:
            for item in bloque.get(categoria, []) or []:
                item["metadata"] = metadatos.get(item.get("entity"))
    return ner_output


# --------------------------------------------------------------------------- #
# Orquestación de la fase
# --------------------------------------------------------------------------- #
def ejecutar(ner_output: dict, *, usar_dask: bool = True) -> dict:
    """Aplica la fase 2 completa sobre la salida del NER."""
    grupos = agrupar(ner_output)
    if not grupos:
        logger.info("No hay entidades diag/proc que enriquecer")
        return ner_output

    logger.info("Enviando %d grupos de metadatos", len(grupos))

    if usar_dask:
        try:
            import dask
            tareas = [dask.delayed(pedir_metadatos)(g) for g in grupos]
            resultados = list(dask.compute(*tareas))
        except ImportError:
            logger.warning("Dask no disponible; se procesa en serie")
            resultados = [pedir_metadatos(g) for g in grupos]
    else:
        resultados = [pedir_metadatos(g) for g in grupos]

    limpios: dict[str, dict] = {}
    for lote in resultados:
        if not lote or lote.get("status") != "success":
            continue
        for entidad, valores in (lote.get("metadata_map") or {}).items():
            validado = validar(valores, lote["source_section"], entidad, lote["category"])
            if validado:
                limpios[entidad] = validado

    logger.info("Metadatos validados para %d entidades", len(limpios))
    return fusionar(ner_output, limpios)
