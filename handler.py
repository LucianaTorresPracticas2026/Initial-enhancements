"""Handler del NER, extraido literalmente de metadata.ipynb (celda 15).

Es identico al que corre en produccion. NO modificar: cualquier cambio
haria que la PoC deje de ser comparable con el sistema actual.

Extraido automaticamente. Para regenerarlo, volver a exportar la celda.
"""
import requests
import json
import re
import logging
import copy
import time
import os
from dask.distributed import get_client, as_completed



def ensure_worker_logging():
    root = logging.getLogger()
    if root.getEffectiveLevel() > logging.INFO or not root.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s"
        )
        logging.getLogger().setLevel(logging.INFO)

# LLMs and flags configuration
USE_TWO_LLMS = False
USE_TWO_LLMS_FOR_CHUNKS = False
LLM1_MODEL = "llama3.3-70b"
LLM2_MODEL = "phi4"

USE_OVH_LLAMA33_70B_API = True

OVH_LLAMA33_70B_MODEL = "Meta-Llama-3_3-70B-Instruct"
OVH_LLAMA33_70B_URL = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/chat/completions"
OVH_TOKEN_ENV_VAR = "OVH_AI_ENDPOINTS_ACCESS_TOKEN"

# Common prompt template for LLMs
PROMPT_TEMPLATE = '''## InstrucciÃ³n:
Extrae entidades clÃ­nicas relevantes para codificaciÃ³n CIE-10 del texto dado.
NUNCA extraigas medicamentos o nombres comerciales de medicamentos y no incluyas entidades negadas.

### Reglas generales
- Cada entidad debe aparecer **literal y exactamente** en el texto (espacios/mayÃºsculas/nÃºmeros/signos).
- No aÃ±adas entidades implÃ­citas o inferidas; no normalices abreviaturas ni tÃ©rminos.

### Tipos de entidad (type)
- "diag"  â†’ diagnÃ³stico/sÃ­ntoma/enfermedad.
- "proc"  â†’ procedimiento.
- "morph"  â†’ morfologÃ­a de neoplasias (descriptores histolÃ³gicos + diferenciaciÃ³n + grado, p.ej.:
  "AdenoCa papilar intraductal no infiltrante G3", "carc scheneider G4", "Trastorno linfoproliferativo SAI").
  Solo incluye morfologÃ­a histolÃ³gica que describa la neoplasia (y su diferenciaciÃ³n/grado si estÃ¡).

### Agentes infecciosos (solo para type="diag")
  "caused_by": {
    "name": <nombre exacto>,
    "type": <p.ej. "virus", "bacteria">,
    "genus": <genero en la clasificaciÃ³n taxonomica del nombre del agente infeccioso, si no estÃ¡s seguro "">,
    "species": <Especie del agente infeccioso, si no estÃ¡s seguro, usa "",
    "group": <si aparece literal si no "">
  }
Si no hay agente, usa: "caused_by": null

### Campos por entidad
- entity: cadena exacta del texto.
- type: uno de "diag" | "proc" | "morph".
- otros: localizaciÃ³n anatÃ³mica exacta explÃ­citamente; si no aplica usa "".
- caused_by: objeto {name,type,genus,species,group} o null (solo para "diag"; para "proc" y "morph" debe ser null).

Devuelve SOLO un array JSON vÃ¡lido. No devuelvas nada mÃ¡s.

## Ejemplo:

Texto:
"Paciente exfumador con enfermedad mano-pie por Coxsackievirus A16. Se realiza colecistectomÃ­a. AdenoCa papilar intraductal no infiltrante G3 en pÃ¡ncreas."

Respuesta esperada:
[
  {"entity": "exfumador", "otros": "", "type": "diag", "caused_by": null},
  {"entity": "enfermedad mano-pie por Coxsackievirus A16", "type": "diag", "otros": "", "caused_by": {"name": "Coxsackievirus A16", "type": "virus", "genus": "Enterovirus", "species": "Coxsackievirus", "group": "A16"}},
  {"entity": "colecistectomÃ­a", "type": "proc", "otros": "vesÃ­cula biliar", "caused_by": null},
  {"entity": "AdenoCa papilar intraductal no infiltrante G3", "type": "morph", "otros": "pÃ¡ncreas", "caused_by": null}
]

## Texto real:
'''


def log_long_text(level, prefix, text, chunk_size=4000):
    """
    Logs long text in chunks to avoid terminal/logging truncation.
    """
    if text is None:
        logging.log(level, "%s <None>", prefix)
        return

    text = str(text)
    if not text:
        logging.log(level, "%s <empty>", prefix)
        return

    total = len(text)
    n_chunks = (total + chunk_size - 1) // chunk_size

    for i in range(n_chunks):
        start = i * chunk_size
        end = min(start + chunk_size, total)
        logging.log(
            level,
            "%s chunk=%d/%d chars=%d:%d\n%s",
            prefix,
            i + 1,
            n_chunks,
            start,
            end,
            text[start:end]
        )


def _recover_truncated_json_array(cleaned_output):
    """
    Conservative recovery for truncated JSON arrays.
    It keeps only the fully decodable top-level elements from the beginning of the array
    and ignores the incomplete tail if the model broke the JSON at the end.
    """
    if not isinstance(cleaned_output, str):
        return None

    text = cleaned_output.strip()
    if not text.startswith("["):
        return None

    decoder = json.JSONDecoder()
    idx = 1
    n = len(text)
    recovered = []

    while idx < n:
        while idx < n and text[idx].isspace():
            idx += 1

        if idx >= n:
            break

        if text[idx] == "]":
            return recovered

        try:
            item, end = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            break

        recovered.append(item)
        idx = end

        while idx < n and text[idx].isspace():
            idx += 1

        if idx < n and text[idx] == ",":
            idx += 1
            continue

        if idx < n and text[idx] == "]":
            return recovered

        break

    return recovered if recovered else None


def resolve_llm_backend(model, llm_type):
    """
    Decide which backend to use for a given model.
    Llama 3.3 70B is routed through the OVH OpenAI-compatible API.
    """
    normalized_model = (model or "").strip().lower()

    if USE_OVH_LLAMA33_70B_API and normalized_model in {
        "llama3.3-70b",
        "meta-llama-3_3-70b-instruct",
    }:
        return "ovh_chat"

    return llm_type


def send_llm_request(url, model, text_content, llm_type):
    """
    Unify the HTTP call to vLLM, Ollama, or OVH based on the resolved `llm_type`.
    """
    if llm_type == "ovh_chat":
        token = os.getenv(OVH_TOKEN_ENV_VAR)
        if not token:
            raise ValueError(
                f"Environment variable {OVH_TOKEN_ENV_VAR} is not set. "
                "It is required to call Llama 3.3 70B through OVH API."
            )

        payload = {
            "model": OVH_LLAMA33_70B_MODEL,
            "messages": [
                {"role": "system", "content": PROMPT_TEMPLATE},
                {"role": "user", "content": text_content}
            ],
            "temperature": 0.00,
            "max_tokens": 1512
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        }
        response = requests.post(OVH_LLAMA33_70B_URL, json=payload, headers=headers, timeout=50)

    elif llm_type == "vllm":
        payload = {
            "messages": [
                {"role": "system", "content": PROMPT_TEMPLATE},
                {"role": "user", "content": text_content}
            ],
            "temperature": 0.00,
            "max_tokens": 1512
        }
        headers = {"Content-Type": "application/json"}
        response = requests.post(url, json=payload, headers=headers, timeout=50)

    elif llm_type == "ollama":
        prompt = PROMPT_TEMPLATE + text_content
        payload = {
            "model": model,
            "prompt": prompt,
            "temperature": 0.00,
            "stream": False
        }
        headers = {"Content-Type": "application/json"}
        response = requests.post(url, json=payload, headers=headers, timeout=50)

    else:
        raise ValueError(f"Unknown engine: {llm_type}")
    
    response.raise_for_status()
    return response.json()


def split_text_into_chunks(text, max_length=3000):
    """
    Splits the text into chunks of up to max_length characters.
    Attempts to split at the nearest separator before max_length.
    Returns a list of tuples (offset, chunk) where offset is the starting position of the chunk.
    """
    chunks = []
    start = 0
    while start < len(text):
        if len(text) - start <= max_length:
            chunks.append((start, text[start:]))
            break
        else:
            end_candidate = start + max_length
            segment = text[start:end_candidate]
            split_index = -1
            separators = [". ", ", ", "; ", ": ", "? ", "! ", "\n"]
            for sep in separators:
                idx = segment.rfind(sep)
                if idx != -1 and idx + len(sep) > split_index:
                    split_index = idx + len(sep)
            if split_index == -1 or split_index < 0.8 * max_length:
                split_index = max_length
            chunk = text[start:start + split_index]
            chunks.append((start, chunk))
            start += split_index
    return chunks


def _normalize_caused_by(cb, enforce_diag: bool):
    """Validate and normalize the caused_by object (name,type,genus,species,group)."""
    if not enforce_diag:
        return None
    if cb is None:
        return None
    if isinstance(cb, dict):
        name = cb.get("name")
        t = cb.get("type")
        genus = cb.get("genus")
        species = cb.get("species")
        group = cb.get("group")
        if isinstance(name, str) and name.strip():
            return {
                "name": name.strip(),
                "type": (t or "").strip() if isinstance(t, str) else "",
                "genus": (genus or "").strip() if isinstance(genus, str) else "",
                "species": (species or "").strip() if isinstance(species, str) else "",
                "group": (group or "").strip() if isinstance(group, str) else ""
            }
    return None


def transform_llm_output_to_expected_format(llm_output):
    """
    Convert raw LLM output to a list of dicts with:
    entity, type âˆˆ {diag, proc, morph}, otros, caused_by 
    """
    try:
        cleaned_output = llm_output.strip()
        # Remove Markdown code block delimiters if present
        if cleaned_output.startswith("```"):
            lines = cleaned_output.splitlines()
            # If the first line is the delimiter (e.g., ```json), remove it
            if lines[0].startswith("```"):
                lines = lines[1:]
            # If the last line is the closing delimiter (```), remove it
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            cleaned_output = "\n".join(lines).strip()
        llm_data = json.loads(cleaned_output)
        if not isinstance(llm_data, list):
            raise ValueError("Parsed JSON is not a list")
    except (json.JSONDecodeError, ValueError) as e:
        logging.warning("Could not parse LLM output as JSON list")
        logging.warning("[LLM OUTPUT PARSE FAILED] error=%r", e)
        log_long_text(
            logging.WARNING,
            "[LLM OUTPUT FULL]",
            cleaned_output if 'cleaned_output' in locals() else ""
        )

        recovered_llm_data = _recover_truncated_json_array(
            cleaned_output if 'cleaned_output' in locals() else ""
        )
        if recovered_llm_data is None:
            return []

        llm_data = recovered_llm_data
        logging.warning(
            "[LLM OUTPUT RECOVERED PARTIAL ARRAY] recovered_items=%d",
            len(llm_data)
        )
    
    valid_entities = []
    for entry in llm_data:
        if not isinstance(entry, dict):
            continue
        entity = (entry.get("entity") or "").strip()
        type_field = (entry.get("type") or "").strip().lower()
        others = entry.get("otros", "")
        others = others.strip() if isinstance(others, str) else ""
        if not entity or type_field not in {"diag", "proc", "morph"}:
            logging.warning(f"Skipping invalid entity structure: {entry}")
            continue
        # caused_by only for diag
        caused_by = _normalize_caused_by(entry.get("caused_by"), enforce_diag=(type_field == "diag"))

        valid_entities.append({
            "entity": entity,
            "type": type_field,
            "otros": others,
            "caused_by": caused_by
        })

    if not llm_data:
        logging.info("[LLM OUTPUT EMPTY LIST] parsed_json_list_len=0")

    if llm_data and not valid_entities:
        logging.info(
            "[LLM OUTPUT NO VALID ENTITIES] parsed_items=%d raw_preview=%r",
            len(llm_data),
            cleaned_output[:600].replace("\n", "\\n")
        )

    return valid_entities


# Consider future flexibility to make the rules insensitive to capitalization or minor variations
def assign_indices_to_entities(entities, text, offset=0):
    """
    Searches for each entity (exact text) in the text and dynamically assigns
    the start and end indices, adding the offset if processing a chunk.
    Returns a new list of dictionaries with the following field order:
    "entity", "type", "start", "end", "otros".
    
    If an entity is not found in the text, it is removed from the output and logged.
    """
    assigned = []
    search_start = 0

    if entities:
        logging.info(
            "[ASSIGN INDICES INPUT] offset=%d text_len=%d n_entities=%d entities=%r",
            offset,
            len(text),
            len(entities),
            [
                {
                    "entity": ent.get("entity"),
                    "type": ent.get("type"),
                    "otros": ent.get("otros", ""),
                    "caused_by": ent.get("caused_by", None)
                }
                for ent in entities
            ]
        )

    for entity in entities:
        ent_text = entity["entity"]
        found_index = text.find(ent_text, search_start)
        if found_index == -1:
            logging.warning(f"Entity '{ent_text}' not found in the text starting from position {search_start}. Attempting to search from the beginning.")
            logging.warning(
                "[ENTITY NOT FOUND FROM SEARCH_START] entity=%r search_start=%d text_len=%d",
                ent_text, search_start, len(text)
            )
            found_index = text.find(ent_text)
            if found_index == -1:
                logging.warning(f"Entity '{ent_text}' was not found in the text. It will be removed from the output.")
                logging.warning(
                    "[ENTITY REMOVED NOT FOUND IN TEXT] entity=%r entity_len=%d text_preview=%r",
                    ent_text, len(ent_text), text[:1000]
                )
                continue  # Entity removed from output
            else:
                logging.info(
                    "[ENTITY FOUND AFTER FALLBACK SEARCH] entity=%r fallback_index=%d offset=%d",
                    ent_text, found_index, offset
                )
        start_index = found_index + offset
        end_index = start_index + len(ent_text)
        new_entity = {
            "entity": ent_text,
            "type": entity["type"],
            "start": start_index,
            "end": end_index,
            "otros": entity.get("otros", ""),
            "caused_by": entity.get("caused_by", None)
        }
        assigned.append(new_entity)
        search_start = found_index + len(ent_text)

    if entities and not assigned:
        logging.info(
            "[ALL ENTITIES DROPPED DURING INDEX ASSIGNMENT] input_entities=%d text_len=%d offset=%d entities=%r",
            len(entities), len(text), offset, [e.get("entity", "") for e in entities]
        )

    return assigned


def process_text_for_model(field_key, text_content, model, url, llm_type):
    """
    Sends `text_content` to a specific LLM to extract clinical entities.
    Constructs the API request, invokes the LLM, and processes its response using `transform_llm_output_to_expected_format`.
    Returns an empty list in case of API errors or if no valid entities are found.
    """
    ensure_worker_logging()
    response_data = None
    effective_llm_type = resolve_llm_backend(model, llm_type)

    try:
        logging.info(
            "[LLM REQUEST START] field=%r model=%r requested_llm_type=%r effective_llm_type=%r text_len=%d",
            field_key,
            model,
            llm_type,
            effective_llm_type,
            len(text_content) if isinstance(text_content, str) else -1
        )

        start_time = time.perf_counter()
        response_data = send_llm_request(url, model, text_content, effective_llm_type)
        elapsed_time = time.perf_counter() - start_time
        logging.info(f"The process for model {model} took {elapsed_time:.2f} seconds")
 
        llm_finish_reason = None

        if effective_llm_type == "ollama":
            llm_output = response_data.get("response", "")
            llm_finish_reason = response_data.get("done_reason")
            logging.info(
                "[LLM FINISH REASON] field=%r model=%r llm_type=%r finish_reason=%r",
                field_key, model, effective_llm_type, llm_finish_reason
            )
            if not llm_output:
                logging.warning(f"Ollama {model} respondiÃ³ vacÃ­o para '{field_key}'.")
                logging.warning(
                    "[LLM EMPTY RESPONSE] field=%r model=%r llm_type=%r response_keys=%r",
                    field_key, model, effective_llm_type, list(response_data.keys())
                )
                return []
        else:
            if 'choices' in response_data and response_data['choices']:
                llm_output = response_data['choices'][0]['message']['content']
                llm_finish_reason = response_data['choices'][0].get('finish_reason')
                logging.info(
                    "[LLM FINISH REASON] field=%r model=%r llm_type=%r finish_reason=%r",
                    field_key, model, effective_llm_type, llm_finish_reason
                )
                if not llm_output:
                    logging.warning(f"{effective_llm_type} {model} respondiÃ³ vacÃ­o para '{field_key}'.")
                    logging.warning(
                        "[LLM EMPTY RESPONSE] field=%r model=%r llm_type=%r response_keys=%r",
                        field_key, model, effective_llm_type, list(response_data.keys())
                    )
                    return []
            else:
                logging.error(f"No valid 'choices' en la respuesta de {model} para '{field_key}'. Response: {response_data}")
                logging.error(
                    "[LLM RESPONSE WITHOUT VALID CHOICES] field=%r model=%r llm_type=%r response_preview=%r",
                    field_key, model, effective_llm_type, str(response_data)[:1000]
                )
                return []

        logging.info(
            "[LLM RAW OUTPUT] field=%r model=%r llm_type=%r output_len=%d output_preview=%r",
            field_key,
            model,
            effective_llm_type,
            len(llm_output),
            llm_output[:1000].replace("\n", "\\n")
        )

        transformed_output = transform_llm_output_to_expected_format(llm_output)

        logging.info(
            "[PARSED ENTITIES FROM LLM] field=%r model=%r llm_type=%r n_entities=%d entities=%r",
            field_key,
            model,
            effective_llm_type,
            len(transformed_output),
            [
                {
                    "entity": ent.get("entity"),
                    "type": ent.get("type"),
                    "otros": ent.get("otros", ""),
                    "caused_by": ent.get("caused_by", None)
                }
                for ent in transformed_output
            ]
        )

        if not transformed_output:
            logging.info(
                "[NO ENTITIES AFTER LLM TRANSFORM] field=%r model=%r llm_type=%r llm_output_preview=%r",
                field_key, model, effective_llm_type, llm_output[:1000].replace("\n", "\\n")
            )

        return transformed_output

    except requests.exceptions.RequestException as e:
        logging.error(f"Request failed para '{field_key}' con modelo {model}: {e}")
        logging.error(
            "[LLM REQUEST FAILED] field=%r model=%r llm_type=%r error=%r",
            field_key, model, effective_llm_type, e
        )
        return []
    except json.JSONDecodeError as e:
        logging.error(
            f"Error decoding the JSON response for '{field_key}' with model {model}: {e}. "
            f"Response preview: {str(response_data)[:1000] if response_data is not None else 'N/A'}"
        )
        logging.error(
            "[RESPONSE JSON DECODE FAILED] field=%r model=%r llm_type=%r error=%r",
            field_key, model, effective_llm_type, e
        )
        return []
    except Exception as e:
        logging.error(f"Unexpected error processing text for '{field_key}' with model {model}: {e}", exc_info=True)
        logging.error(
            "[PROCESS_TEXT_FOR_MODEL FAILED] field=%r model=%r llm_type=%r error=%r",
            field_key, model, effective_llm_type, e
        )
        return []


def merge_llm_outputs(output1, output2):
    """
    Merges two lists of entity dictionaries, removing duplicates based on the 'entity' field.
    Combines `output1` and `output2` from 2 LLMs, keeping only the first occurrence of each unique entity.
    """
    merged_list = (output1 or []) + (output2 or [])
    seen = set()
    unique_entities = []
    for entry in merged_list:
        # De-dupe by (entity, type) and, if present, indices
        key = (
            entry.get("entity"),
            entry.get("type"),
            entry.get("start"),
            entry.get("end")
        )
        simplified_key = (
            key[0],
            key[1],
            key[2] if key[2] is not None else "NA",
            key[3] if key[3] is not None else "NA"
        )
        if simplified_key not in seen:
            unique_entities.append(entry)
            seen.add(simplified_key)

    logging.info(
        "[MERGE LLM OUTPUTS] input1=%d input2=%d merged=%d unique=%d",
        len(output1 or []), len(output2 or []), len(merged_list), len(unique_entities)
    )

    return unique_entities


def process_chunk_model(field_key, offset, chunk, model, url, llm_type):
    """
    Processes a chunk with a model. Entities are extracted without indices and then
    start and end indices relative to the chunk are assigned, adding the offset.
    """
    ensure_worker_logging()
    result = process_text_for_model(field_key, chunk, model, url, llm_type)

    logging.info(
        "[CHUNK RAW ENTITIES BEFORE INDEX ASSIGNMENT] field=%r model=%r offset=%d chunk_len=%d entities=%r",
        field_key,
        model,
        offset,
        len(chunk),
        result
    )

    result_with_indices = assign_indices_to_entities(result, chunk, offset=offset)

    if not result:
        logging.info(
            "[NO ENTITIES FROM CHUNK MODEL RAW] field=%r model=%r offset=%d chunk_len=%d",
            field_key, model, offset, len(chunk)
        )
    elif not result_with_indices:
        logging.info(
            "[NO ENTITIES FROM CHUNK MODEL AFTER INDEX ASSIGNMENT] field=%r model=%r offset=%d chunk_len=%d raw_entities=%r",
            field_key, model, offset, len(chunk), [e.get("entity", "") for e in result]
        )

    return result_with_indices


def process_text(field_key, text_content, url, llm_type):
    """
    Orchestrates the extraction of entities from text_content using Dask for parallelization.
    If the text is lengthy, it splits it into chunks processed concurrently. It can use one or two
    LLMs depending on the control flags: USE_TWO_LLMS for texts that do not require splitting, 
    and USE_TWO_LLMS_FOR_CHUNKS, specifically for individual chunks if the text is fragmented
    (allowing, for example, the use of two LLMs for unsplit texts and a single LLM per chunk 
    to optimize performance for long texts).
    Merges the results and assigns start/end indices to each detected entity.
    """
    client = get_client()
    if not text_content or not isinstance(text_content, str) or not text_content.strip():
        logging.info(f"Skipping processing for field '{field_key}' due to empty or invalid content.")
        return []

    entities = []
    max_length = 3000

    if len(text_content) > max_length:
        chunks = split_text_into_chunks(text_content, max_length)
        logging.info(f"Splitting the text into {len(chunks)} chunks due to its length.")
        logging.info(
            "[TEXT SPLIT INTO CHUNKS] field=%r text_len=%d max_length=%d n_chunks=%d",
            field_key, len(text_content), max_length, len(chunks)
        )

        tasks = []
        for offset, chunk in chunks:
            if USE_TWO_LLMS_FOR_CHUNKS:
                tasks.append(client.submit(process_chunk_model, field_key, offset, chunk, LLM1_MODEL, url, llm_type))
                tasks.append(client.submit(process_chunk_model, field_key, offset, chunk, LLM2_MODEL, url, llm_type))
            else:
                tasks.append(client.submit(process_chunk_model, field_key, offset, chunk, LLM1_MODEL, url, llm_type))

        all_entities = []
        for future in as_completed(tasks):
            all_entities.extend(future.result())

        entities = merge_llm_outputs(all_entities, [])

        if not all_entities:
            logging.info(
                "[NO ENTITIES FOUND ACROSS CHUNKS] field=%r n_chunks=%d llm_type=%r",
                field_key, len(chunks), llm_type
            )
    else:
        if USE_TWO_LLMS:
            task1 = client.submit(process_text_for_model, field_key, text_content, LLM1_MODEL, url, llm_type)
            task2 = client.submit(process_text_for_model, field_key, text_content, LLM2_MODEL, url, llm_type)
            output1 = task1.result()
            output2 = task2.result()
            entities = merge_llm_outputs(output1, output2)

            if not entities:
                logging.info(
                    "[NO ENTITIES FOUND AFTER DUAL MODEL MERGE] field=%r model1=%r model2=%r text_len=%d",
                    field_key, LLM1_MODEL, LLM2_MODEL, len(text_content)
                )
        else:
            entities = process_text_for_model(field_key, text_content, LLM1_MODEL, url, llm_type)

            if not entities:
                logging.info(
                    "[NO ENTITIES FOUND AFTER SINGLE MODEL] field=%r model=%r text_len=%d",
                    field_key, LLM1_MODEL, len(text_content)
                )

        logging.info(
            "[TEXT RAW ENTITIES BEFORE INDEX ASSIGNMENT] field=%r text_len=%d entities=%r",
            field_key,
            len(text_content),
            entities
        )

        entities_before_index_assignment = entities
        entities = assign_indices_to_entities(entities, text_content)

        if entities_before_index_assignment and not entities:
            logging.info(
                "[NO ENTITIES AFTER INDEX ASSIGNMENT] field=%r raw_entities=%r text_len=%d",
                field_key,
                [e.get("entity", "") for e in entities_before_index_assignment],
                len(text_content)
            )

    return entities


def filter_contained_entities(entities_with_indices):
    """
    Remove exact duplicates (same 'entity', 'start', and 'end').
    Remove entities whose text is a strict substring of any other entity's text
       (longer), regardless of position. Keeps the longer, more specific entity.
    """
    if not entities_with_indices:
        return []

    # Drop exact duplicates based on text and indices
    unique = []
    seen = set()
    for ent in entities_with_indices:
        key = (ent['entity'], ent['start'], ent['end'])
        if key not in seen:
            seen.add(key)
            unique.append(ent)

    # Remove entities that are substrings of any longer entity
    result = []
    for curr in unique:
        is_substring = False
        for other in unique:
            if curr is other:
                continue
            if len(curr['entity']) < len(other['entity']) and curr['entity'] in other['entity']:
                is_substring = True
                break
        if not is_substring:
            result.append(curr)

    if len(result) != len(entities_with_indices):
        logging.info(f"Filtered out {len(entities_with_indices) - len(result)} entities (duplicates or substrings).")
        logging.info(
            "[ENTITIES FILTERED] before=%d after=%d removed=%d",
            len(entities_with_indices), len(result), len(entities_with_indices) - len(result)
        )

    if entities_with_indices and not result:
        logging.info(
            "[ALL ENTITIES FILTERED OUT] input_count=%d entities=%r",
            len(entities_with_indices),
            [e.get("entity", "") for e in entities_with_indices]
        )

    return result


def _group_entities(ents):
    """
    Always return a homogeneous structure:
    {"diag": [...], "proc": [...], "morph": [...]}
    - diag includes 'caused_by'
    - proc/morph have caused_by = None
    """
    grouped = {"diag": [], "proc": [], "morph": []}
    for ent in ents:
        tipo = ent["type"]
        base = {
            "entity": ent["entity"],
            "start": ent["start"],
            "end": ent["end"],
            "otros": ent.get("otros", "")
        }
        if tipo == "diag":
            base["caused_by"] = ent.get("caused_by", None)
        else:
            base["caused_by"] = None
        grouped.setdefault(tipo, []).append(base)
    return grouped


def remove_trash_entities(result_data):
    """
    Removes trash entities from the final JSON output, based on a list of verbs and words related to accidents, collisions, and traffic incidents.
    This function iterates through the medical sections of the JSON and filters out any entities that contain
    """

    accident_words = ["chocÃ³", "colisionÃ³", "atropellÃ³", "cayÃ³", "impactÃ³", "accidente", "trÃ¡fico", "vehÃ­culo", "colisiÃ³n", "choque", "accidental", "accidente de trÃ¡fico"]

    # convert the list of accident words to lowercase in order to avoid case sensitive problems
    filter_lw = [p.lower() for p in accident_words]
    
    medical_sections = [
        "textClinicalJudgement", 
        "textEvolution", 
        "textBackground", 
        "textAnamnesis", 
        "textProcedures"
    ]
    
    # Clone the object to avoid modifying the original data
    clean_ner_output = copy.deepcopy(result_data)

    for section in medical_sections:
        if section in clean_ner_output and isinstance(clean_ner_output[section], dict):

            # go through categories: diag, proc, morph
            for category, entity_list in clean_ner_output[section].items():
                if isinstance(entity_list, list):

                    # Filter the list keeping only what does NOT match the verbs/words
                    filtered_list = []
                    for item in entity_list:
                        entity_name = item.get("entity", "").lower()

                        # Check if any forbidden word is within the entity
                        debe_descartarse = any(prohibida in entity_name for prohibida in filter_lw)

                        if not debe_descartarse:
                            filtered_list.append(item)

                    # overwrite the category with the filtered list
                    clean_ner_output[section][category] = filtered_list
                    
    return clean_ner_output


def handle(data, url, llm_type):
    """
    Orchestrates the extraction of entities for an input data dictionary (data).
    Process all 'text*' keys and return a homogeneous structure:
    - For ALL sections: {"diag":[], "proc":[], "morph":[]}
    - EXCEPTION: in 'textProcedures' drop "morph" from the final output.
    """
    result_data = copy.deepcopy(data)

    text_field_keys = [
        k for k, v in result_data.items()
        if k.startswith("text") and isinstance(v, str)
    ]

    result_data["_raw_texts"] = {
        k: result_data[k]
        for k in text_field_keys
    }

    for field_key in text_field_keys:
        text_content = result_data.get(field_key)

        # Skip if None or empty string
        if not text_content or not text_content.strip():
            logging.info(f"Skipping field '{field_key}' (empty or invalid).")
            result_data[field_key] = {"diag": [], "proc": [], "morph": []}
            continue

        logging.info(f"Processing field '{field_key}'...")
        ner_output_raw = process_text(field_key, text_content, url, llm_type)

        if not ner_output_raw:
            result_data[field_key] = {"diag": [], "proc": [], "morph": []}
            logging.info(f"No entities found for '{field_key}'.")
            logging.info(
                "[NO ENTITIES FOUND FINAL RAW] field=%r text_len=%d llm_type=%r",
                field_key, len(text_content), llm_type
            )
            continue
        
        # Filter contained entities
        ner_output = filter_contained_entities(ner_output_raw)

        if not ner_output:
            logging.info(
                "[NO ENTITIES FOUND AFTER FILTERING] field=%r raw_count=%d raw_entities=%r",
                field_key, len(ner_output_raw), [e.get("entity", "") for e in ner_output_raw]
            )

        # Group into homogeneous structure
        grouped = _group_entities(ner_output)

        logging.info(
            "[GROUPED ENTITIES SUMMARY] field=%r diag=%d proc=%d morph=%d",
            field_key,
            len(grouped.get("diag", [])),
            len(grouped.get("proc", [])),
            len(grouped.get("morph", []))
        )

        # Output format based on field
        if field_key == "textProcedures":
            # Drop 'morph' from procedures; ensure diag/proc exist
            grouped.pop("morph", None)
            grouped.setdefault("diag", [])
            grouped.setdefault("proc", [])

            # Move everything from diag -> proc, and leave diag empty
            if grouped["diag"]:
                for ent in grouped["diag"]:
                    ent["caused_by"] = None
                grouped["proc"].extend(grouped["diag"])
                grouped["diag"] = []

            result_data[field_key] = grouped
        else:
            # For the rest: ensure diag/proc/morph exist (empty if none)
            grouped.setdefault("diag", [])
            grouped.setdefault("proc", [])
            grouped.setdefault("morph", [])
            result_data[field_key] = grouped
    
    print(f"[FINAL RESULT DATA SIN FILTRAR] {json.dumps(result_data, ensure_ascii=False, indent=2)}")
        
    result_data = remove_trash_entities(result_data) 

    return result_data