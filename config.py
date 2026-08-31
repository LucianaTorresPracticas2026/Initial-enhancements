"""Configuración central del pipeline de codificación clínica.

Todas las rutas, endpoints y umbrales viven aquí.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Rutas
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent.parent      # .../PoC
ENV_PATH = BASE_DIR / ".env"


def _localizar(*candidatos: Path) -> Path:
    """Devuelve el primer candidato que exista; si ninguno existe, el primero.

    Los ficheros de apoyo ya se han movido de sitio más de una vez (raíz de
    PoC, carpeta Script/, ahora Documentos/). En vez de fijar una ruta única y
    que el paquete se rompa en la siguiente reorganización, se buscan varias.
    """
    for c in candidatos:
        if c.exists():
            return c
    return candidatos[0]


# Catálogo CIE-10-PCS
CATALOGO_PROC = _localizar(
    BASE_DIR / "Documentos" / "cie10proc_enriquecido.xlsx",
    BASE_DIR / "cie10proc_enriquecido.xlsx",
)
CATALOGO_PROC_HOJA = "codigos"

# Catálogo de siglas por servicio.
# El libro reparte las siglas en dos hojas, con dos filas de preámbulo antes de
# las cabeceras y una primera columna vacía. La hoja 'servicios' es otra cosa
# (el maestro de servicios) y no se usa en esta fase.
EXCEL_SIGLAS = _localizar(
    BASE_DIR / "Documentos" / "Siglas_servicios.xlsx",
    BASE_DIR / "Documentos" / "Siglas Servicios.xlsx",
    BASE_DIR.parent / "Script" / "Siglas Servicios.xlsx",
)
EXCEL_SIGLAS_HOJAS = ["600 siglas más frecuentes", "Resto de siglas por frecuencia"]
EXCEL_SIGLAS_HEADER = 2          # fila (0-indexada) con las cabeceras
EXCEL_SIGLAS_COLUMNA = "Sigla"   # en singular desde la reorganización

# Maestro de servicios (ID_servicio -> Servicio)
CSV_SERVICIOS = _localizar(BASE_DIR / "Documentos" / "servicios.csv")

# Implementación de referencia de la fase 3
RUTA_SIGLAS_SERVICIO = _localizar(
    BASE_DIR / "Notebooks" / "SiglasServicio.py",
    BASE_DIR / "SiglasServicio.py",
)

# --------------------------------------------------------------------------- #
# LLM (OVH AI Endpoints)
# --------------------------------------------------------------------------- #
OVH_TOKEN_ENV_VAR = "OVH_AI_ENDPOINTS_ACCESS_TOKEN"
OVH_URL = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/chat/completions"
OVH_MODEL = "Meta-Llama-3_3-70B-Instruct"

LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 1512
LLM_TIMEOUT_S = 30
LLM_MAX_RETRIES = 4

# --------------------------------------------------------------------------- #
# Dask
# --------------------------------------------------------------------------- #
DASK_N_WORKERS = 2
DASK_THREADS_PER_WORKER = 2

# --------------------------------------------------------------------------- #
# Secciones y categorías
# --------------------------------------------------------------------------- #
SECCIONES = [
    "textClinicalJudgement",
    "textEvolution",
    "textBackground",
    "textAnamnesis",
    "textProcedures",
    "textOthers",
]
CATEGORIAS_CON_METADATOS = ["diag", "proc"]   # 'morph' no lleva metadatos

# --------------------------------------------------------------------------- #
# Metadatos: esquema de 13 campos
# --------------------------------------------------------------------------- #
METADATA_FIELDS = [
    "site",
    "etiology",
    "certainty",
    "temporal_state",
    "course",
    "laterality",
    "external_cause",
    "pregnancy",
    "neonatal",
    "severity_complications",
    "complication_present",
    "post_surgical",
    "initials",
]

VALORES_PERMITIDOS = {
    "etiology": {"infeccioso", "traumatico", "metabolico", "neoplasico",
                 "autoinmune", "congenito", "iatrogenico", "toxico",
                 "idiopatico", "desconocido"},
    "certainty": {"confirmado", "sospechado", "descartado", "incidental",
                  "desconocido"},
    "temporal_state": {"activo", "secuela", "antecedente", "desconocido"},
    "course": {"agudo", "cronico", "agudo_sobre_cronico", "desconocido"},
    "laterality": {"izquierdo", "derecho", "bilateral", "ninguno"},
    "external_cause": {"si", "no"},
    "pregnancy": {"embarazada", "postparto", "parto", "no_aplica"},
    "neonatal": {"si", "no"},
    "severity_complications": {"leve", "moderado", "grave", "no_especificado"},
    "complication_present": {"si", "no"},
    "post_surgical": {"si", "no"},
    "initials": {"si", "no"},
}

# Valor por defecto de cada campo cuando el LLM devuelve algo inválido
DEFECTOS = {
    "pregnancy": "no_aplica",
    "neonatal": "no",
    "complication_present": "no",
    "external_cause": "no",
    "post_surgical": "no",
    "initials": "no",
    "severity_complications": "no_especificado",
    "laterality": "ninguno",
}
DEFECTO_GENERICO = "desconocido"

# --------------------------------------------------------------------------- #
# Shortlist CIE-10
# --------------------------------------------------------------------------- #
MAX_CANDIDATOS = 40        # tope duro de códigos que se mandan al LLM
MIN_CANDIDATOS = 1         # por debajo de esto se relajan filtros


# --------------------------------------------------------------------------- #
def cargar_entorno(requerir_token: bool = True) -> str | None:
    """Carga el .env y devuelve el token de OVH.

    Se llama explícitamente desde el orquestador, no al importar, para que
    los módulos deterministas (siglas, cie10) se puedan usar y testear sin
    necesidad de tener credenciales.
    """
    try:
        from dotenv import load_dotenv
    except ImportError as exc:                                # pragma: no cover
        raise ImportError(
            "Falta python-dotenv. Instálalo con: pip install python-dotenv"
        ) from exc

    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=True)

    token = os.getenv(OVH_TOKEN_ENV_VAR)
    if requerir_token and not token:
        raise RuntimeError(
            f"No se encontró {OVH_TOKEN_ENV_VAR}. "
            f"Revisa que exista y esté relleno en {ENV_PATH}"
        )
    return token
