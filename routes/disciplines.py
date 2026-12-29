"""
Disciplines Blueprint

Routes:
  GET  /                          — index (creates new session)
  GET  /api/disciplines           — list available disciplines
  POST /api/validate_disciplines  — validate user's selection
  GET  /search_doctors            — autocomplete search in p_party
  GET  /search_patients           — patient autocomplete (CCM/EHR API)
  GET  /api/patient/search        — advanced patient search (CCM/EHR API)
  GET  /api/hospitals/search      — hospital search (CCM/EHR API)
  GET  /api/patient/<id>/history  — last 3 encounter diagnoses (pces_ehr_ccm)
  GET  /api/patient/<id>/allergies — known allergens (pces_ehr_ccm)
  GET  /api/patient/<id>/ai_summary — AI-generated clinical summary via LLM

Also owns:
  load_disciplines_config()
  get_available_disciplines()
  validate_discipline_selection()
  get_discipline_vector_db_path()
  create_organization_vector_db()
  initialize_session()
  MedicalQueryRouter class
"""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from datetime import date as date_cls, datetime, timedelta
from typing import Generator

import psycopg
from flask import Blueprint, current_app, jsonify, render_template, request, session

from config import Config
from utils.error_handlers import get_logger, handle_route_errors
from services.ccm_ehr_client import CCMEHRAuthError, CCMEHRError, ccm_ehr_client

# Optional — graceful if sft_experiment_manager or dept_lora_service are unavailable
try:
    from sft_experiment_manager import get_best_model_path_for_dept as _get_best_model_path
    _DEPT_MODEL_LOOKUP_AVAILABLE = True
except Exception:
    _DEPT_MODEL_LOOKUP_AVAILABLE = False
    def _get_best_model_path(_dept: str):  # type: ignore[misc]
        return None

logger = get_logger(__name__)

disciplines_bp = Blueprint("disciplines_bp", __name__)

# ---------------------------------------------------------------------------
# Constants (mirror main.py)
# ---------------------------------------------------------------------------
BASE_STORAGE_PATH = Config.KB_PATH


# ---------------------------------------------------------------------------
# Database helper (per-request connection; no global pool reference needed)
# ---------------------------------------------------------------------------

@contextmanager
def _db_conn() -> Generator:
    """Yield a psycopg connection using Config credentials (pces_base)."""
    with psycopg.connect(**Config.db_kwargs()) as conn:
        yield conn


@contextmanager
def _ehr_conn() -> Generator:
    """Yield a psycopg connection to the EHR database (pces_ehr_ccm via PG_TOOL_* vars)."""
    kwargs = {
        k: v for k, v in {
            "host":            Config.PG_TOOL_HOST,
            "port":            Config.PG_TOOL_PORT,
            "dbname":          Config.PG_TOOL_NAME,
            "user":            Config.PG_TOOL_USER,
            "password":        Config.PG_TOOL_PASSWORD,
            "connect_timeout": 10,
        }.items() if v is not None
    }
    with psycopg.connect(**kwargs) as conn:
        yield conn


def _table_columns(cursor, table_name: str) -> set[str]:
    """Return lowercase column names for a table visible on the current search_path."""
    cursor.execute(
        """
        SELECT LOWER(column_name)
        FROM information_schema.columns
        WHERE table_name = %s
        """,
        (table_name,),
    )
    return {row[0] for row in cursor.fetchall()}


def _first_existing(columns: set[str], candidates: list[str]) -> str | None:
    """Pick the first candidate column present in a table."""
    for candidate in candidates:
        if candidate.lower() in columns:
            return candidate.lower()
    return None


# ---------------------------------------------------------------------------
# Disciplines configuration helpers
# ---------------------------------------------------------------------------

def load_disciplines_config() -> dict:
    """Load disciplines configuration from JSON file."""
    try:
        with open(Config.DISCIPLINES_CONFIG_PATH, "r") as fh:
            return json.load(fh)
    except FileNotFoundError:
        logger.warning("disciplines.json not found. Using default configuration.")
        return {
            "disciplines": [
                {
                    "id": "family_medicine",
                    "name": "Family Medicine",
                    "description": "Comprehensive primary healthcare",
                    "is_default": True,
                    "kb_path": "Organization_KB/Family_Medicine",
                    "vector_db_path": "vector_dbs/organization/family_medicine",
                }
            ],
            "selection_rules": {
                "min_selections": 1,
                "max_selections": 3,
                "default_discipline": "family_medicine",
            },
        }


def get_available_disciplines() -> list[dict]:
    """Return list of available disciplines for UI dropdown."""
    cfg = current_app.config.get("DISCIPLINES_CONFIG") or load_disciplines_config()
    return cfg.get("disciplines", [])


def validate_discipline_selection(selected: list[str]) -> tuple[bool, str]:
    """Validate user's discipline selection against configured rules."""
    cfg = current_app.config.get("DISCIPLINES_CONFIG") or load_disciplines_config()
    rules = cfg.get("selection_rules", {})
    min_sel = rules.get("min_selections", 1)
    max_sel = rules.get("max_selections", 3)

    if len(selected) < min_sel:
        return False, f"Please select at least {min_sel} discipline(s)"
    if len(selected) > max_sel:
        return False, f"Please select no more than {max_sel} discipline(s)"

    valid_ids = [d["id"] for d in cfg.get("disciplines", [])]
    invalid_ids = [d for d in selected if d not in valid_ids]
    if invalid_ids:
        return False, f"Invalid discipline(s): {', '.join(invalid_ids)}"

    return True, "Valid selection"


def get_discipline_vector_db_path(discipline_id: str) -> str | None:
    """Return vector database path for a specific discipline."""
    cfg = current_app.config.get("DISCIPLINES_CONFIG") or load_disciplines_config()
    for discipline in cfg.get("disciplines", []):
        if discipline["id"] == discipline_id:
            return discipline.get("vector_db_path", "")
    return None


def create_organization_vector_db(discipline_id: str, documents: list) -> object:
    """Create or update organization vector database for a specific discipline."""
    from langchain_chroma import Chroma

    vector_db_path = get_discipline_vector_db_path(discipline_id)
    if not vector_db_path:
        raise ValueError(f"Unknown discipline: {discipline_id}")

    persist_dir = os.path.join(".", vector_db_path)
    os.makedirs(persist_dir, exist_ok=True)

    embeddings = current_app.config.get("EMBEDDINGS")
    vector_store = Chroma.from_documents(
        documents, embedding=embeddings, persist_directory=persist_dir
    )
    return vector_store


# ---------------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------------

def _get_timestamp() -> str:
    return time.strftime("%m%d%Y%H%M")


def initialize_session(user: str = "guest") -> str:
    """Initialise a new session folder and persist it in app.config."""
    timestamp = _get_timestamp()
    session_folder = f"{user}_{timestamp}"

    os.makedirs(
        os.path.join(BASE_STORAGE_PATH, "PDF", session_folder), exist_ok=True
    )
    os.makedirs(
        os.path.join(BASE_STORAGE_PATH, "URL", session_folder), exist_ok=True
    )

    current_app.config["LAST_SESSION_FOLDER"] = session_folder
    logger.info("New session folder created: %s", session_folder)
    return session_folder


# ---------------------------------------------------------------------------
# MedicalQueryRouter
# ---------------------------------------------------------------------------

class MedicalQueryRouter:
    """Intelligent router that determines which medical disciplines are relevant for a query."""

    def __init__(self, llm, disciplines_config: dict) -> None:
        self.llm = llm
        self.disciplines = disciplines_config.get("disciplines", [])
        self.discipline_keywords = self._build_keyword_map()

    def _build_keyword_map(self) -> dict:
        return {
            "family_medicine": [
                "primary care", "general practice", "family doctor", "annual checkup",
                "preventive care", "common cold", "flu", "hypertension", "diabetes",
                "vaccination", "routine care", "wellness exam", "physical exam",
                "blood pressure", "cholesterol", "general health",
            ],
            "cardiology": [
                "heart", "cardiac", "cardiovascular", "chest pain", "heart attack",
                "myocardial infarction", "heart failure", "arrhythmia",
                "atrial fibrillation", "coronary", "angina", "pacemaker",
                "cardiologist", "EKG", "ECG", "echocardiogram", "blood pressure",
                "hypertension", "heart rate", "cardiac arrest", "valve", "aorta",
                "coronary artery",
            ],
            "neurology": [
                "brain", "neurological", "nervous system", "stroke", "seizure",
                "epilepsy", "migraine", "headache", "Parkinson's", "Alzheimer's",
                "dementia", "multiple sclerosis", "MS", "neurologist", "MRI brain",
                "CT brain", "memory loss", "confusion", "dizziness", "numbness",
                "tingling", "weakness", "paralysis", "spinal cord", "nerve",
            ],
            "pulmonology": [
                "lung", "pulmonary", "respiratory", "breathing", "breath", "COPD",
                "asthma", "bronchitis", "pneumonia", "emphysema", "IPF",
                "interstitial lung", "pleural", "pleura", "trachea", "bronchial",
                "inhaler", "spirometry", "oxygen", "hypoxia", "dyspnea",
                "shortness of breath", "cough", "wheeze", "wheezing",
                "pulmonologist", "ventilation", "ARDS", "pulmonary fibrosis",
                "sarcoidosis", "alpha-1 antitrypsin", "A1AT",
            ],
            "oncology": [
                "cancer", "tumor", "malignant", "malignancy", "chemotherapy",
                "radiation", "oncology", "carcinoma", "lymphoma", "leukemia",
                "metastasis", "biopsy", "immunotherapy", "targeted therapy",
                "oncologist", "staging", "remission",
            ],
            "diabetes": [
                "diabetes", "diabetic", "insulin", "glucose", "blood sugar",
                "hyperglycemia", "hypoglycemia", "HbA1c", "metformin",
                "type 1 diabetes", "type 2 diabetes", "gestational diabetes",
                "endocrinology", "pancreas",
            ],
            "nephrology": [
                "kidney", "renal", "nephrology", "dialysis", "creatinine",
                "GFR", "proteinuria", "kidney disease", "CKD", "AKI",
                "glomerulonephritis", "nephrologist",
            ],
            "gastroenterology": [
                "stomach", "gastric", "intestine", "bowel", "colon", "liver",
                "hepatic", "GI", "gastrointestinal", "Crohn", "colitis",
                "IBD", "IBS", "gastroenterology", "endoscopy", "colonoscopy",
                "diarrhea", "constipation", "nausea", "vomiting", "acid reflux",
                "GERD", "peptic ulcer",
            ],
            "infectious_disease": [
                "infection", "infectious", "bacteria", "viral", "virus", "sepsis",
                "antibiotic", "antiviral", "HIV", "AIDS", "tuberculosis", "TB",
                "COVID", "SARS", "influenza", "malaria", "fungal", "parasitic",
            ],
            "doctors_files": [
                "my files", "my documents", "uploaded", "document", "file", "PDF",
                "article", "my upload", "personal documents", "doctor's files",
                "my records", "uploaded content", "session files", "my PDFs",
                "document I uploaded", "file I shared", "my data",
            ],
        }

    def _has_session_files(self) -> bool:
        last_folder = current_app.config.get("LAST_SESSION_FOLDER")
        if not last_folder:
            return False
        pdf_path = os.path.join(BASE_STORAGE_PATH, "PDF", last_folder)
        url_path = os.path.join(BASE_STORAGE_PATH, "URL", last_folder)
        pdf_files = (
            [f for f in os.listdir(pdf_path) if f.endswith(".pdf")]
            if os.path.exists(pdf_path)
            else []
        )
        url_files = (
            [f for f in os.listdir(url_path) if f.endswith(".txt")]
            if os.path.exists(url_path)
            else []
        )
        return len(pdf_files) > 0 or len(url_files) > 0

    def analyze_query(self, query: str) -> dict:
        query_lower = query.lower()
        relevant_disciplines: list[str] = []
        confidence_scores: dict[str, float] = {}

        for discipline_id, keywords in self.discipline_keywords.items():
            keyword_matches = sum(1 for kw in keywords if kw in query_lower)
            if keyword_matches > 0:
                # Scale by absolute match count, not fraction of keyword list.
                # 1 specific match → 65%, 2 matches → 80%, 3+ → 90%+
                confidence = min(50 + keyword_matches * 15, 95)
                relevant_disciplines.append(discipline_id)
                confidence_scores[discipline_id] = confidence

        has_files = self._has_session_files()
        if has_files and "doctors_files" not in relevant_disciplines:
            user_file_kws = [
                "my", "document", "file", "upload", "PDF", "article",
                "personal", "doctor", "record",
            ]
            if any(kw in query_lower for kw in user_file_kws):
                relevant_disciplines.append("doctors_files")
                confidence_scores["doctors_files"] = 85

        if not relevant_disciplines:
            # No keyword match — include session files if present, else fall through to default
            if has_files:
                relevant_disciplines.append("doctors_files")
                confidence_scores["doctors_files"] = 75

        if not relevant_disciplines:
            relevant_disciplines = ["family_medicine"]
            confidence_scores["family_medicine"] = 60

        relevant_disciplines.sort(
            key=lambda d: confidence_scores.get(d, 0), reverse=True
        )

        return {
            "disciplines": relevant_disciplines[:2],
            "confidence_scores": confidence_scores,
            "routing_method": "hybrid" if relevant_disciplines else "default",
        }

    def route_with_dept(
        self,
        query: str,
        selected_dept: str | None = None,
    ) -> dict:
        """Hybrid routing combining explicit dept selection, TF-IDF gate, and keyword matching.

        This is the Phase 2-A "01 – Hybrid Router" implementation.

        Priority order:
        1. **Explicit dept selection** (confidence ≈ 0.90) — highest weight.
        2. **TF-IDF lexical gate** — decides whether local or external KB should be queried.
        3. **Keyword matching** (existing ``analyze_query`` logic) — tiebreaker / augmentation.

        Args:
            query:         The user's natural-language medical query.
            selected_dept: Department explicitly chosen by the user in the UI (may be None).

        Returns:
            A dict with keys:
            - ``primary_dept``   (str)  — canonical dept name to route to.
            - ``use_dept_lora``  (bool) — True if a trained LoRA model exists for primary_dept.
            - ``kb_routing``     (str)  — ``"local"`` | ``"external"`` | ``"both"``.
            - ``confidence``     (float) 0-1.
            - ``routing_method`` (str)  — description of signals used.
            - ``disciplines``    (list) — ordered list of relevant discipline IDs (compat shim).
        """
        kb_routing = "external"
        tfidf_score = 0.0

        logger.info(
            "[PHASE2A] HybridRouter.route_with_dept  ENTER  selected_dept=%r  query=%r",
            selected_dept, query[:100],
        )

        # --- Signal 2: TF-IDF lexical gate ---
        rag_manager = current_app.config.get("RAG_MANAGER")
        if rag_manager and hasattr(rag_manager, "lexical_gate"):
            try:
                use_local, tfidf_score = rag_manager.lexical_gate.should_query_local_first(query)
                kb_routing = "local" if use_local else "external"
                logger.info(
                    "[PHASE2A] HybridRouter  SIGNAL-2 TF-IDF  score=%.4f  threshold=%.2f  kb_routing=%s",
                    tfidf_score, rag_manager.lexical_gate.threshold, kb_routing,
                )
            except Exception as exc:
                logger.warning("[PHASE2A] HybridRouter  SIGNAL-2 TF-IDF  ERROR: %s", exc)
        else:
            logger.info("[PHASE2A] HybridRouter  SIGNAL-2 TF-IDF  SKIPPED — no RAG_MANAGER/lexical_gate")

        # --- Signal 1: Explicit dept selection ---
        if selected_dept:
            primary_dept = selected_dept
            confidence = 0.90
            routing_method = "explicit_dept"
            if kb_routing == "local":
                routing_method += "+tfidf_local"
            logger.info(
                "[PHASE2A] HybridRouter  SIGNAL-1 EXPLICIT DEPT  dept=%r  confidence=%.2f",
                primary_dept, confidence,
            )
        else:
            # --- Signal 3: keyword + AI fallback ---
            logger.info("[PHASE2A] HybridRouter  SIGNAL-1 skipped (no explicit dept) → SIGNAL-3 KEYWORD")
            keyword_result = self.analyze_query(query)
            primary_dept_id = keyword_result["disciplines"][0] if keyword_result["disciplines"] else "family_medicine"
            # Map discipline id back to a display name for LoRA lookup
            primary_dept = self._discipline_id_to_dept_name(primary_dept_id)
            confidence = max(keyword_result["confidence_scores"].values(), default=0.60) / 100.0
            routing_method = keyword_result.get("routing_method", "keyword")
            if tfidf_score >= 0.3:
                routing_method += "+tfidf_local"
            logger.info(
                "[PHASE2A] HybridRouter  SIGNAL-3 KEYWORD  primary_disc=%r  primary_dept=%r  conf=%.2f",
                primary_dept_id, primary_dept, confidence,
            )

        # --- Check LoRA availability ---
        use_dept_lora = False
        if _DEPT_MODEL_LOOKUP_AVAILABLE and primary_dept:
            try:
                model_path = _get_best_model_path(primary_dept)
                use_dept_lora = bool(model_path)
                logger.info(
                    "[PHASE2A] HybridRouter  LORA-CHECK  dept=%r  use_dept_lora=%s  model_path=%r",
                    primary_dept, use_dept_lora, model_path,
                )
            except Exception as _le:
                logger.warning("[PHASE2A] HybridRouter  LORA-CHECK  ERROR: %s", _le)
                use_dept_lora = False
        else:
            logger.info(
                "[PHASE2A] HybridRouter  LORA-CHECK  SKIPPED  "
                "(lookup_available=%s  primary_dept=%r)",
                _DEPT_MODEL_LOOKUP_AVAILABLE, primary_dept,
            )

        # Also fall back to kb_routing="both" when tfidf score is borderline
        if 0.2 <= tfidf_score < 0.3:
            kb_routing = "both"

        # Build compat disciplines list
        disciplines = (
            [self._dept_name_to_discipline_id(primary_dept)]
            if primary_dept
            else ["family_medicine"]
        )

        result = {
            "primary_dept": primary_dept,
            "use_dept_lora": use_dept_lora,
            "kb_routing": kb_routing,
            "confidence": round(confidence, 3),
            "routing_method": routing_method,
            "tfidf_score": round(tfidf_score, 4),
            # backward-compat keys consumed by existing query route
            "disciplines": disciplines,
            "confidence_scores": {primary_dept: round(confidence * 100, 1)},
        }
        logger.info(
            "[PHASE2A] HybridRouter.route_with_dept  EXIT  → %s",
            {k: v for k, v in result.items() if k not in ("disciplines", "confidence_scores")},
        )
        return result

    # ------------------------------------------------------------------
    # Department ↔ discipline ID helpers
    # ------------------------------------------------------------------

    def _discipline_id_to_dept_name(self, discipline_id: str) -> str:
        """Map a discipline config id (e.g. ``"cardiology"``) to a dept display name."""
        _DISC_TO_DEPT = {
            "family_medicine": "General Medicine",
            "cardiology": "Cardiology",
            "neurology": "Neurology",
            "pulmonology": "Pulmonology",
            "doctors_files": "General Medicine",
        }
        # Try built-in map first; fall back to title-casing the id
        return _DISC_TO_DEPT.get(discipline_id, discipline_id.replace("_", " ").title())

    def _dept_name_to_discipline_id(self, dept_name: str) -> str:
        """Map a dept display name back to a discipline config id where possible."""
        _DEPT_TO_DISC = {
            "cardiology": "cardiology",
            "neurology": "neurology",
            "pulmonology": "pulmonology",
            "family medicine": "family_medicine",
            "general medicine": "family_medicine",
        }
        return _DEPT_TO_DISC.get(dept_name.lower(), dept_name.lower().replace(" ", "_"))


        try:
            discipline_names = [d["name"] for d in self.disciplines]
            prompt = f"""
            Analyze this medical query and determine which medical specialties are most relevant:
            
            Query: "{query}"
            
            Available specialties: {', '.join(discipline_names)}
            
            Guidelines:
            - If the query mentions "my files", "my documents", "uploaded", or refers to user's personal documents, include "Doctor's Files"
            - If the query is general or could apply to multiple specialties, include Family Medicine
            - If unclear, default to Family Medicine
            - Consider that "Doctor's Files" contains user-uploaded PDFs and documents
            
            Return only the specialty names that are relevant, separated by commas.
            Response format: Specialty1, Specialty2 (max 3)
            """
            response = self.llm.invoke(prompt)
            content = (
                response.content if hasattr(response, "content") else str(response)
            )
            ai_specialties = [s.strip() for s in content.split(",")]
            result: list[str] = []
            for specialty in ai_specialties:
                for discipline in self.disciplines:
                    if discipline["name"].lower() in specialty.lower():
                        result.append(discipline["id"])
                        break
            return result
        except Exception as exc:
            logger.error("AI analysis failed: %s", exc)
            return ["family_medicine"]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@disciplines_bp.route("/", methods=["GET"])
@handle_route_errors
def index():
    """Refresh page to create a new session folder."""
    user = request.args.get("user", "guest")
    initialize_session(user)
    from config import Config  # noqa: PLC0415

    return render_template(
        "index.html",
        yodha_chat_url=Config.YODHA_CHAT_URL,
        doc_patient_v2_url=Config.DOC_PATIENT_V2_URL,
    )


@disciplines_bp.route("/api/login/tenants", methods=["GET"])
def get_login_tenants():
    """Return all hospitals available for the PCES login dropdown."""
    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT tenant_id, tenant_code, tenant_name
                    FROM p_tenant
                    ORDER BY tenant_name, tenant_id
                    """
                )
                rows = cursor.fetchall()

        return jsonify([
            {
                "tenant_id": str(tenant_id),
                "tenant_code": tenant_code or "",
                "tenant_name": tenant_name or "",
            }
            for tenant_id, tenant_code, tenant_name in rows
        ])
    except Exception as exc:
        logger.exception("Unable to load login hospitals: %s", exc)
        return jsonify({"success": False, "message": "Unable to load hospitals"}), 500


@disciplines_bp.route("/api/login", methods=["POST"])
def login():
    """Authenticate a PCES provider against p_party in pces_ehr_ccm."""
    session.pop("pces_identity", None)
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    tenant_id = str(data.get("tenant_id") or "").strip()

    if not username or not password:
        return jsonify({"success": False, "message": "Username and password are required"}), 400

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                columns = _table_columns(cursor, "p_party")
                login_columns = [
                    col for col in ("username", "user_name", "email")
                    if col in columns
                ]
                password_col = _first_existing(columns, ["password_hash", "password"])
                role_col = _first_existing(columns, ["pces_role", "role", "specialty", "department"])

                if not login_columns or not password_col:
                    logger.error(
                        "p_party login schema missing required columns: login_columns=%s password_col=%s",
                        login_columns,
                        password_col,
                    )
                    return jsonify({"success": False, "message": "Login is not configured for the EHR schema"}), 500

                role_expr = role_col if role_col else "party_type"
                username_expr = "username" if "username" in columns else login_columns[0]
                predicates = " OR ".join(f"LOWER({col}) = LOWER(%s)" for col in login_columns)
                params = tuple(username for _ in login_columns)
                cursor.execute(
                    f"""
                    SELECT
                        party_id,
                        party_type,
                        {username_expr} AS login_name,
                        {password_col} AS password_hash,
                        {role_expr} AS pces_role,
                        first_name,
                        middle_name,
                        last_name,
                        email
                    FROM p_party
                    WHERE party_type IN ('DOCTOR', 'NURSE', 'OFFICE_ADMIN', 'PCES_ADMIN')
                      AND COALESCE(is_active, TRUE) = TRUE
                      AND ({predicates})
                    LIMIT 1
                    """,
                    params,
                )
                row = cursor.fetchone()

                if row is not None:
                    (
                        provider_party_id,
                        party_type,
                        db_username,
                        password_hash,
                        pces_role,
                        first_name,
                        middle_name,
                        last_name,
                        email,
                    ) = row
                    if password != password_hash:
                        return jsonify({"success": False, "message": "Invalid username or password"}), 401

                    cursor.execute(
                        """
                        SELECT
                            p_party_tenant.tenant_id,
                            p_tenant.tenant_code,
                            p_tenant.tenant_name
                        FROM p_party_tenant
                        JOIN p_tenant
                          ON p_tenant.tenant_id = p_party_tenant.tenant_id
                        WHERE p_party_tenant.party_id = %s
                          AND CAST(p_party_tenant.tenant_id AS TEXT) = %s
                          AND COALESCE(p_party_tenant.is_active, TRUE) = TRUE
                          AND COALESCE(p_tenant.is_active, TRUE) = TRUE
                          AND p_party_tenant.status = 'ACTIVE'
                          AND p_tenant.status = 'ACTIVE'
                        LIMIT 1
                        """,
                        (provider_party_id, tenant_id),
                    )
                    tenant_row = cursor.fetchone()
                else:
                    tenant_row = None

        if row is None:
            return jsonify({"success": False, "message": "Invalid username or password"}), 401

        # PCES_ADMIN is a global administrator and does not require a hospital membership.
        if party_type == "PCES_ADMIN":
            if str(pces_role or "").upper() != "PCES_ADMIN":
                return jsonify({"success": False, "message": "Invalid administrator role"}), 403
            session["pces_identity"] = {
                "party_id": str(provider_party_id),
                "party_type": "PCES_ADMIN",
                "pces_role": "PCES_ADMIN",
                "tenant_id": None,
            }
            return jsonify({
                "success": True, "username": db_username,
                "party_id": str(provider_party_id), "party_type": "PCES_ADMIN",
                "pces_role": "PCES_ADMIN", "first_name": first_name or "",
                "middle_name": middle_name or "", "last_name": last_name or "",
                "email": email or "", "full_name": " ".join(x for x in (first_name, last_name) if x) or db_username or email or username,
                "tenant_id": None, "tenant_code": "", "tenant_name": "", "hospital_name": "",
            })

        if not tenant_id:
            return jsonify({"success": False, "message": "Hospital is required"}), 400

        if tenant_row is None:
            return jsonify({
                "success": False,
                "message": "The selected hospital is not assigned to this account",
            }), 403

        # Login was authenticated directly against p_party, so preserve the
        # party_type returned by that row. There is no need to re-resolve the
        # same EHR party or derive party_type from an undefined role_tokens set.
        full_name = (
            f"{first_name or ''} {last_name or ''}".strip()
            or db_username
            or email
            or username
        )
        selected_tenant_id, tenant_code, tenant_name = tenant_row

        session["pces_identity"] = {
            "party_id": str(provider_party_id),
            "tenant_id": str(selected_tenant_id),
            "party_type": str(party_type or ""),
            "pces_role": str(pces_role or party_type or ""),
        }
        # Each login gets its own tenant-usage file in Azure.
        from utils.tenant_usage_upload import start_usage_session
        start_usage_session(session, str(selected_tenant_id), str(provider_party_id))
        logger.info(
            "PCES login successful party_id=%s first_name=%r middle_name=%r "
            "last_name=%r pces_role=%r party_type=%r tenant_id=%s "
            "tenant_code=%r tenant_name=%r",
            provider_party_id,
            first_name,
            middle_name,
            last_name,
            pces_role,
            party_type,
            selected_tenant_id,
            tenant_code,
            tenant_name,
        )

        return jsonify({
            "success": True,
            "username": db_username,
            "party_id": str(provider_party_id),
            "party_type": party_type,
            "first_name": first_name or "",
            "middle_name": middle_name or "",
            "last_name": last_name or "",
            "pces_role": pces_role,
            "full_name": full_name,
            "email": email or "",
            "department": pces_role or "",
            "tenant_id": str(selected_tenant_id),
            "tenant_code": tenant_code or "",
            "tenant_name": tenant_name or "",
            "hospital_name": tenant_name or "",
        })
    except Exception as exc:
        logger.error("Login error: %s", exc)
        return jsonify({"success": False, "message": "Server error during login"}), 500




def _session_is_office_admin() -> bool:
    """Return True only for an authenticated Office Admin session."""
    identity = session.get("pces_identity") or {}
    party_type = str(identity.get("party_type") or "").strip().upper()
    roles = {
        token.strip().upper()
        for token in str(identity.get("pces_role") or "").split(",")
        if token.strip()
    }
    return party_type == "OFFICE_ADMIN" or "OFFICE_ADMIN" in roles


def _office_admin_has_tenant(cursor, tenant_id: str) -> bool:
    """Return True when the logged-in Office Admin is actively mapped to tenant_id."""
    identity = session.get("pces_identity") or {}
    admin_party_id = str(identity.get("party_id") or "").strip()
    if not admin_party_id or not tenant_id:
        return False

    cursor.execute(
        """
        SELECT 1
        FROM ehr_ccm_schema.p_party_tenant pt
        JOIN ehr_ccm_schema.p_tenant t
          ON t.tenant_id = pt.tenant_id
        WHERE CAST(pt.party_id AS TEXT) = %s
          AND CAST(pt.tenant_id AS TEXT) = %s
          AND COALESCE(pt.is_active, TRUE) = TRUE
          AND pt.status = 'ACTIVE'
          AND COALESCE(t.is_active, TRUE) = TRUE
          AND t.status = 'ACTIVE'
        LIMIT 1
        """,
        (admin_party_id, tenant_id),
    )
    return cursor.fetchone() is not None


def _party_is_active_in_tenant(cursor, party_id, party_type: str, tenant_id: str) -> bool:
    """Validate that a party has the requested role and an active mapping to tenant_id."""
    cursor.execute(
        """
        SELECT 1
        FROM ehr_ccm_schema.p_party p
        JOIN ehr_ccm_schema.p_party_tenant pt
          ON pt.party_id = p.party_id
        WHERE p.party_id = %s
          AND p.party_type = %s
          AND COALESCE(p.is_active, TRUE) = TRUE
          AND CAST(pt.tenant_id AS TEXT) = %s
          AND COALESCE(pt.is_active, TRUE) = TRUE
          AND pt.status = 'ACTIVE'
        LIMIT 1
        """,
        (party_id, party_type, tenant_id),
    )
    return cursor.fetchone() is not None


def _resolve_tenant_hospital_party(cursor, tenant_id: str):
    """Resolve a tenant to the ORGANIZATION p_party used by schedule/encounter hospital_id.

    Resolution order:
    1. Active ORGANIZATION explicitly mapped to the tenant through p_party_tenant.
    2. Legacy fallback: active ORGANIZATION whose name exactly matches tenant_name.
    """
    tenant_id = str(tenant_id or "").strip()
    if not tenant_id:
        return None

    cursor.execute(
        """
        SELECT
            t.tenant_id,
            t.tenant_name,
            t.tenant_code
        FROM ehr_ccm_schema.p_tenant t
        WHERE CAST(t.tenant_id AS TEXT) = %s
          AND COALESCE(t.is_active, TRUE) = TRUE
          AND t.status = 'ACTIVE'
        LIMIT 1
        """,
        (tenant_id,),
    )
    tenant_row = cursor.fetchone()
    if tenant_row is None:
        return None

    resolved_tenant_id, tenant_name, tenant_code = tenant_row

    cursor.execute(
        """
        SELECT
            org.party_id,
            org.name,
            org.hospital_code,
            org.hospital_location
        FROM ehr_ccm_schema.p_party org
        JOIN ehr_ccm_schema.p_party_tenant pt
          ON pt.party_id = org.party_id
        WHERE org.party_type = 'ORGANIZATION'
          AND COALESCE(org.is_active, TRUE) = TRUE
          AND CAST(pt.tenant_id AS TEXT) = %s
          AND COALESCE(pt.is_active, TRUE) = TRUE
          AND pt.status = 'ACTIVE'
        ORDER BY
            CASE
                WHEN LOWER(COALESCE(org.name, '')) =
                     LOWER(COALESCE(%s, ''))
                THEN 0 ELSE 1
            END,
            org.name
        LIMIT 1
        """,
        (tenant_id, tenant_name),
    )
    hospital_row = cursor.fetchone()

    if hospital_row is None and tenant_name:
        cursor.execute(
            """
            SELECT
                party_id,
                name,
                hospital_code,
                hospital_location
            FROM ehr_ccm_schema.p_party
            WHERE party_type = 'ORGANIZATION'
              AND COALESCE(is_active, TRUE) = TRUE
              AND LOWER(COALESCE(name, '')) = LOWER(%s)
            LIMIT 1
            """,
            (tenant_name,),
        )
        hospital_row = cursor.fetchone()

    if hospital_row is None:
        return {
            "tenant_id": str(resolved_tenant_id),
            "tenant_name": tenant_name or "",
            "tenant_code": tenant_code or "",
            "hospital_id": "",
            "hospital_name": tenant_name or "",
        }

    hospital_id, hospital_name, hospital_code, hospital_location = hospital_row
    return {
        "tenant_id": str(resolved_tenant_id),
        "tenant_name": tenant_name or "",
        "tenant_code": tenant_code or "",
        "hospital_id": str(hospital_id),
        "hospital_name": hospital_name or tenant_name or "",
        "hospital_code": hospital_code or "",
        "hospital_location": hospital_location or "",
    }


def _resolve_session_tenant_hospital(cursor):
    """Resolve the authenticated tenant to its Scheduling ORGANIZATION party."""
    identity = session.get("pces_identity") or {}
    tenant_id = str(identity.get("tenant_id") or "").strip()
    if not tenant_id:
        return None

    return _resolve_tenant_hospital_party(cursor, tenant_id)


@disciplines_bp.route("/api/scheduling/tenant-hospital", methods=["GET"])
@handle_route_errors
def get_scheduling_tenant_hospital():
    """Return the logged-in Office Admin's tenant and Scheduling hospital."""
    if not _session_is_office_admin():
        return jsonify({"error": "Office Admin access is required"}), 403

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                resolved = _resolve_session_tenant_hospital(cursor)

        if resolved is None:
            return jsonify({"error": "Authenticated tenant is unavailable"}), 401

        if not resolved.get("hospital_id"):
            return jsonify({
                "error": (
                    "No active ORGANIZATION party is mapped to the logged-in tenant. "
                    "Add the organization-to-tenant mapping before scheduling."
                ),
                **resolved,
            }), 409

        return jsonify(resolved)

    except Exception as exc:
        logger.exception("Unable to resolve Scheduling tenant hospital: %s", exc)
        return jsonify({"error": "Unable to resolve hospital for this tenant"}), 500


# ============================================================
# Office Admin - Tenant Management
# ============================================================

@disciplines_bp.route("/api/tenants", methods=["GET"])
@handle_route_errors
def get_tenants():
    """Return the tenants the logged-in OFFICE_ADMIN user is mapped to.

    Optional query parameter:
        ?name=<partial tenant name>

    Scope: the session tenant (session["pces_identity"]["tenant_id"]) plus
    every tenant the admin's party_id is actively mapped to in p_party_tenant.
    """
    identity = session.get("pces_identity")
    if not identity or not identity.get("tenant_id"):
        return jsonify({"error": "Please log in to view tenant administration."}), 401

    tenant_id = str(identity["tenant_id"])
    admin_party_id = str(identity.get("party_id") or "").strip()
    tenant_name = (request.args.get("name") or "").strip()

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                sql = """
                    SELECT
                        tenant_id,
                        tenant_code,
                        tenant_name,
                        status,
                        created_at,
                        updated_at,
                        created_by,
                        updated_by,
                        version_no
                    FROM ehr_ccm_schema.p_tenant
                    WHERE COALESCE(is_active, TRUE) = TRUE
                      AND (
                        CAST(tenant_id AS TEXT) = %s
                        OR tenant_id IN (
                            SELECT pt.tenant_id
                            FROM ehr_ccm_schema.p_party_tenant pt
                            WHERE CAST(pt.party_id AS TEXT) = %s
                              AND COALESCE(pt.is_active, TRUE) = TRUE
                              AND pt.status = 'ACTIVE'
                        )
                      )
                """
                params = [tenant_id, admin_party_id]

                if tenant_name:
                    sql += " AND tenant_name ILIKE %s"
                    params.append(f"%{tenant_name}%")

                sql += " ORDER BY tenant_name ASC"

                cursor.execute(sql, tuple(params))
                rows = cursor.fetchall()

        tenants = []

        for (
            row_tenant_id,
            tenant_code,
            tenant_name_value,
            status,
            created_at,
            updated_at,
            created_by,
            updated_by,
            version_no,
        ) in rows:
            tenants.append({
                "tenant_id": str(row_tenant_id),
                "tenant_code": tenant_code or "",
                "tenant_name": tenant_name_value or "",
                "status": status or "",
                "created_at": (
                    created_at.isoformat(timespec="seconds")
                    if created_at
                    else ""
                ),
                "created_date": (
                    created_at.strftime("%Y-%m-%d")
                    if created_at
                    else ""
                ),
                "updated_at": (
                    updated_at.isoformat(timespec="seconds")
                    if updated_at
                    else ""
                ),
                "created_by": created_by or "",
                "updated_by": updated_by or "",
                "version_no": version_no or 1,
            })

        return jsonify(tenants)

    except Exception as exc:
        logger.exception(
            "Unable to retrieve tenant for logged-in tenant_id=%s: %s",
            tenant_id,
            exc,
        )
        return jsonify({"error": "Unable to retrieve tenant"}), 500


@disciplines_bp.route("/api/tenants", methods=["POST"])
@handle_route_errors
def create_tenant():
    """Create a new active tenant and map the creating admin to it."""
    identity = session.get("pces_identity") or {}
    admin_party_id = str(identity.get("party_id") or "").strip()
    if not admin_party_id:
        return jsonify({"error": "Please log in to create a tenant."}), 401

    data = request.get_json(silent=True) or {}

    tenant_name = (data.get("tenant_name") or "").strip()
    tenant_code = (data.get("tenant_code") or "").strip()
    actor = (data.get("actor") or "PCES_UI").strip() or "PCES_UI"

    if not tenant_name:
        return jsonify({"error": "Tenant Name is required"}), 400

    if not tenant_code:
        return jsonify({"error": "Tenant Code Name is required"}), 400

    if len(tenant_name) > 200:
        return jsonify({"error": "Tenant Name cannot exceed 200 characters"}), 400

    if len(tenant_code) > 50:
        return jsonify({"error": "Tenant Code Name cannot exceed 50 characters"}), 400

    new_tenant_id = uuid.uuid4()

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                # Give the user a clean validation error instead of relying only
                # on the unique-constraint exception.
                cursor.execute(
                    """
                    SELECT tenant_id
                    FROM ehr_ccm_schema.p_tenant
                    WHERE UPPER(tenant_code) = UPPER(%s)
                    LIMIT 1
                    """,
                    (tenant_code,),
                )

                if cursor.fetchone():
                    return jsonify({
                        "error": (
                            f"Tenant Code Name '{tenant_code}' already exists. "
                            "Please use a unique tenant code."
                        )
                    }), 409

                cursor.execute(
                    """
                    INSERT INTO ehr_ccm_schema.p_tenant (
                        tenant_id,
                        tenant_code,
                        tenant_name,
                        status,
                        created_at,
                        created_by,
                        is_active,
                        version_no
                    )
                    VALUES (
                        %s, %s, %s, 'ACTIVE',
                        NOW(), %s, TRUE, 1
                    )
                    RETURNING tenant_id
                    """,
                    (
                        new_tenant_id,
                        tenant_code,
                        tenant_name,
                        actor[:100],
                    ),
                )

                inserted = cursor.fetchone()

                # Map the creating admin to the new tenant so it shows up in
                # their Tenant list (GET /api/tenants is scoped by mapping).
                cursor.execute(
                    """
                    INSERT INTO ehr_ccm_schema.p_party_tenant (
                        party_tenant_id,
                        party_id,
                        tenant_id,
                        status,
                        created_at,
                        created_by,
                        is_active,
                        version_no
                    )
                    VALUES (
                        %s, %s, %s, 'ACTIVE',
                        NOW(), %s, TRUE, 1
                    )
                    ON CONFLICT (party_id, tenant_id) DO NOTHING
                    """,
                    (
                        uuid.uuid4(),
                        admin_party_id,
                        new_tenant_id,
                        actor[:100],
                    ),
                )

        return jsonify({
            "success": True,
            "tenant_id": str(inserted[0] if inserted else new_tenant_id),
            "tenant_code": tenant_code,
            "tenant_name": tenant_name,
        }), 201

    except Exception as exc:
        logger.exception("Unable to create tenant: %s", exc)

        # Defensive fallback for a race where another request inserted the
        # same tenant_code after the pre-check.
        if "uk_p_tenant_code" in str(exc) or "duplicate key" in str(exc).lower():
            return jsonify({
                "error": (
                    f"Tenant Code Name '{tenant_code}' already exists. "
                    "Please use a unique tenant code."
                )
            }), 409

        return jsonify({"error": "Unable to create tenant"}), 500


@disciplines_bp.route(
    "/api/tenants/<tenant_id>",
    methods=["PUT"]
)
@handle_route_errors
def update_tenant(tenant_id: str):
    """Update an existing active tenant. tenant_id itself is immutable."""
    try:
        tenant_uuid = uuid.UUID(tenant_id)
    except ValueError:
        return jsonify({"error": "Invalid tenant_id"}), 400

    data = request.get_json(silent=True) or {}

    tenant_name = (data.get("tenant_name") or "").strip()
    tenant_code = (data.get("tenant_code") or "").strip()
    actor = (data.get("actor") or "PCES_UI").strip() or "PCES_UI"

    if not tenant_name:
        return jsonify({"error": "Tenant Name is required"}), 400

    if not tenant_code:
        return jsonify({"error": "Tenant Code Name is required"}), 400

    if len(tenant_name) > 200:
        return jsonify({"error": "Tenant Name cannot exceed 200 characters"}), 400

    if len(tenant_code) > 50:
        return jsonify({"error": "Tenant Code Name cannot exceed 50 characters"}), 400

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT tenant_id
                    FROM ehr_ccm_schema.p_tenant
                    WHERE UPPER(tenant_code) = UPPER(%s)
                      AND tenant_id <> %s
                    LIMIT 1
                    """,
                    (tenant_code, tenant_uuid),
                )

                if cursor.fetchone():
                    return jsonify({
                        "error": (
                            f"Tenant Code Name '{tenant_code}' already exists. "
                            "Please use a unique tenant code."
                        )
                    }), 409

                cursor.execute(
                    """
                    UPDATE ehr_ccm_schema.p_tenant
                    SET
                        tenant_name = %s,
                        tenant_code = %s,
                        updated_at = NOW(),
                        updated_by = %s,
                        version_no = COALESCE(version_no, 0) + 1
                    WHERE tenant_id = %s
                      AND COALESCE(is_active, TRUE) = TRUE
                    RETURNING tenant_id
                    """,
                    (
                        tenant_name,
                        tenant_code,
                        actor[:100],
                        tenant_uuid,
                    ),
                )

                updated = cursor.fetchone()

                if not updated:
                    return jsonify({"error": "Tenant not found"}), 404

        return jsonify({
            "success": True,
            "tenant_id": str(tenant_uuid),
            "tenant_code": tenant_code,
            "tenant_name": tenant_name,
        })

    except Exception as exc:
        logger.exception("Unable to update tenant %s: %s", tenant_id, exc)

        if "uk_p_tenant_code" in str(exc) or "duplicate key" in str(exc).lower():
            return jsonify({
                "error": (
                    f"Tenant Code Name '{tenant_code}' already exists. "
                    "Please use a unique tenant code."
                )
            }), 409

        return jsonify({"error": "Unable to update tenant"}), 500
@disciplines_bp.route("/api/logout", methods=["POST"])
def logout():
    session.pop("pces_identity", None)
    return jsonify({"success": True})


def _party_tenant_condition(party_alias: str = "pp") -> str:
    """SQL EXISTS clause that scopes a p_party alias to the logged-in tenant."""
    return f"""
        EXISTS (
            SELECT 1
            FROM p_party_tenant pt
            WHERE pt.party_id = {party_alias}.party_id
              AND CAST(pt.tenant_id AS TEXT) = %s
              AND COALESCE(pt.is_active, TRUE) = TRUE
              AND pt.status = 'ACTIVE'
        )
    """


def _patient_tenant_condition() -> str:
    """Backward-compatible helper for patient queries using alias pp."""
    return _party_tenant_condition("pp")


@disciplines_bp.route("/api/disciplines", methods=["GET"])
@handle_route_errors
def get_disciplines():
    """Return available disciplines for UI dropdown."""
    try:
        disciplines = get_available_disciplines()
        cfg = current_app.config.get("DISCIPLINES_CONFIG") or load_disciplines_config()
        return jsonify(
            {
                "success": True,
                "disciplines": disciplines,
                "selection_rules": cfg.get("selection_rules", {}),
            }
        )
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


@disciplines_bp.route("/api/validate_disciplines", methods=["POST"])
@handle_route_errors
def validate_disciplines():
    """Validate selected disciplines."""
    try:
        selected = request.json.get("selected_disciplines", [])
        is_valid, message = validate_discipline_selection(selected)
        return jsonify({"success": True, "is_valid": is_valid, "message": message})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


@disciplines_bp.route("/api/set_department", methods=["POST"])
@handle_route_errors
def set_department():
    """Store the user's selected department in app.config for the current session.

    Phase 2-A: '01 – Selects Dept' step.

    Request JSON::

        { "department": "Cardiology", "session_id": "<optional>" }

    Response JSON::

        {
            "success": true,
            "department": "Cardiology",
            "has_trained_model": true,
            "model_path": "sft_models/Cardiology_experiment_1"
        }
    """
    data = request.get_json(silent=True) or {}
    dept = (data.get("department") or "").strip()
    if not dept:
        return jsonify({"success": False, "error": "department is required"}), 400

    current_app.config["ACTIVE_DEPARTMENT"] = dept

    # Reinitialise hybrid router for new dept context
    llm = current_app.config.get("LLM_INSTANCE")
    if llm:
        cfg = current_app.config.get("DISCIPLINES_CONFIG") or load_disciplines_config()
        current_app.config["MEDICAL_ROUTER"] = MedicalQueryRouter(llm, cfg)

    # Check if a trained LoRA model is available for this dept
    model_path = None
    if _DEPT_MODEL_LOOKUP_AVAILABLE:
        try:
            model_path = _get_best_model_path(dept)
        except Exception:
            pass

    logger.info("Active department set to: %s (has_model=%s)", dept, model_path is not None)
    return jsonify({
        "success": True,
        "department": dept,
        "has_trained_model": model_path is not None,
        "model_path": model_path or "",
    })


@disciplines_bp.route("/api/dept_model_status", methods=["GET"])
@handle_route_errors
def dept_model_status():
    """Return whether a trained LoRA model is available for the currently active department.

    Phase 2-A: '02 – Trained Model – Load Dept LoRA' readiness check.

    Query params:
        department (optional): override the active dept for a one-off check.

    Response JSON::

        {
            "success": true,
            "department": "Cardiology",
            "has_trained_model": true,
            "model_path": "sft_models/Cardiology_experiment_1",
            "lora_available": true
        }
    """
    dept = (
        request.args.get("department", "").strip()
        or current_app.config.get("ACTIVE_DEPARTMENT", "")
    )

    if not dept:
        return jsonify({
            "success": True,
            "department": None,
            "has_trained_model": False,
            "model_path": "",
            "lora_available": False,
        })

    model_path = None
    if _DEPT_MODEL_LOOKUP_AVAILABLE:
        try:
            model_path = _get_best_model_path(dept)
        except Exception:
            pass

    return jsonify({
        "success": True,
        "department": dept,
        "has_trained_model": model_path is not None,
        "model_path": model_path or "",
        "lora_available": model_path is not None,
    })
@handle_route_errors
def search_doctors():
    """Search for doctors by first_name and last_name from p_party in pces_ehr_ccm."""
    try:
        query = request.args.get("q", "").strip().lower()
        if not query:
            return jsonify([])

        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                search_query = """
                SELECT DISTINCT first_name, last_name
                FROM p_party
                WHERE party_type = 'DOCTOR'
                  AND COALESCE(is_active, TRUE) = TRUE
                  AND (
                    LOWER(first_name) LIKE %s
                    OR LOWER(last_name) LIKE %s
                    OR LOWER(CONCAT(first_name, ' ', last_name)) LIKE %s
                  )
                ORDER BY first_name, last_name
                LIMIT 10
                """
                pattern = f"%{query}%"
                cursor.execute(search_query, (pattern, pattern, pattern))
                results = cursor.fetchall()

        doctors = [
            {
                "first_name": row[0],
                "last_name": row[1],
                "full_name": f"{row[0]} {row[1]}",
            }
            for row in results
            if row[0] and row[1]
        ]
        return jsonify(doctors)

    except Exception as exc:
        logger.error("Error searching doctors: %s", exc)
        return jsonify({"error": str(exc)}), 500


@disciplines_bp.route("/search_patients", methods=["GET"])
@handle_route_errors
def search_patients():
    """Patient autocomplete — calls the CCM/EHR external API.

    Accepts ?q=<name> and splits it across first_name / last_name.
    Returns max 10 results in [{patient_id, first_name, last_name, full_name}] format.
    """
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify([])

    # Split into first / last guess for the CCM/EHR API
    parts = query.split(None, 1)
    first = parts[0] if parts else ""
    last  = parts[1] if len(parts) > 1 else ""

    try:
        # Try last_name first (more discriminating), then full query as first_name
        results = ccm_ehr_client.search_patients(last_name=query)
        if not results and first:
            results = ccm_ehr_client.search_patients(first_name=first, last_name=last)
        return jsonify(results[:10])

    except CCMEHRAuthError as exc:
        logger.warning("search_patients: CCM/EHR auth error — %s", exc)
        return jsonify({"error": "CCM/EHR token missing or expired. Contact admin.", "auth_error": True}), 401

    except CCMEHRError as exc:
        logger.warning("search_patients: CCM/EHR unavailable — %s", exc)
        return jsonify([])

    except Exception as exc:
        logger.error("search_patients: unexpected error — %s", exc)
        return jsonify([])


@disciplines_bp.route("/api/patients/first20", methods=["GET"])
@handle_route_errors
def get_first_20_patients():
    identity = session.get("pces_identity")
    if not identity:
        return jsonify({"error": "Please log in to view patients"}), 401

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(f"""
    SELECT
        pp.party_id,
        pp.first_name,
        pp.middle_name,
        pp.last_name,
        pp.date_of_birth,
        pp.phone,
        pp.email,
        pa.address_id,
        pa.line1,
        pa.line2,
        pa.city,
        pa.state,
        pa.postal_code,
        pa.country
    FROM p_party pp
    LEFT JOIN p_address pa
        ON pa.party_id = pp.party_id
       AND pa.is_active = true
    WHERE pp.party_type = 'PATIENT'
      AND pp.is_active = true
      AND {_patient_tenant_condition()}
    ORDER BY pp.last_name, pp.first_name
    LIMIT 20
""", (identity["tenant_id"],))

                rows = cursor.fetchall()

        patients = []

        for row in rows:
            (
                party_id,
                first_name,
                middle_name,
                last_name,
                dob,
                phone,
                email,
                address_id,
                address1,
                address2,
                city,
                state,
                postal_code,
                country
            ) = row

            full_name = " ".join(
                x for x in
                [first_name, middle_name, last_name]
                if x
            )

            patients.append({
                "patient_id": str(party_id),
                "first_name": first_name or "",
                "middle_name": middle_name or "",
                "last_name": last_name or "",
                "full_name": full_name,
                "dob": str(dob)[:10] if dob else "",
                "phone": phone or "",
                "email": email or "",
                "address_id": str(address_id) if address_id else "",
                "address1": address1 or "",
                "address2": address2 or "",
                "city": city or "",
                "state": state or "",
                "zip": postal_code or "",
                "country": country or ""
            })

        return jsonify(patients)

    except Exception as exc:
        logger.error("Unable to retrieve first 20 patients: %s", exc)
        return jsonify({"error": str(exc)}), 500
@disciplines_bp.route("/api/doctors/first20", methods=["GET"])
@handle_route_errors
def get_first_20_doctors():
    """Return active doctors assigned to the logged-in tenant."""
    identity = session.get("pces_identity")
    if not identity:
        return jsonify({"error": "Please log in to view doctors"}), 401

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    f"""
                    SELECT
                        pp.party_id,
                        pp.first_name,
                        pp.middle_name,
                        pp.last_name,
                        pp.date_of_birth,
                        pp.phone,
                        pp.email,
                        pa.address_id,
                        pa.line1,
                        pa.line2,
                        pa.city,
                        pa.state,
                        pa.postal_code,
                        pa.country
                    FROM p_party pp
                    LEFT JOIN p_address pa
                      ON pa.party_id = pp.party_id
                     AND pa.is_active = true
                    WHERE pp.party_type = 'DOCTOR'
                      AND pp.is_active = true
                      AND {_party_tenant_condition("pp")}
                    ORDER BY pp.last_name, pp.first_name
                    LIMIT 20
                    """,
                    (identity["tenant_id"],),
                )

                rows = cursor.fetchall()

        doctors = []

        for row in rows:
            (
                party_id,
                first_name,
                middle_name,
                last_name,
                dob,
                phone,
                email,
                address_id,
                address1,
                address2,
                city,
                state,
                postal_code,
                country
            ) = row

            full_name = " ".join(
                x for x in [first_name, middle_name, last_name] if x
            )

            doctors.append({
                "doctor_id": str(party_id),
                "first_name": first_name or "",
                "middle_name": middle_name or "",
                "last_name": last_name or "",
                "full_name": full_name,
                "dob": str(dob)[:10] if dob else "",
                "phone": phone or "",
                "email": email or "",
                "address_id": str(address_id) if address_id else "",
                "address1": address1 or "",
                "address2": address2 or "",
                "city": city or "",
                "state": state or "",
                "zip": postal_code or "",
                "country": country or ""
            })

        return jsonify(doctors)

    except Exception as exc:
        logger.exception("Unable to retrieve first 20 tenant doctors: %s", exc)
        return jsonify({"error": str(exc)}), 500


# ============================================================
# Patient Scheduling - Nurse picker
# ============================================================

@disciplines_bp.route("/api/nurses/first20", methods=["GET"])
@handle_route_errors
def get_first_20_nurses():
    """Return active NURSE parties for the Scheduling nurse picker."""
    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT
                        party_id,
                        first_name,
                        middle_name,
                        last_name,
                        date_of_birth,
                        phone,
                        email
                    FROM ehr_ccm_schema.p_party
                    WHERE party_type = 'NURSE'
                      AND is_active = TRUE
                    ORDER BY last_name, first_name
                    LIMIT 20
                    """
                )
                rows = cursor.fetchall()

        nurses = []

        for (
            party_id,
            first_name,
            middle_name,
            last_name,
            dob,
            phone,
            email,
        ) in rows:
            full_name = " ".join(
                value
                for value in [first_name, middle_name, last_name]
                if value
            )

            nurses.append({
                "nurse_id": str(party_id),
                "first_name": first_name or "",
                "middle_name": middle_name or "",
                "last_name": last_name or "",
                "full_name": full_name,
                "dob": str(dob)[:10] if dob else "",
                "phone": phone or "",
                "email": email or "",
            })

        return jsonify(nurses)

    except Exception as exc:
        logger.exception("Unable to retrieve first 20 nurses: %s", exc)
        return jsonify({"error": str(exc)}), 500
# ============================================================
# Patient -> Doctor relationship
# ============================================================

@disciplines_bp.route(
    "/api/patients/<patient_id>/doctors",
    methods=["GET"]
)
@handle_route_errors
def get_patient_doctors(patient_id: str):
    """Return doctors related to a patient, restricted to the logged-in tenant."""
    identity = session.get("pces_identity")
    if not identity:
        return jsonify({"error": "Please log in to view patient-doctor relationships"}), 401

    tenant_id = identity["tenant_id"]

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    f"""
                    SELECT
                        D.party_id AS provider_id,
                        D.first_name,
                        D.middle_name,
                        D.last_name,
                        E.encounter_type,
                        E.encounter_date
                    FROM p_encounter E
                    JOIN p_party P
                        ON E.patient_id = P.party_id
                    JOIN p_party D
                        ON E.provider_id = D.party_id
                    WHERE P.party_id = %s
                      AND P.party_type = 'PATIENT'
                      AND D.party_type = 'DOCTOR'
                      AND COALESCE(P.is_active, TRUE) = TRUE
                      AND COALESCE(D.is_active, TRUE) = TRUE
                      AND {_party_tenant_condition("P")}
                      AND {_party_tenant_condition("D")}
                    ORDER BY E.encounter_date DESC
                    """,
                    (patient_id, tenant_id, tenant_id),
                )

                rows = cursor.fetchall()

        doctors = []

        for row in rows:
            (
                provider_id,
                first_name,
                middle_name,
                last_name,
                encounter_type,
                encounter_date
            ) = row

            full_name = " ".join(
                x for x in [first_name, middle_name, last_name] if x
            )

            doctors.append({
                "doctor_id": str(provider_id),
                "first_name": first_name or "",
                "middle_name": middle_name or "",
                "last_name": last_name or "",
                "full_name": full_name,
                "encounter_type": encounter_type or "",
                "encounter_dt": str(encounter_date) if encounter_date else ""
            })

        return jsonify(doctors)

    except Exception as exc:
        logger.exception(
            "Unable to retrieve tenant doctors for patient %s: %s",
            patient_id,
            exc,
        )
        return jsonify({"error": str(exc)}), 500


# ============================================================
# Doctor -> Patient relationship
# ============================================================

@disciplines_bp.route(
    "/api/doctors/<doctor_id>/patients",
    methods=["GET"]
)
@handle_route_errors
def get_doctor_patients(doctor_id: str):
    """Return patients related to a doctor, restricted to the logged-in tenant."""
    identity = session.get("pces_identity")
    if not identity:
        return jsonify({"error": "Please log in to view doctor-patient relationships"}), 401

    tenant_id = identity["tenant_id"]

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    f"""
                    SELECT DISTINCT
                        P.party_id AS patient_id,
                        P.first_name,
                        P.middle_name,
                        P.last_name,
                        P.date_of_birth,
                        P.phone,
                        P.email
                    FROM p_encounter E
                    JOIN p_party D
                        ON E.provider_id = D.party_id
                    JOIN p_party P
                        ON E.patient_id = P.party_id
                    WHERE D.party_id = %s
                      AND D.party_type = 'DOCTOR'
                      AND P.party_type = 'PATIENT'
                      AND COALESCE(D.is_active, TRUE) = TRUE
                      AND COALESCE(P.is_active, TRUE) = TRUE
                      AND {_party_tenant_condition("D")}
                      AND {_party_tenant_condition("P")}
                    ORDER BY
                        P.last_name,
                        P.first_name
                    LIMIT 20
                    """,
                    (doctor_id, tenant_id, tenant_id),
                )

                rows = cursor.fetchall()

        patients = []

        for row in rows:
            (
                patient_id,
                first_name,
                middle_name,
                last_name,
                dob,
                phone,
                email
            ) = row

            full_name = " ".join(
                x for x in [first_name, middle_name, last_name] if x
            )

            patients.append({
                "patient_id": str(patient_id),
                "first_name": first_name or "",
                "middle_name": middle_name or "",
                "last_name": last_name or "",
                "full_name": full_name,
                "dob": str(dob)[:10] if dob else "",
                "phone": phone or "",
                "email": email or ""
            })

        return jsonify(patients)

    except Exception as exc:
        logger.exception(
            "Unable to retrieve tenant patients for doctor %s: %s",
            doctor_id,
            exc,
        )
        return jsonify({"error": str(exc)}), 500


# ============================================================
# My Schedule - Doctor / Nurse
# ============================================================

def _get_today_schedule_for_party(party_id: str, party_type: str):
    """Return today's schedule filtered by provider_id (doctor) or nurse_id."""
    try:
        party_uuid = uuid.UUID(party_id)
    except ValueError:
        return None, (jsonify({"error": "Invalid party_id"}), 400)

    party_type = (party_type or "").upper()
    if party_type == "NURSE":
        filter_column = "PS.nurse_id"
    else:
        filter_column = "PS.provider_id"

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    f"""
                    SELECT
                        PS.schedule_id,
                        PS.hospital_id,
                        PS.patient_id,
                        PS.provider_id,
                        PS.nurse_id,
                        PS.appointment_date,
                        PS.appointment_time,
                        PS.pre_notes,
                        PP.first_name,
                        PP.middle_name,
                        PP.last_name,
                        PP.date_of_birth,
                        PP.gender,
                        DP.first_name,
                        DP.middle_name,
                        DP.last_name,
                        NP.first_name,
                        NP.middle_name,
                        NP.last_name
                    FROM ehr_ccm_schema.p_schedule PS
                    JOIN ehr_ccm_schema.p_party PP
                        ON PS.patient_id = PP.party_id
                    LEFT JOIN ehr_ccm_schema.p_party DP
                        ON PS.provider_id = DP.party_id
                    LEFT JOIN ehr_ccm_schema.p_party NP
                        ON PS.nurse_id = NP.party_id
                    WHERE {filter_column} = %s
                      AND PS.appointment_date = CURRENT_DATE
                      AND PS.status = 'SCHEDULED'
                      AND COALESCE(PS.is_active, TRUE) = TRUE
                    ORDER BY PS.appointment_time
                    """,
                    (party_uuid,),
                )
                rows = cursor.fetchall()

        schedule = []
        for row in rows:
            (
                schedule_id,
                hospital_id,
                patient_id,
                provider_id,
                nurse_id,
                appointment_date,
                appointment_time,
                pre_notes,
                first_name,
                middle_name,
                last_name,
                dob,
                gender,
                doctor_first,
                doctor_middle,
                doctor_last,
                nurse_first,
                nurse_middle,
                nurse_last,
            ) = row

            full_name = " ".join(
                value for value in [first_name, middle_name, last_name] if value
            )
            doctor_name = " ".join(
                value for value in [doctor_first, doctor_middle, doctor_last] if value
            )
            nurse_name = " ".join(
                value for value in [nurse_first, nurse_middle, nurse_last] if value
            )

            schedule.append({
                "schedule_id": str(schedule_id),
                "hospital_id": str(hospital_id) if hospital_id else "",
                "patient_id": str(patient_id) if patient_id else "",
                "provider_id": str(provider_id) if provider_id else "",
                "nurse_id": str(nurse_id) if nurse_id else "",
                "appointment_date": (
                    appointment_date.strftime("%Y-%m-%d")
                    if appointment_date else ""
                ),
                "appointment_time": str(appointment_time) if appointment_time else "",
                "pre_notes": pre_notes or "",
                "first_name": first_name or "",
                "middle_name": middle_name or "",
                "last_name": last_name or "",
                "full_name": full_name,
                "dob": str(dob)[:10] if dob else "",
                "gender": gender or "",
                "doctor_name": doctor_name,
                "nurse_name": nurse_name,
            })

        return schedule, None

    except Exception as exc:
        logger.exception(
            "Unable to retrieve %s schedule for %s: %s",
            party_type,
            party_id,
            exc,
        )
        return None, (jsonify({"error": str(exc)}), 500)


@disciplines_bp.route(
    "/api/doctors/<doctor_id>/schedule",
    methods=["GET"]
)
@handle_route_errors
def get_doctor_schedule(doctor_id: str):
    schedule, error = _get_today_schedule_for_party(doctor_id, "DOCTOR")
    if error:
        return error
    return jsonify(schedule)


@disciplines_bp.route(
    "/api/nurses/<nurse_id>/schedule",
    methods=["GET"]
)
@handle_route_errors
def get_nurse_schedule(nurse_id: str):
    schedule, error = _get_today_schedule_for_party(nurse_id, "NURSE")
    if error:
        return error
    return jsonify(schedule)


@disciplines_bp.route(
    "/api/schedules/<schedule_id>/pre-notes",
    methods=["PUT"]
)
@handle_route_errors
def update_schedule_pre_notes(schedule_id: str):
    """Update nurse-entered pre-notes for one schedule row."""
    try:
        schedule_uuid = uuid.UUID(schedule_id)
    except ValueError:
        return jsonify({"error": "Invalid schedule_id"}), 400

    data = request.get_json(silent=True) or {}
    pre_notes = str(data.get("pre_notes") or "")
    updated_by = str(data.get("updated_by") or "PCES_UI").strip() or "PCES_UI"

    if len(pre_notes) > 2000:
        return jsonify({"error": "pre_notes cannot exceed 2000 characters"}), 400

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE ehr_ccm_schema.p_schedule
                    SET pre_notes = %s,
                        updated_at = NOW(),
                        updated_by = %s,
                        version_no = COALESCE(version_no, 0) + 1
                    WHERE schedule_id = %s
                      AND COALESCE(is_active, TRUE) = TRUE
                    RETURNING schedule_id, pre_notes
                    """,
                    (pre_notes or None, updated_by[:100], schedule_uuid),
                )
                row = cursor.fetchone()

        if not row:
            return jsonify({"error": "Schedule record not found"}), 404

        return jsonify({
            "success": True,
            "schedule_id": str(row[0]),
            "pre_notes": row[1] or "",
        })

    except Exception as exc:
        logger.exception("Unable to update pre-notes for %s: %s", schedule_id, exc)
        return jsonify({"error": "Unable to update pre-notes"}), 500


# ============================================================
# Patient Vitals - Nurse Entry / Doctor History
# ============================================================

@disciplines_bp.route(
    "/api/patients/<patient_id>/vitals",
    methods=["POST"]
)
@handle_route_errors
def save_patient_vitals(patient_id: str):
    """Insert one nurse-entered vital-sign snapshot into p_vitals."""
    try:
        patient_uuid = uuid.UUID(patient_id)
    except ValueError:
        return jsonify({"error": "Invalid patient_id"}), 400

    data = request.get_json(silent=True) or {}
    provider_id = (data.get("provider_id") or "").strip()
    nurse_id = (data.get("nurse_id") or "").strip()
    encounter_id = (data.get("encounter_id") or "").strip()
    created_by = (data.get("created_by") or "PCES_UI").strip() or "PCES_UI"
    measurement_raw = (data.get("measurement_datetime") or "").strip()
    vitals = data.get("vitals") or []

    if not isinstance(vitals, list) or not vitals:
        return jsonify({"error": "At least one vital value is required"}), 400

    try:
        provider_uuid = uuid.UUID(provider_id) if provider_id else None
        nurse_uuid = uuid.UUID(nurse_id) if nurse_id else None
        encounter_uuid = uuid.UUID(encounter_id) if encounter_id else None
    except ValueError:
        return jsonify({"error": "provider_id, nurse_id or encounter_id is not a valid UUID"}), 400

    try:
        measurement_dt = (
            datetime.fromisoformat(measurement_raw.replace("Z", "+00:00"))
            if measurement_raw
            else datetime.now()
        )
        if measurement_dt.tzinfo is not None:
            measurement_dt = measurement_dt.replace(tzinfo=None)
    except ValueError:
        return jsonify({"error": "measurement_datetime must be ISO formatted"}), 400

    # Verify patient and nurse/provider IDs when provided.
    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT 1
                    FROM ehr_ccm_schema.p_party
                    WHERE party_id = %s
                      AND party_type = 'PATIENT'
                      AND COALESCE(is_active, TRUE) = TRUE
                    LIMIT 1
                    """,
                    (patient_uuid,),
                )
                if cursor.fetchone() is None:
                    return jsonify({"error": "Patient record not found"}), 404

                if nurse_uuid:
                    cursor.execute(
                        """
                        SELECT 1
                        FROM ehr_ccm_schema.p_party
                        WHERE party_id = %s
                          AND party_type = 'NURSE'
                          AND COALESCE(is_active, TRUE) = TRUE
                        LIMIT 1
                        """,
                        (nurse_uuid,),
                    )
                    if cursor.fetchone() is None:
                        return jsonify({"error": "Nurse record not found"}), 400

                inserted_ids = []
                for item in vitals:
                    vital_type = str(item.get("vital_type") or "").strip()
                    value = str(item.get("value") or "").strip()
                    uom = str(item.get("uom") or "").strip()
                    notes = str(item.get("notes") or "").strip()

                    if not vital_type or not value:
                        continue

                    new_vital_id = uuid.uuid4()
                    cursor.execute(
                        """
                        INSERT INTO ehr_ccm_schema.p_vitals (
                            vital_id,
                            patient_id,
                            encounter_id,
                            vital_type,
                            value,
                            uom,
                            measurement_datetime,
                            source,
                            notes,
                            created_at,
                            created_by,
                            is_active,
                            version_no
                        )
                        VALUES (
                            %s, %s, %s, %s, %s, %s, %s,
                            'NURSE', %s, NOW(), %s, TRUE, 1
                        )
                        """,
                        (
                            new_vital_id,
                            patient_uuid,
                            encounter_uuid,
                            vital_type[:50],
                            value[:100],
                            uom[:100] or None,
                            measurement_dt,
                            notes[:1000] or None,
                            created_by[:100],
                        ),
                    )
                    inserted_ids.append(str(new_vital_id))

        if not inserted_ids:
            return jsonify({"error": "No non-empty vital values were supplied"}), 400

        return jsonify({
            "success": True,
            "patient_id": str(patient_uuid),
            "provider_id": str(provider_uuid) if provider_uuid else "",
            "nurse_id": str(nurse_uuid) if nurse_uuid else "",
            "measurement_datetime": measurement_dt.isoformat(timespec="seconds"),
            "inserted_count": len(inserted_ids),
            "vital_ids": inserted_ids,
        }), 201

    except Exception as exc:
        logger.exception("Unable to save vitals for patient %s: %s", patient_id, exc)
        return jsonify({"error": "Unable to save patient vitals"}), 500


@disciplines_bp.route(
    "/api/patients/<patient_id>/vitals-history",
    methods=["GET"]
)
@handle_route_errors
def get_patient_vitals_history(patient_id: str):
    """Return the latest N distinct calendar-day vital snapshots for a patient.

    Each p_vitals row stores one vital_type/value.  For the Doctor My Schedule
    view, rows are grouped by measurement calendar date so the UI can transpose
    them into date columns, newest date on the left.
    """
    try:
        patient_uuid = uuid.UUID(patient_id)
    except ValueError:
        return jsonify({"error": "Invalid patient_id"}), 400

    try:
        limit = max(1, min(int(request.args.get("limit", 5)), 10))
    except ValueError:
        limit = 5

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    WITH latest_dates AS (
                        SELECT DISTINCT
                            measurement_datetime::date AS measurement_date
                        FROM ehr_ccm_schema.p_vitals
                        WHERE patient_id = %s
                          AND COALESCE(is_active, TRUE) = TRUE
                          AND measurement_datetime IS NOT NULL
                        ORDER BY measurement_date DESC
                        LIMIT %s
                    )
                    SELECT
                        PV.vital_id,
                        PV.vital_type,
                        PV.value,
                        PV.uom,
                        PV.measurement_datetime,
                        PV.abnormal_flag,
                        PV.notes
                    FROM ehr_ccm_schema.p_vitals PV
                    JOIN latest_dates LD
                      ON PV.measurement_datetime::date = LD.measurement_date
                    WHERE PV.patient_id = %s
                      AND COALESCE(PV.is_active, TRUE) = TRUE
                      AND PV.measurement_datetime IS NOT NULL
                    ORDER BY
                        PV.measurement_datetime::date DESC,
                        PV.measurement_datetime DESC,
                        PV.created_at DESC
                    """,
                    (patient_uuid, limit, patient_uuid),
                )
                rows = cursor.fetchall()

        snapshots = []
        by_date = {}

        for (
            vital_id,
            vital_type,
            value,
            uom,
            measured_at,
            abnormal_flag,
            notes,
        ) in rows:
            date_key = measured_at.strftime("%Y-%m-%d")

            if date_key not in by_date:
                snapshot = {
                    "date": date_key,
                    "display_date": measured_at.strftime("%m/%d/%Y"),
                    "measurement_datetime": measured_at.isoformat(timespec="seconds"),
                    "values": {},
                }
                by_date[date_key] = snapshot
                snapshots.append(snapshot)

            snapshot = by_date[date_key]
            key = vital_type or "Other"

            # Rows are newest first within each calendar day.  Keep the latest
            # measurement for each vital type on that date.
            if key not in snapshot["values"]:
                snapshot["values"][key] = {
                    "value": value or "",
                    "uom": uom or "",
                    "abnormal_flag": bool(abnormal_flag),
                    "notes": notes or "",
                    "vital_id": str(vital_id),
                    "measurement_datetime": measured_at.isoformat(timespec="seconds"),
                }

        return jsonify(snapshots)

    except Exception as exc:
        logger.exception(
            "Unable to load vitals history for patient %s: %s",
            patient_id,
            exc,
        )
        return jsonify({"error": "Unable to load patient vitals history"}), 500


# ============================================================
# Patient Encounter - Phase 1 (read-only)
# ============================================================

@disciplines_bp.route(
    "/api/patients/<patient_id>/encounter-view",
    methods=["GET"]
)
@handle_route_errors
def get_patient_encounter_view(patient_id: str):
    """Return selected patient demographics and the latest 10 encounters."""

    try:
        patient_uuid = uuid.UUID(patient_id)
    except ValueError:
        return jsonify({"error": "Invalid patient_id"}), 400

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:

                # Top applet: read-only patient demographics.
                cursor.execute(
                    """
                    SELECT
                        PP.first_name,
                        PP.middle_name,
                        PP.last_name,
                        PA.line1,
                        PA.line2,
                        PA.city,
                        PA.state,
                        PP.phone,
                        PP.email,
                        PP.date_of_birth
                    FROM ehr_ccm_schema.p_party PP
                    LEFT JOIN ehr_ccm_schema.p_address PA
                        ON PA.party_id = PP.party_id
                       AND COALESCE(PA.is_active, TRUE) = TRUE
                    WHERE PP.party_id = %s
                      AND PP.party_type = 'PATIENT'
                    LIMIT 1
                    """,
                    (patient_uuid,)
                )

                patient_row = cursor.fetchone()

                if patient_row is None:
                    return jsonify({"error": "Patient not found"}), 404

                (
                    first_name,
                    middle_name,
                    last_name,
                    address1,
                    address2,
                    city,
                    state,
                    phone,
                    email,
                    dob,
                ) = patient_row

                # Bottom applet: latest 10 encounters for selected patient.
                # Hospital name comes from the ORGANIZATION party referenced
                # by p_encounter.hospital_id.
                cursor.execute(
                    """
                    SELECT
                        PE.encounter_id,
                        H.name AS hospital_name,
                        PE.provider_id,
                        PE.encounter_date,
                        PE.notes,
                        PE.created_by,
                        PE.updated_by
                    FROM ehr_ccm_schema.p_encounter PE
                    LEFT JOIN ehr_ccm_schema.p_party H
                        ON H.party_id = PE.hospital_id
                       AND H.party_type = 'ORGANIZATION'
                    WHERE PE.patient_id = %s
                      AND COALESCE(PE.is_active, TRUE) = TRUE
                    ORDER BY PE.encounter_date DESC
                    LIMIT 10
                    """,
                    (patient_uuid,)
                )

                encounter_rows = cursor.fetchall()

        patient = {
            "patient_id": str(patient_uuid),
            "first_name": first_name or "",
            "middle_name": middle_name or "",
            "last_name": last_name or "",
            "address1": address1 or "",
            "address2": address2 or "",
            "city": city or "",
            "state": state or "",
            "phone": phone or "",
            "email": email or "",
            "dob": str(dob)[:10] if dob else "",
        }

        encounters = []

        for (
            encounter_id,
            hospital_name,
            provider_id,
            encounter_date,
            notes,
            created_by,
            updated_by,
        ) in encounter_rows:

            encounters.append({
                "encounter_id": str(encounter_id),
                "hospital_name": hospital_name or "",
                "provider_id": str(provider_id) if provider_id else "",
                "date": (
                    encounter_date.strftime("%Y-%m-%d")
                    if encounter_date
                    else ""
                ),
                "time": (
                    encounter_date.strftime("%I:%M %p")
                    if encounter_date
                    else ""
                ),
                "notes": notes or "",
                "created_by": created_by or "",
                "updated_by": updated_by or "",
            })

        return jsonify({
            "patient": patient,
            "encounters": encounters,
        })

    except Exception as exc:
        logger.exception(
            "Unable to retrieve Encounter view for patient %s: %s",
            patient_id,
            exc
        )
        return jsonify({"error": str(exc)}), 500


# ============================================================
# My Schedule - Bottom Applet (Patient Diagnosis History)
# ============================================================

@disciplines_bp.route(
    "/api/patients/<patient_id>/diagnosis-history",
    methods=["GET"]
)
@handle_route_errors
def get_my_schedule_patient_diagnosis_history(patient_id: str):
    """
    Return the latest four diagnosis-linked encounters for a selected patient.

    Start from p_diagnosis as required, join to p_encounter through encounter_id,
    then use p_encounter for patient_id, encounter_date, and notes. DISTINCT
    prevents duplicate encounter rows when one encounter has multiple diagnoses.
    """
    try:
        patient_uuid = uuid.UUID(patient_id)
    except ValueError:
        return jsonify({"error": "Invalid patient_id"}), 400

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT DISTINCT
                        PE.encounter_id,
                        PE.encounter_date AS appointment_date,
                        PE.notes
                    FROM ehr_ccm_schema.p_diagnosis PD
                    JOIN ehr_ccm_schema.p_encounter PE
                        ON PD.encounter_id = PE.encounter_id
                    WHERE PE.patient_id = %s
                    ORDER BY PE.encounter_date DESC
                    LIMIT 4
                    """,
                    (patient_uuid,)
                )

                rows = cursor.fetchall()

        history = []

        for encounter_id, appointment_date, notes in rows:
            history.append({
                "encounter_id": str(encounter_id),
                "appointment_date": (
                    appointment_date.strftime("%Y-%m-%d")
                    if appointment_date
                    else ""
                ),
                "notes": notes or ""
            })

        return jsonify(history)

    except Exception as exc:
        logger.exception(
            "Unable to retrieve diagnosis history for patient %s: %s",
            patient_id,
            exc
        )
        return jsonify({"error": str(exc)}), 500


# ============================================================
# Patient Scheduling - Create / Insert Appointment
# ============================================================

@disciplines_bp.route("/api/schedules", methods=["POST"])
@handle_route_errors
def create_schedule():
    """Create one appointment in p_schedule and its planned encounter.

    Scheduling is restricted to Office Admin users. The hospital is resolved
    server-side from the authenticated tenant instead of trusting browser data.
    """
    if not _session_is_office_admin():
        return jsonify({"error": "Office Admin access is required"}), 403

    data = request.get_json(silent=True) or {}

    patient_id = (data.get("patient_id") or "").strip()
    provider_id = (data.get("provider_id") or "").strip()
    nurse_id = (data.get("nurse_id") or "").strip()
    requested_tenant_id = (data.get("tenant_id") or "").strip()
    requested_hospital_id = (data.get("hospital_id") or "").strip()
    appointment_date = (data.get("appointment_date") or "").strip()
    appointment_time = (data.get("appointment_time") or "").strip()
    visit_type = (data.get("visit_type") or "").strip()
    notes = (data.get("notes") or "").strip()
    created_by = (data.get("created_by") or "PCES_UI").strip() or "PCES_UI"

    # Scheduling is currently creating only active SCHEDULED rows.
    status = "SCHEDULED"

    required = {
        "patient_id": patient_id,
        "provider_id": provider_id,
        "nurse_id": nurse_id,
        "tenant_id": requested_tenant_id,
        "hospital_id": requested_hospital_id,
        "appointment_date": appointment_date,
        "appointment_time": appointment_time,
        "visit_type": visit_type,
    }

    missing = [name for name, value in required.items() if not value]
    if missing:
        return jsonify({
            "error": f"Missing required field(s): {', '.join(missing)}"
        }), 400

    # Validate UUIDs before they reach PostgreSQL.
    try:
        patient_uuid = uuid.UUID(patient_id)
        provider_uuid = uuid.UUID(provider_id)
        nurse_uuid = uuid.UUID(nurse_id)
    except ValueError:
        return jsonify({
            "error": (
                "patient_id, provider_id and nurse_id must be valid UUIDs"
            )
        }), 400

    try:
        parsed_date = date_cls.fromisoformat(appointment_date)
    except ValueError:
        return jsonify({
            "error": "appointment_date must be in YYYY-MM-DD format"
        }), 400

    try:
        parsed_time = datetime.strptime(appointment_time, "%H:%M").time()
    except ValueError:
        return jsonify({
            "error": "appointment_time must be in HH:MM format"
        }), 400

    new_schedule_id = uuid.uuid4()
    new_encounter_id = uuid.uuid4()

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:

                if not _office_admin_has_tenant(cursor, requested_tenant_id):
                    return jsonify({
                        "error": "The selected hospital/tenant is not assigned to this Office Admin"
                    }), 403

                # The Scheduling picker is tenant-based, but p_schedule.hospital_id
                # and p_encounter.hospital_id use an ORGANIZATION p_party.party_id.
                # Resolve the selected tenant to that organization server-side.
                if requested_hospital_id != requested_tenant_id:
                    return jsonify({
                        "error": "Selected hospital does not match the selected tenant"
                    }), 400

                resolved_hospital = _resolve_tenant_hospital_party(
                    cursor,
                    requested_tenant_id,
                )
                if not resolved_hospital or not resolved_hospital.get("hospital_id"):
                    return jsonify({
                        "error": (
                            "The selected tenant is valid, but no active ORGANIZATION "
                            "party could be resolved for it. Map an ORGANIZATION party "
                            "to this tenant (or use the same organization/tenant name) "
                            "before saving a schedule."
                        ),
                        "tenant_id": requested_tenant_id,
                        "tenant_name": (
                            resolved_hospital.get("tenant_name", "")
                            if resolved_hospital else ""
                        ),
                    }), 409

                hospital_uuid = uuid.UUID(resolved_hospital["hospital_id"])

                # Doctor and Nurse must belong to that same selected hospital tenant.
                for party_uuid, party_type, field_name in (
                    (provider_uuid, "DOCTOR", "provider_id"),
                    (nurse_uuid, "NURSE", "nurse_id"),
                ):
                    if not _party_is_active_in_tenant(
                        cursor, party_uuid, party_type, requested_tenant_id
                    ):
                        return jsonify({
                            "error": (
                                f"Invalid {field_name}: the selected {party_type.lower()} "
                                "is not assigned to the selected hospital"
                            )
                        }), 403

                # Patient must still be an active patient record.
                cursor.execute(
                    """
                    SELECT 1
                    FROM ehr_ccm_schema.p_party
                    WHERE party_id = %s
                      AND party_type = 'PATIENT'
                      AND COALESCE(is_active, TRUE) = TRUE
                    LIMIT 1
                    """,
                    (patient_uuid,),
                )
                if cursor.fetchone() is None:
                    return jsonify({"error": "Invalid patient_id"}), 400

                # Re-check availability at save time. This prevents an obviously
                # stale UI slot from being inserted as a second active booking.
                cursor.execute(
                    """
                    SELECT schedule_id
                    FROM ehr_ccm_schema.p_schedule
                    WHERE provider_id = %s
                      AND appointment_date = %s
                      AND appointment_time = %s
                      AND is_active = TRUE
                      AND status = 'SCHEDULED'
                    LIMIT 1
                    """,
                    (provider_uuid, parsed_date, parsed_time),
                )

                existing = cursor.fetchone()
                if existing:
                    return jsonify({
                        "error": "This appointment slot is already booked.",
                        "schedule_id": str(existing[0]),
                    }), 409

                cursor.execute(
                    """
                    INSERT INTO ehr_ccm_schema.p_schedule (
                        schedule_id,
                        hospital_id,
                        patient_id,
                        provider_id,
                        nurse_id,
                        appointment_date,
                        appointment_time,
                        status,
                        created_at,
                        created_by,
                        is_active,
                        version_no
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s,
                        NOW(), %s, TRUE, 1
                    )
                    RETURNING schedule_id
                    """,
                    (
                        new_schedule_id,
                        hospital_uuid,
                        patient_uuid,
                        provider_uuid,
                        nurse_uuid,
                        parsed_date,
                        parsed_time,
                        status,
                        created_by[:100],
                    ),
                )

                inserted = cursor.fetchone()

                # Create the corresponding planned encounter using the same
                # patient / provider / hospital and appointment date.
                cursor.execute(
                    """
                    INSERT INTO ehr_ccm_schema.p_encounter (
                        encounter_id,
                        patient_id,
                        provider_id,
                        hospital_id,
                        encounter_type,
                        notes,
                        encounter_date,
                        created_by
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    RETURNING encounter_id
                    """,
                    (
                        new_encounter_id,
                        patient_uuid,
                        provider_uuid,
                        hospital_uuid,
                        visit_type[:100],
                        notes[:500] or None,
                        parsed_date,
                        created_by[:100],
                    ),
                )

                encounter_inserted = cursor.fetchone()

        return jsonify({
            "success": True,
            "schedule_id": str(inserted[0] if inserted else new_schedule_id),
            "nurse_id": str(nurse_uuid),
            "encounter_id": str(
                encounter_inserted[0]
                if encounter_inserted
                else new_encounter_id
            ),
            "message": "Appointment and encounter created successfully.",
        }), 201

    except Exception as exc:
        logger.exception("Unable to create schedule / encounter: %s", exc)
        return jsonify({
            "error": "Unable to create appointment schedule and encounter"
        }), 500


# ============================================================
# Doctor Schedule by Date - Patient Scheduling Stage A
# ============================================================

@disciplines_bp.route(
    "/api/doctors/<doctor_id>/schedule-by-date",
    methods=["GET"]
)
@handle_route_errors
def get_doctor_schedule_by_date(doctor_id: str):
    """Return active p_schedule rows for one doctor on one date."""
    appointment_date = (request.args.get("date") or "").strip()

    if not appointment_date:
        return jsonify({"error": "date is required"}), 400

    try:
        # Validate YYYY-MM-DD before sending the value to PostgreSQL.
        parsed_date = date_cls.fromisoformat(appointment_date)
    except ValueError:
        return jsonify({
            "error": "date must be in YYYY-MM-DD format"
        }), 400

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT
                        s.schedule_id,
                        s.appointment_date,
                        s.appointment_time,
                        s.patient_id,
                        CONCAT_WS(
                            ' ',
                            p.first_name,
                            p.middle_name,
                            p.last_name
                        ) AS patient_name,
                        s.status
                    FROM ehr_ccm_schema.p_schedule s
                    LEFT JOIN ehr_ccm_schema.p_party p
                        ON p.party_id = s.patient_id
                    WHERE s.provider_id = %s
                      AND s.appointment_date = %s
                      AND s.is_active = TRUE
                    ORDER BY s.appointment_time
                    """,
                    (doctor_id, parsed_date)
                )

                rows = cursor.fetchall()

        # Stage B (temporary availability model):
        # Build a full 30-minute workday and mark gaps as available.
        # These hours can later be replaced by doctor-specific availability.
        WORK_DAY_START = "09:00"
        WORK_DAY_END = "18:00"
        SLOT_MINUTES = 30

        booked_slots = {}

        for row in rows:
            (
                schedule_id,
                schedule_date,
                appointment_time,
                patient_id,
                patient_name,
                status
            ) = row

            if not appointment_time:
                continue

            time_key = appointment_time.strftime("%H:%M")

            booked_slots[time_key] = {
                "schedule_id": str(schedule_id),
                "appointment_date": (
                    schedule_date.isoformat()
                    if schedule_date
                    else appointment_date
                ),
                "appointment_time": time_key,
                "patient_id": (
                    str(patient_id)
                    if patient_id
                    else ""
                ),
                "patient_name": patient_name or "",
                "status": status or "",
                "available": False
            }

        schedule = []
        current_slot = datetime.strptime(WORK_DAY_START, "%H:%M")
        final_slot = datetime.strptime(WORK_DAY_END, "%H:%M")

        while current_slot <= final_slot:
            time_key = current_slot.strftime("%H:%M")

            if time_key in booked_slots:
                schedule.append(booked_slots[time_key])
            else:
                schedule.append({
                    "schedule_id": "",
                    "appointment_date": appointment_date,
                    "appointment_time": time_key,
                    "patient_id": "",
                    "patient_name": "Spot Available",
                    "status": "AVAILABLE",
                    "available": True
                })

            current_slot += timedelta(minutes=SLOT_MINUTES)

        return jsonify(schedule)

    except Exception as exc:
        logger.exception(
            "Unable to retrieve schedule for doctor %s on %s: %s",
            doctor_id,
            appointment_date,
            exc
        )
        return jsonify({"error": str(exc)}), 500


# ---------------------------------------------------------------------------
# Patient / Doctor CRUD routes used by the Patient/Doctor data panel
# ---------------------------------------------------------------------------



def _entity_payload() -> dict:
    """Normalize the Patient/Doctor form payload from index.html."""
    data = request.get_json(silent=True) or {}
    return {
        "address_id": (data.get("address_id") or "").strip() or None,
        "first_name": (data.get("first_name") or "").strip(),
        "middle_name": (data.get("middle_name") or "").strip(),
        "last_name": (data.get("last_name") or "").strip(),
        "dob": (data.get("dob") or "").strip() or None,
        "phone": (data.get("phone") or "").strip(),
        "email": (data.get("email") or "").strip(),
        "address1": (data.get("address1") or "").strip(),
        "address2": (data.get("address2") or "").strip(),
        # Existing code in this module proves line1/city/state/postal_code.
        # No line2 column is assumed until the DB schema confirms one.
        "city": (data.get("city") or "").strip(),
        "state": (data.get("state") or "").strip(),
        "zip": (data.get("zip") or "").strip(),
        "country": (data.get("country") or "").strip(),
    }


def _validate_entity_payload(data: dict):
    if not data["first_name"] or not data["last_name"]:
        return jsonify({
            "success": False,
            "error": "First Name and Last Name are required."
        }), 400
    return None


def _upsert_party_address(cursor, party_id: str, data: dict) -> None:
    address_id = data.get("address_id")

    # Existing address: update exact row
    if address_id:
        cursor.execute(
            """
            UPDATE p_address
            SET line1 = %s,
                line2 = %s,
                city = %s,
                state = %s,
                postal_code = %s,
                country = COALESCE(NULLIF(%s, ''), country),
                updated_at = CURRENT_TIMESTAMP
            WHERE address_id = %s
            """,
            (
                data["address1"],
                data["address2"],
                data["city"],
                data["state"],
                data["zip"],
                data.get("country") or "",
                address_id
            ),
        )

        if cursor.rowcount == 0:
            raise ValueError(
                f"Address {address_id} was not found for party {party_id}"
            )

        return

    # No address_id means this is genuinely a new address
    new_address_id = str(uuid.uuid4())

    cursor.execute(
        """
        INSERT INTO p_address (
            address_id,
            party_id,
            line1,
            line2,
            city,
            state,
            postal_code,
            country,
            is_active,
            created_at,
            updated_at,
            version_no
        )
        VALUES (
            %s, %s, %s, %s, %s, %s, %s,
            %s,
            true,
            CURRENT_TIMESTAMP,
            CURRENT_TIMESTAMP,
            1
        )
        """,
        (
            new_address_id,
            party_id,
            data["address1"],
            data["address2"],
            data["city"],
            data["state"],
            data["zip"],
            data.get("country") or "USA",
        ),
    )
def _create_party(party_type: str):
    """Create a patient/doctor and map the new party to the logged-in tenant."""
    identity = session.get("pces_identity")
    if not identity or not identity.get("tenant_id"):
        return jsonify({
            "success": False,
            "error": "Please log in and select an organization before inserting records."
        }), 401

    data = _entity_payload()
    validation_error = _validate_entity_payload(data)
    if validation_error:
        return validation_error

    party_id = str(uuid.uuid4())
    party_tenant_id = str(uuid.uuid4())
    tenant_id = str(identity["tenant_id"])
    actor_party_id = str(identity.get("party_id") or "")
    created_by = actor_party_id[:100] if actor_party_id else "PCES_UI"

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO p_party (
                        party_id,
                        party_type,
                        first_name,
                        middle_name,
                        last_name,
                        date_of_birth,
                        phone,
                        email,
                        is_active
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, TRUE)
                    """,
                    (
                        party_id,
                        party_type,
                        data["first_name"],
                        data["middle_name"] or None,
                        data["last_name"],
                        data["dob"],
                        data["phone"] or None,
                        data["email"] or None,
                    ),
                )

                _upsert_party_address(cursor, party_id, data)

                cursor.execute(
                    """
                    INSERT INTO p_party_tenant (
                        party_tenant_id,
                        party_id,
                        tenant_id,
                        status,
                        created_at,
                        created_by,
                        is_active,
                        version_no
                    )
                    VALUES (
                        %s,
                        %s,
                        %s,
                        'ACTIVE',
                        NOW(),
                        %s,
                        TRUE,
                        1
                    )
                    """,
                    (
                        party_tenant_id,
                        party_id,
                        tenant_id,
                        created_by,
                    ),
                )

        logger.info(
            "Created %s party_id=%s and mapped to tenant_id=%s party_tenant_id=%s",
            party_type,
            party_id,
            tenant_id,
            party_tenant_id,
        )

        return jsonify({
            "success": True,
            "message": f"{party_type.title()} created successfully.",
            "party_id": party_id,
            "tenant_id": tenant_id,
            "party_tenant_id": party_tenant_id,
        }), 201

    except Exception as exc:
        logger.exception(
            "Unable to create %s for tenant %s: %s",
            party_type,
            tenant_id,
            exc,
        )
        return jsonify({
            "success": False,
            "error": str(exc),
        }), 500


def _update_party(party_id: str, party_type: str):
    data = _entity_payload()
    validation_error = _validate_entity_payload(data)
    if validation_error:
        return validation_error

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE p_party
                    SET first_name = %s,
                        middle_name = %s,
                        last_name = %s,
                        date_of_birth = %s,
                        phone = %s,
                        email = %s
                    WHERE party_id = %s
                    """,
                    (
                        data["first_name"],
                        data["middle_name"] or None,
                        data["last_name"],
                        data["dob"],
                        data["phone"] or None,
                        data["email"] or None,
                        party_id
                    ),
                )

                if cursor.rowcount == 0:
                    return jsonify({
                        "success": False,
                        "error": f"{party_type.title()} record not found."
                    }), 404

                _upsert_party_address(cursor, party_id, data)

        logger.info("Updated %s party_id=%s", party_type, party_id)
        return jsonify({
            "success": True,
            "message": f"{party_type.title()} updated successfully.",
            "party_id": party_id,
        })

    except Exception as exc:
        logger.exception("Unable to update %s %s: %s", party_type, party_id, exc)
        return jsonify({
            "success": False,
            "error": str(exc),
        }), 500


@disciplines_bp.route("/api/patients", methods=["POST"])
@handle_route_errors
def create_patient():
    return _create_party("PATIENT")


@disciplines_bp.route("/api/patients/<party_id>", methods=["PUT"])
@handle_route_errors
def update_patient(party_id: str):
    return _update_party(party_id, "PATIENT")


@disciplines_bp.route("/api/doctors", methods=["POST"])
@handle_route_errors
def create_doctor():
    return _create_party("DOCTOR")


@disciplines_bp.route("/api/doctors/<party_id>", methods=["PUT"])
@handle_route_errors
def update_doctor(party_id: str):
    return _update_party(party_id, "DOCTOR")


@disciplines_bp.route("/api/patient/search", methods=["GET"])
@handle_route_errors
def search_patients_advanced():
    """Advanced patient search — source-aware.

    Query params (at least one required):
      first, last, middle, dob (YYYY-MM-DD), phone, email
    Optional:
      source  — "PCES_BASE" or "PCES101" (default) = local p_party on New VM;
                any other org_code (e.g. "Contoso101") = CCM/EHR external API on Old VM

    Case 1 (PCES_BASE / PCES101): queries p_party directly via _ehr_conn()
    Case 2 (Contoso101, etc.):    calls CCM/EHR API at CCM_EHR_BASE_URL
    """
    first  = (request.args.get("first",  "") or "").strip()
    last   = (request.args.get("last",   "") or "").strip()
    middle = (request.args.get("middle", "") or "").strip()
    dob    = (request.args.get("dob",    "") or "").strip()
    phone  = (request.args.get("phone",  "") or "").strip()
    email  = (request.args.get("email",  "") or "").strip()
    source = (request.args.get("source", "PCES_BASE") or "PCES_BASE").strip()
    # Treat PCES101 (the org_code for the default row) the same as PCES_BASE
    _LOCAL_SOURCES = {"PCES_BASE", "PCES101", "DEFAULT"}
    is_local = source.upper() in _LOCAL_SOURCES

    if not any([first, last, middle, dob, phone, email]):
        return jsonify([])

    # ── Case 2: external CCM/EHR API (e.g. Contoso101 → Old VM) ─────────────
    if not is_local:
        # Resolve org_code → display name for user-facing error messages
        source_label = source
        try:
            with _ehr_conn() as _sc:
                with _sc.cursor() as _scur:
                    _scur.execute(
                        "SELECT organization_name FROM p_affiliates WHERE org_code = %s LIMIT 1",
                        (source,),
                    )
                    _srow = _scur.fetchone()
                    if _srow and _srow[0]:
                        source_label = _srow[0]
        except Exception:
            pass  # keep source_label as org_code fallback

        try:
            results = ccm_ehr_client.search_patients(
                first_name=first,
                last_name=last,
                date_of_birth=dob,
                phone=phone,
                email=email,
            )
            return jsonify(results)
        except CCMEHRAuthError as exc:
            logger.warning("search_patients_advanced[ext]: auth error — %s", exc)
            return jsonify({"error": "CCM/EHR token missing or expired. Contact admin.", "auth_error": True}), 401
        except CCMEHRError as exc:
            logger.warning("search_patients_advanced[ext]: server unavailable (%s) — %s", source_label, exc)
            return jsonify({
                "error": f"{source_label} data not available, please try later",
                "server_error": True,
            }), 503
        except Exception as exc:
            logger.error("search_patients_advanced[ext]: unexpected — %s", exc)
            return jsonify({
                "error": f"{source_label} data not available, please try later",
                "server_error": True,
            }), 503

    # ── Case 1: local PCES_BASE (p_party direct query) ───────────────────────
    identity = session.get("pces_identity")
    if not identity:
        return jsonify({"error": "Please log in to search patients"}), 401

    try:
        conditions = [
            "pp.party_type = 'PATIENT'",
            "pp.is_active = true",
            _patient_tenant_condition(),
        ]
        params: list = [identity["tenant_id"]]

        if first:
            conditions.append("LOWER(pp.first_name) LIKE %s")
            params.append(f"%{first.lower()}%")
        if last:
            conditions.append("LOWER(pp.last_name) LIKE %s")
            params.append(f"%{last.lower()}%")
        if middle:
            conditions.append("LOWER(pp.middle_name) LIKE %s")
            params.append(f"%{middle.lower()}%")
        if dob:
            conditions.append("CAST(pp.date_of_birth AS TEXT) LIKE %s")
            params.append(f"%{dob}%")
        if phone:
            conditions.append("pp.phone LIKE %s")
            params.append(f"%{phone}%")
        if email:
            conditions.append("LOWER(pp.email) LIKE %s")
            params.append(f"%{email.lower()}%")

        where = " AND ".join(conditions)
        sql_q = f"""
            SELECT
                pp.party_id,
                pp.first_name,
                pp.middle_name,
                pp.last_name,
                pp.date_of_birth,
                pp.phone,
                pp.email,
                pa.address_id,
                pa.line1,
                pa.line2,
                pa.city,
                pa.state,
                pa.postal_code
            FROM p_party pp
            LEFT JOIN LATERAL (
                SELECT
                    a.address_id,
                    a.line1,
                    a.line2,
                    a.city,
                    a.state,
                    a.postal_code
                FROM p_address a
                WHERE a.party_id = pp.party_id
                  AND a.is_active = true
                ORDER BY a.updated_at DESC NULLS LAST,
                         a.created_at DESC NULLS LAST
                LIMIT 1
            ) pa ON true
            WHERE {where}
            ORDER BY pp.last_name, pp.first_name
            LIMIT 20
        """
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(sql_q, params)
                rows = cursor.fetchall()

        results = []
        for row in rows:
            (
                pid,
                fn,
                mn,
                ln,
                dob_val,
                phone_val,
                email_val,
                address_id,
                line1,
                line2,
                city,
                state,
                postal,
            ) = row

            name_parts = [p for p in [fn, mn, ln] if p]

            results.append({
                "patient_id":  str(pid) if pid else "",
                "first_name":  fn or "",
                "middle_name": mn or "",
                "last_name":   ln or "",
                "full_name":   " ".join(name_parts),
                "dob":         str(dob_val)[:10] if dob_val else "",
                "phone":       phone_val or "",
                "email":       email_val or "",
                "address_id":  str(address_id) if address_id else "",
                "address1":    line1 or "",
                "address2":    line2 or "",
                "city":        city or "",
                "state":       state or "",
                "zip":         postal or "",
            })
        return jsonify(results)

    except Exception as exc:
        logger.warning("search_patients_advanced[local]: DB unavailable — %s", exc)
        return jsonify([])





@disciplines_bp.route("/api/doctor/search", methods=["GET"])
@handle_route_errors
def search_doctors_advanced():
    """Search active local doctors by name / DOB.

    Query params (at least one required):
      first, last, middle, dob (YYYY-MM-DD), phone, email

    Returns records in the same shape as /api/doctors/first20 so the
    existing Doctor and Doctor-Patient source-list renderers can be reused.
    """
    identity = session.get("pces_identity")
    if not identity:
        return jsonify({"error": "Please log in to search doctors"}), 401

    first  = (request.args.get("first",  "") or "").strip()
    last   = (request.args.get("last",   "") or "").strip()
    middle = (request.args.get("middle", "") or "").strip()
    dob    = (request.args.get("dob",    "") or "").strip()
    phone  = (request.args.get("phone",  "") or "").strip()
    email  = (request.args.get("email",  "") or "").strip()

    if not any([first, last, middle, dob, phone, email]):
        return jsonify([])

    try:
        conditions = [
            "pp.party_type = 'DOCTOR'",
            "pp.is_active = true",
            _party_tenant_condition("pp"),
        ]
        params: list = [identity["tenant_id"]]

        if first:
            conditions.append("LOWER(pp.first_name) LIKE %s")
            params.append(f"%{first.lower()}%")

        if last:
            conditions.append("LOWER(pp.last_name) LIKE %s")
            params.append(f"%{last.lower()}%")

        if middle:
            conditions.append("LOWER(pp.middle_name) LIKE %s")
            params.append(f"%{middle.lower()}%")

        if dob:
            conditions.append("CAST(pp.date_of_birth AS TEXT) LIKE %s")
            params.append(f"%{dob}%")

        if phone:
            conditions.append("pp.phone LIKE %s")
            params.append(f"%{phone}%")

        if email:
            conditions.append("LOWER(pp.email) LIKE %s")
            params.append(f"%{email.lower()}%")

        where = " AND ".join(conditions)

        sql_q = f"""
            SELECT
                pp.party_id,
                pp.first_name,
                pp.middle_name,
                pp.last_name,
                pp.date_of_birth,
                pp.phone,
                pp.email,
                pa.address_id,
                pa.line1,
                pa.line2,
                pa.city,
                pa.state,
                pa.postal_code,
                pa.country
            FROM p_party pp
            LEFT JOIN LATERAL (
                SELECT
                    a.address_id,
                    a.line1,
                    a.line2,
                    a.city,
                    a.state,
                    a.postal_code,
                    a.country
                FROM p_address a
                WHERE a.party_id = pp.party_id
                  AND a.is_active = true
                ORDER BY a.updated_at DESC NULLS LAST,
                         a.created_at DESC NULLS LAST
                LIMIT 1
            ) pa ON true
            WHERE {where}
            ORDER BY pp.last_name, pp.first_name
            LIMIT 20
        """

        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(sql_q, params)
                rows = cursor.fetchall()

        results = []

        for row in rows:
            (
                party_id,
                first_name,
                middle_name,
                last_name,
                dob_value,
                phone_value,
                email_value,
                address_id,
                address1,
                address2,
                city,
                state,
                postal_code,
                country,
            ) = row

            full_name = " ".join(
                value
                for value in [
                    first_name,
                    middle_name,
                    last_name,
                ]
                if value
            )

            results.append({
                "doctor_id": str(party_id),
                "first_name": first_name or "",
                "middle_name": middle_name or "",
                "last_name": last_name or "",
                "full_name": full_name,
                "dob": str(dob_value)[:10] if dob_value else "",
                "phone": phone_value or "",
                "email": email_value or "",
                "address_id": str(address_id) if address_id else "",
                "address1": address1 or "",
                "address2": address2 or "",
                "city": city or "",
                "state": state or "",
                "zip": postal_code or "",
                "country": country or "",
            })

        return jsonify(results)

    except Exception as exc:
        logger.exception("Unable to search doctors: %s", exc)
        return jsonify({
            "error": "Unable to search doctors"
        }), 500


# ============================================================
# Patient Scheduling - Hospital picker
# ============================================================


@disciplines_bp.route("/api/scheduling/hospitals", methods=["GET"])
@handle_route_errors
def get_scheduling_hospitals():
    """Return active tenants/hospitals assigned to the logged-in Office Admin."""
    if not _session_is_office_admin():
        return jsonify({"error": "Office Admin access is required"}), 403

    identity = session.get("pces_identity") or {}
    admin_party_id = str(identity.get("party_id") or "").strip()
    if not admin_party_id:
        return jsonify({"error": "Authenticated Office Admin is unavailable"}), 401

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT DISTINCT
                        t.tenant_id,
                        t.tenant_name,
                        t.tenant_code
                    FROM ehr_ccm_schema.p_party_tenant pt
                    JOIN ehr_ccm_schema.p_tenant t
                      ON t.tenant_id = pt.tenant_id
                    WHERE CAST(pt.party_id AS TEXT) = %s
                      AND COALESCE(pt.is_active, TRUE) = TRUE
                      AND pt.status = 'ACTIVE'
                      AND COALESCE(t.is_active, TRUE) = TRUE
                      AND t.status = 'ACTIVE'
                    ORDER BY t.tenant_name, t.tenant_id
                    """,
                    (admin_party_id,),
                )
                rows = cursor.fetchall()

        return jsonify([
            {
                "tenant_id": str(tenant_id),
                "tenant_name": tenant_name or "",
                "tenant_code": tenant_code or "",
                # Frontend keeps using hospital_* keys for the Scheduling UI.
                "hospital_id": str(tenant_id),
                "hospital_name": tenant_name or "",
                "hospital_code": tenant_code or "",
                "location": "",
            }
            for tenant_id, tenant_name, tenant_code in rows
        ])

    except Exception as exc:
        logger.exception("Unable to retrieve Office Admin Scheduling hospitals: %s", exc)
        return jsonify({"error": "Unable to retrieve Scheduling hospitals"}), 500


@disciplines_bp.route("/api/scheduling/doctors", methods=["GET"])
@handle_route_errors
def get_scheduling_doctors():
    """Return active doctors mapped to an Office Admin-authorized tenant."""
    if not _session_is_office_admin():
        return jsonify({"error": "Office Admin access is required"}), 403

    tenant_id = str(request.args.get("tenant_id") or "").strip()
    if not tenant_id:
        return jsonify({"error": "tenant_id is required"}), 400

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                if not _office_admin_has_tenant(cursor, tenant_id):
                    return jsonify({"error": "This tenant is not assigned to the Office Admin"}), 403

                cursor.execute(
                    """
                    SELECT
                        p.party_id,
                        p.first_name,
                        p.middle_name,
                        p.last_name,
                        p.phone,
                        p.email
                    FROM ehr_ccm_schema.p_party p
                    JOIN ehr_ccm_schema.p_party_tenant pt
                      ON pt.party_id = p.party_id
                    WHERE p.party_type = 'DOCTOR'
                      AND COALESCE(p.is_active, TRUE) = TRUE
                      AND CAST(pt.tenant_id AS TEXT) = %s
                      AND COALESCE(pt.is_active, TRUE) = TRUE
                      AND pt.status = 'ACTIVE'
                    ORDER BY p.last_name, p.first_name
                    LIMIT 100
                    """,
                    (tenant_id,),
                )
                rows = cursor.fetchall()

        return jsonify([
            {
                "doctor_id": str(party_id),
                "first_name": first_name or "",
                "middle_name": middle_name or "",
                "last_name": last_name or "",
                "full_name": " ".join(
                    x for x in [first_name, middle_name, last_name] if x
                ),
                "phone": phone or "",
                "email": email or "",
            }
            for party_id, first_name, middle_name, last_name, phone, email in rows
        ])

    except Exception as exc:
        logger.exception("Unable to retrieve Scheduling doctors for tenant %s: %s", tenant_id, exc)
        return jsonify({"error": "Unable to retrieve doctors"}), 500


@disciplines_bp.route("/api/scheduling/nurses", methods=["GET"])
@handle_route_errors
def get_scheduling_nurses():
    """Return active nurses mapped to an Office Admin-authorized tenant."""
    if not _session_is_office_admin():
        return jsonify({"error": "Office Admin access is required"}), 403

    tenant_id = str(request.args.get("tenant_id") or "").strip()
    if not tenant_id:
        return jsonify({"error": "tenant_id is required"}), 400

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                if not _office_admin_has_tenant(cursor, tenant_id):
                    return jsonify({"error": "This tenant is not assigned to the Office Admin"}), 403

                cursor.execute(
                    """
                    SELECT DISTINCT
                        p.party_id,
                        p.first_name,
                        p.middle_name,
                        p.last_name,
                        p.phone,
                        p.email
                    FROM ehr_ccm_schema.p_party p
                    JOIN ehr_ccm_schema.p_party_tenant pt
                      ON pt.party_id = p.party_id
                    WHERE UPPER(BTRIM(COALESCE(p.party_type, ''))) = 'NURSE'
                      AND COALESCE(p.is_active, TRUE) = TRUE
                      AND CAST(pt.tenant_id AS TEXT) = %s
                      AND COALESCE(pt.is_active, TRUE) = TRUE
                      AND UPPER(BTRIM(COALESCE(pt.status, ''))) = 'ACTIVE'
                    ORDER BY p.last_name, p.first_name
                    LIMIT 500
                    """,
                    (tenant_id,),
                )
                rows = cursor.fetchall()
                logger.info(
                    "[SCHEDULING] Loaded %d active nurse(s) for tenant %s",
                    len(rows),
                    tenant_id,
                )

        return jsonify([
            {
                "nurse_id": str(party_id),
                "first_name": first_name or "",
                "middle_name": middle_name or "",
                "last_name": last_name or "",
                "full_name": " ".join(
                    x for x in [first_name, middle_name, last_name] if x
                ),
                "phone": phone or "",
                "email": email or "",
            }
            for party_id, first_name, middle_name, last_name, phone, email in rows
        ])

    except Exception as exc:
        logger.exception("Unable to retrieve Scheduling nurses for tenant %s: %s", tenant_id, exc)
        return jsonify({"error": "Unable to retrieve nurses"}), 500


@disciplines_bp.route("/api/hospitals/first20", methods=["GET"])
@handle_route_errors
def get_first_20_hospitals():
    """Return active ORGANIZATION parties for the Scheduling hospital picker.

    In the deployed EHR model, hospitals/health-care organizations are stored
    in ehr_ccm_schema.p_party with party_type = 'ORGANIZATION'.  The party_id
    is the identifier retained by the Scheduling UI and later maps to
    p_schedule.hospital_id.
    """
    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT
                        party_id,
                        name,
                        hospital_code,
                        hospital_location
                    FROM ehr_ccm_schema.p_party
                    WHERE party_type = 'ORGANIZATION'
                      AND is_active = TRUE
                    ORDER BY name
                    LIMIT 20
                    """
                )
                rows = cursor.fetchall()

        hospitals = []

        for (
            party_id,
            name,
            hospital_code,
            hospital_location,
        ) in rows:
            hospitals.append({
                "hospital_id": str(party_id),
                "hospital_name": name or "",
                "hospital_code": hospital_code or "",
                "location": hospital_location or "",
            })

        return jsonify(hospitals)

    except Exception as exc:
        logger.exception(
            "Unable to retrieve hospitals for Scheduling: %s",
            exc
        )
        return jsonify({"error": str(exc)}), 500


@disciplines_bp.route("/api/hospitals/search", methods=["GET"])
@handle_route_errors
def search_hospitals():
    """Hospital search — calls the CCM/EHR external API.

    Query params (at least one required):
      firm_name, location, hospital_code, phone, email
    Returns [{hospital_id, firm_name, location, hospital_code, phone, email}]
    """
    firm_name     = (request.args.get("firm_name",     "") or "").strip()
    location      = (request.args.get("location",      "") or "").strip()
    hospital_code = (request.args.get("hospital_code", "") or "").strip()
    phone         = (request.args.get("phone",         "") or "").strip()
    email         = (request.args.get("email",         "") or "").strip()

    if not any([firm_name, location, hospital_code, phone, email]):
        return jsonify({"success": False, "message": "At least one search parameter is required."}), 400

    try:
        results = ccm_ehr_client.search_hospitals(
            firm_name=firm_name,
            location=location,
            hospital_code=hospital_code,
            phone=phone,
            email=email,
        )
        return jsonify({"success": True, "count": len(results), "data": results})

    except CCMEHRAuthError as exc:
        logger.warning("search_hospitals: CCM/EHR auth error — %s", exc)
        return jsonify({"success": False, "message": "CCM/EHR token missing or expired. Contact admin.", "auth_error": True}), 401

    except CCMEHRError as exc:
        logger.warning("search_hospitals: CCM/EHR unavailable — %s", exc)
        return jsonify({"success": False, "message": "CCM/EHR service unavailable.", "data": []}), 503

    except Exception as exc:
        logger.error("search_hospitals: unexpected error — %s", exc)
        return jsonify({"success": False, "message": "Internal error.", "data": []}), 500


@disciplines_bp.route("/api/affiliated-sources", methods=["GET"])
@handle_route_errors
def get_affiliated_sources():
    """Return the list of affiliated organisation sources for the Select Source dropdown.

    Queries p_affiliates from pces_ehr_ccm. The first entry is always
    Default PCES (local New VM search). All other active entries are
    external sources (routed to CCM/EHR API on Old VM).

    Returns:
        [
          {"id": "PCES_BASE",   "firm_name": "Default PCES",      "is_default": true},
          {"id": "Contoso101",  "firm_name": "Contoso Hospitals",  "is_default": false},
          …
        ]
    """
    sources: list[dict] = []
    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT affl_id, organization_name, org_code, city, state
                    FROM p_affiliates
                    WHERE (enddate IS NULL OR enddate >= CURRENT_DATE)
                    ORDER BY affl_id
                    LIMIT 50
                    """
                )
                rows = cursor.fetchall()

        for affl_id, org_name, org_code, city, state in rows:
            is_default = (org_code or "").upper() in ("PCES101", "PCES_BASE", "DEFAULT")
            location_parts = [p for p in [city, state] if p]
            sources.append({
                "id":         "PCES_BASE" if is_default else (org_code or str(affl_id)),
                "firm_name":  org_name or org_code or f"Source {affl_id}",
                "location":   ", ".join(location_parts),
                "is_default": is_default,
            })

    except Exception as exc:
        logger.warning("get_affiliated_sources: p_affiliates query failed — %s", exc)

    # Always guarantee at least the default source
    if not any(s["is_default"] for s in sources):
        sources.insert(0, {
            "id": "PCES_BASE", "firm_name": "Default PCES",
            "location": "", "is_default": True
        })
    else:
        # Move default to front
        sources.sort(key=lambda s: (0 if s["is_default"] else 1, s["firm_name"]))

    return jsonify(sources)


@disciplines_bp.route("/api/patient/<patient_id>", methods=["GET"])
@handle_route_errors
def get_patient_info(patient_id: str):
    """Return basic demographic info for a single patient from p_party + p_address."""
    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT pp.party_id, pp.first_name, pp.middle_name, pp.last_name,
                           pp.date_of_birth, pp.gender, pp.phone, pp.email,
                           pa.line1, pa.city, pa.state, pa.postal_code
                    FROM p_party pp
                    LEFT JOIN p_address pa ON pa.party_id = pp.party_id
                    WHERE pp.party_id = %s AND pp.party_type = 'PATIENT'
                    LIMIT 1
                    """,
                    (patient_id,),
                )
                row = cursor.fetchone()

        if not row:
            return jsonify({"db_available": True, "error": "Patient not found"}), 404

        pid, first, middle, last, dob, gender, phone, email, line1, city, state, postal = row
        parts = [p for p in [first, middle, last] if p]
        full_name = " ".join(parts)

        age = None
        if dob:
            from datetime import date as _date
            today = _date.today()
            try:
                birth = dob if hasattr(dob, "year") else _date.fromisoformat(str(dob)[:10])
                age = today.year - birth.year - (
                    (today.month, today.day) < (birth.month, birth.day)
                )
            except Exception:
                age = None

        addr_parts = [p for p in [line1, city, state, postal] if p]
        return jsonify({
            "patient_id": str(pid),
            "full_name":  full_name,
            "dob":        str(dob)[:10] if dob else "",
            "age":        age,
            "gender":     gender or "—",
            "phone":      phone or "",
            "email":      email or "",
            "address":    ", ".join(addr_parts),
        })

    except Exception as exc:
        logger.warning("get_patient_info: DB unavailable for %s (%s) — returning partial", patient_id, exc)
        return jsonify({
            "patient_id":   patient_id,
            "full_name":    None,
            "age":          None,
            "gender":       "—",
            "db_available": False,
        })


@disciplines_bp.route("/api/patient/<patient_id>/history", methods=["GET"])
@handle_route_errors
def get_patient_history(patient_id: str):
    """Return last 3 encounters with diagnosis codes for a patient from pces_ehr_ccm."""
    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    WITH latest_encounters AS (
                        SELECT encounter_id, provider_id, encounter_date
                        FROM p_encounter
                        WHERE patient_id = %s
                        ORDER BY encounter_date DESC
                        LIMIT 3
                    )
                    SELECT
                        e.encounter_id,
                        d.diagnosis_id,
                        d.code,
                        d.description,
                        provider.first_name  AS doctor_first_name,
                        provider.last_name   AS doctor_last_name,
                        e.encounter_date
                    FROM latest_encounters e
                    INNER JOIN p_diagnosis d   ON d.encounter_id = e.encounter_id
                    INNER JOIN p_party provider ON e.provider_id  = provider.party_id
                    ORDER BY e.encounter_date DESC, d.diagnosis_id
                    """,
                    (patient_id,),
                )
                rows = cursor.fetchall()

        if not rows:
            return jsonify({"rows": [], "db_available": True})

        result = []
        for idx, row in enumerate(rows, 1):
            enc_id, diag_id, code, description, doc_first, doc_last, enc_date = row
            date_str = ""
            if enc_date:
                try:
                    from datetime import date as _date
                    d = enc_date if hasattr(enc_date, "strftime") else _date.fromisoformat(str(enc_date)[:10])
                    date_str = d.strftime("%d/%m/%Y")
                except Exception:
                    date_str = str(enc_date)[:10]
            result.append({
                "s_no":        idx,
                "date":        date_str,
                "code":        code or "",
                "description": description or "",
                "doctor":      f"{doc_first or ''} {doc_last or ''}".strip(),
            })

        return jsonify({"rows": result, "db_available": True})

    except Exception as exc:
        logger.warning("get_patient_history: DB unavailable for %s (%s)", patient_id, exc)
        return jsonify({"rows": [], "db_available": False, "error": str(exc)})


@disciplines_bp.route("/api/patient/<patient_id>/allergies", methods=["GET"])
@handle_route_errors
def get_patient_allergies(patient_id: str):
    """Return known allergens for a patient from p_allergy (pces_ehr_ccm)."""
    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT allergen FROM p_allergy WHERE patient_id = %s ORDER BY allergen",
                    (patient_id,),
                )
                rows = cursor.fetchall()

        allergens = [row[0] for row in rows if row[0]]
        return jsonify({"allergens": allergens, "db_available": True})

    except Exception as exc:
        logger.warning("get_patient_allergies: DB unavailable for %s (%s)", patient_id, exc)
        return jsonify({"allergens": [], "db_available": False, "error": str(exc)})


@disciplines_bp.route("/api/patient/<patient_id>/ai_summary", methods=["GET"])
@handle_route_errors
def get_patient_ai_summary(patient_id: str):
    """Generate an AI clinical summary using a patient's FULL diagnosis history and allergies."""
    from services.interaction_log_service import record_llm_call
    import re as _re
    import time as _time
    from datetime import date as _date

    # ICD-10-like code pattern (e.g. I10, R07.9, R07.89, E11.9) used to distinguish
    # real coded diagnoses from free-text medication/dosage rows that share the same
    # p_diagnosis table in this dataset (no dedicated p_medication data exists yet).
    _ICD10_RE = _re.compile(r"^[A-Z][0-9]{2}(\.[0-9A-Z]{1,4})?$")

    # ── 1. Fetch ALL clinical data from pces_ehr_ccm ───────────────────────
    history_rows = []
    allergens = []
    db_available = True

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cur:
                # No LIMIT — use complete encounter history for a richer summary
                cur.execute(
                    """
                    SELECT
                        d.code,
                        d.description,
                        provider.first_name,
                        provider.last_name,
                        e.encounter_date
                    FROM p_encounter e
                    INNER JOIN p_diagnosis d    ON d.encounter_id = e.encounter_id
                    INNER JOIN p_party provider ON e.provider_id  = provider.party_id
                    WHERE e.patient_id = %s
                    ORDER BY e.encounter_date DESC, d.diagnosis_id
                    """,
                    (patient_id,),
                )
                history_rows = cur.fetchall()

                cur.execute(
                    "SELECT allergen FROM p_allergy WHERE patient_id = %s ORDER BY allergen",
                    (patient_id,),
                )
                allergens = [row[0] for row in cur.fetchall() if row[0]]

    except Exception as exc:
        logger.warning("get_patient_ai_summary: DB unavailable for %s (%s)", patient_id, exc)
        db_available = False

    if not db_available:
        return jsonify({"summary": "", "db_available": False,
                        "error": "Clinical database unavailable"}), 503

    if not history_rows:
        return jsonify({"summary": "", "db_available": True,
                        "message": "No clinical history available for this patient."})

    # ── 2. Build clinical prompt ───────────────────────────────────────────
    history_lines = []
    active_conditions = []
    medications = []
    recent_encounters = []
    _seen_conditions = set()
    _seen_medications = set()
    _seen_encounters = set()

    for code, description, doc_first, doc_last, enc_date in history_rows:
        try:
            d = enc_date if hasattr(enc_date, "strftime") else _date.fromisoformat(str(enc_date)[:10])
            date_str = d.strftime("%d/%m/%Y")
        except Exception:
            date_str = str(enc_date)[:10] if enc_date else "Unknown date"
        doctor = f"{doc_first or ''} {doc_last or ''}".strip() or "Unknown physician"
        history_lines.append(f"- [{date_str}] {code}: {description} (Treating: Dr. {doctor})")

        # ── Classify each diagnosis row as a real coded condition or a
        # free-text medication/dosage entry (this dataset stores both in
        # p_diagnosis since p_medication has no rows). Deterministic, no LLM.
        code_clean = (code or "").strip()
        if _ICD10_RE.match(code_clean):
            if code_clean not in _seen_conditions and len(active_conditions) < 5:
                _seen_conditions.add(code_clean)
                active_conditions.append({
                    "code": code_clean,
                    "description": (description or "").strip(),
                    "date": date_str,
                })
        else:
            if code_clean and code_clean not in _seen_medications and len(medications) < 5:
                _seen_medications.add(code_clean)
                medications.append({
                    "name": code_clean,
                    "instructions": (description or "").strip(),
                    "date": date_str,
                })

        enc_key = (date_str, doctor)
        if enc_key not in _seen_encounters and len(recent_encounters) < 5:
            _seen_encounters.add(enc_key)
            recent_encounters.append({"date": date_str, "doctor": doctor})

    allergy_text = ", ".join(allergens) if allergens else "No known allergies"

    # ── Condense each active condition to a single concise clinical sentence
    # via the LLM (quick-glance summary card should not show raw/verbose
    # diagnosis text). Best-effort — falls back to the raw description if the
    # LLM call or response parsing fails.
    if active_conditions:
        try:
            llm = current_app.config.get("LLM_INSTANCE")
            if llm:
                condense_prompt = (
                    "You are a clinical assistant. For each diagnosis below, rewrite its "
                    "description as ONE concise clinical sentence (no more than 20 words), "
                    "suitable for a quick-glance patient summary card. Preserve the same "
                    "medical meaning; do not add new information.\n\n"
                    "Return ONLY a JSON array of strings, one per diagnosis, in the exact "
                    "same order as given, with no extra commentary or markdown.\n\n"
                    "Diagnoses:\n"
                    + "\n".join(
                        f"{i + 1}. [{c['code']}] {c['description']}"
                        for i, c in enumerate(active_conditions)
                    )
                )
                condense_response = llm.invoke(condense_prompt)
                record_llm_call(condense_prompt, condense_response, patient_id=patient_id)
                condense_text = (
                    condense_response.content.strip()
                    if hasattr(condense_response, "content")
                    else str(condense_response).strip()
                )
                condense_text = _re.sub(
                    r"^```(?:json)?|```$", "", condense_text, flags=_re.MULTILINE
                ).strip()
                concise_list = json.loads(condense_text)
                if isinstance(concise_list, list) and len(concise_list) == len(active_conditions):
                    for cond, concise in zip(active_conditions, concise_list):
                        if isinstance(concise, str) and concise.strip():
                            cond["description"] = concise.strip()
        except Exception as exc:
            logger.warning(
                "get_patient_ai_summary: condense active_conditions failed for %s (%s)",
                patient_id, exc,
            )

    # ── Structure each medication entry into name / frequency / total days
    # via the LLM. The source text only ever contains frequency wording
    # (e.g. "3 times a day") — never an explicit day-count — so the LLM is
    # instructed to report "Not specified" for duration rather than
    # inventing one. Best-effort — falls back to the raw name/instructions
    # if the LLM call or response parsing fails.
    if medications:
        try:
            llm = current_app.config.get("LLM_INSTANCE")
            if llm:
                structure_prompt = (
                    "You are a clinical assistant. For each medication entry below "
                    "(raw name + free-text instructions), extract structured fields "
                    "for a quick-glance patient summary card:\n"
                    "- \"name\": the cleaned medicine name(s)\n"
                    "- \"frequency\": a concise dosing frequency (e.g. \"Twice daily\", "
                    "\"Every 6 hours\"), derived only from the given text\n"
                    "- \"duration\": the total number of days of treatment ONLY if "
                    "explicitly stated in the text (e.g. \"10 days\"); otherwise the "
                    "literal string \"Not specified\" — never guess or invent a value\n\n"
                    "Return ONLY a JSON array of objects with exactly these three keys, "
                    "one per medication entry, in the exact same order as given, with no "
                    "extra commentary or markdown.\n\n"
                    "Medication entries:\n"
                    + "\n".join(
                        f"{i + 1}. Name: {m['name']} | Instructions: {m['instructions']}"
                        for i, m in enumerate(medications)
                    )
                )
                structure_response = llm.invoke(structure_prompt)
                record_llm_call(structure_prompt, structure_response, patient_id=patient_id)
                structure_text = (
                    structure_response.content.strip()
                    if hasattr(structure_response, "content")
                    else str(structure_response).strip()
                )
                structure_text = _re.sub(
                    r"^```(?:json)?|```$", "", structure_text, flags=_re.MULTILINE
                ).strip()
                structured_list = json.loads(structure_text)
                if isinstance(structured_list, list) and len(structured_list) == len(medications):
                    for med, structured in zip(medications, structured_list):
                        if isinstance(structured, dict):
                            if structured.get("name"):
                                med["name"] = str(structured["name"]).strip()
                            med["frequency"] = str(structured.get("frequency") or "Not specified").strip()
                            med["duration"] = str(structured.get("duration") or "Not specified").strip()
        except Exception as exc:
            logger.warning(
                "get_patient_ai_summary: structure medications failed for %s (%s)",
                patient_id, exc,
            )

    # No lab-results table/data exists in the current schema — render an
    # honest empty state on the frontend rather than fabricating values.
    labs = []
    labs_message = "No recent lab results recorded"

    structured_sections = {
        "active_conditions": active_conditions,
        "medications": medications,
        "recent_encounters": recent_encounters,
        "allergies": allergens,
        "labs": labs,
        "labs_message": labs_message,
    }

    prompt = (
        "You are a clinical decision-support assistant. "
        "Given the following complete patient encounter history and known allergies, "
        "produce a response in EXACTLY this format (two clearly labeled sections):\n\n"
        "SUMMARY:\n"
        "<a concise AI-generated clinical summary in no more than 500 words covering:\n"
        "1. Clinical presentation and key diagnoses\n"
        "2. Treatment considerations and risk factors\n"
        "3. Allergy implications for management>\n\n"
        "CONCLUSION:\n"
        "<a brief clinical conclusion / overall assessment in no more than 100 words>\n\n"
        f"Patient Encounter History ({len(history_lines)} records, most recent first):\n"
        + "\n".join(history_lines)
        + f"\n\nKnown Allergies: {allergy_text}\n\n"
        "Write both sections in a professional clinical tone suitable for a treating physician. "
        "Do not omit the SUMMARY: or CONCLUSION: labels."
    )

    # ── 3. Invoke LLM with timing ──────────────────────────────────────────
    try:
        llm = current_app.config.get("LLM_INSTANCE")
        if not llm:
            return jsonify({"summary": "", "error": "LLM not initialised"}), 503

        model_name = getattr(llm, "model_name", None) or getattr(llm, "model", None) or "unknown"
        t_start = _time.time()
        response = llm.invoke(prompt)
        record_llm_call(prompt, response, patient_id=patient_id)
        generation_time_ms = round((_time.time() - t_start) * 1000)

        raw_text = (
            response.content.strip()
            if hasattr(response, "content")
            else str(response).strip()
        )

        # Split the model's "SUMMARY: ... CONCLUSION: ..." response into two
        # separate fields for the frontend. Falls back gracefully to putting
        # everything in `summary` if the model didn't follow the format.
        summary_text = raw_text
        conclusion_text = ""
        split_match = _re.search(r"CONCLUSION:\s*", raw_text, flags=_re.IGNORECASE)
        if split_match:
            summary_text = raw_text[: split_match.start()].strip()
            conclusion_text = raw_text[split_match.end():].strip()
        summary_text = _re.sub(r"^SUMMARY:\s*", "", summary_text, flags=_re.IGNORECASE).strip()

        logger.info(
            "get_patient_ai_summary: patient=%s model=%s encounters=%d time=%dms chars=%d",
            patient_id, model_name, len(history_lines), generation_time_ms, len(summary_text),
        )
        return jsonify({
            "summary": summary_text,
            "conclusion": conclusion_text,
            "db_available": True,
            "model": model_name,
            "generation_time_ms": generation_time_ms,
            "encounter_count": len(history_lines),
            **structured_sections,
        })

    except Exception as exc:
        logger.error("get_patient_ai_summary: LLM error for %s (%s)", patient_id, exc)
        return jsonify({"summary": "", "conclusion": "", "error": f"LLM error: {exc}", **structured_sections}), 500

# ============================================================
# PCES Admin Services - Hospital / Tenant Provisioning
# Phase 1: no PCES_ADMIN role restriction yet; authenticated session required.
# ============================================================

def _pces_admin_require_login():
    identity = session.get("pces_identity") or {}
    if not identity.get("party_id"):
        return None, (jsonify({"error": "Please log in first."}), 401)
    return identity, None


def _pces_admin_actor(data: dict) -> str:
    return ((data.get("actor") or "PCES_UI").strip() or "PCES_UI")[:100]


def _pces_admin_hospital_row(cursor, party_id):
    cursor.execute(
        """
        SELECT
            p.party_id,
            p.name,
            p.hospital_code,
            p.hospital_location,
            p.par_row_id,
            parent.name AS parent_hospital_name,
            p.address_id,
            a.line1,
            a.line2,
            a.city,
            a.state,
            a.postal_code,
            a.country,
            p.organization_type,
            p.created_at,
            p.updated_at
        FROM ehr_ccm_schema.p_party p
        LEFT JOIN ehr_ccm_schema.p_party parent
          ON parent.party_id = p.par_row_id
        LEFT JOIN ehr_ccm_schema.p_address a
          ON a.address_id = p.address_id
        WHERE p.party_id = %s
          AND p.party_type = 'ORGANIZATION'
          AND COALESCE(p.is_active, TRUE) = TRUE
        LIMIT 1
        """,
        (party_id,),
    )
    row = cursor.fetchone()
    if not row:
        return None

    (
        party_id,
        name,
        hospital_code,
        hospital_location,
        par_row_id,
        parent_hospital_name,
        address_id,
        line1,
        line2,
        city,
        state,
        postal_code,
        country,
        organization_type,
        created_at,
        updated_at,
    ) = row

    return {
        "party_id": str(party_id),
        "name": name or "",
        "hospital_code": hospital_code or "",
        "hospital_location": hospital_location or "",
        "par_row_id": str(par_row_id) if par_row_id else "",
        "parent_hospital_name": parent_hospital_name or "",
        "address_id": str(address_id) if address_id else "",
        "line1": line1 or "",
        "line2": line2 or "",
        "city": city or "",
        "state": state or "",
        "postal_code": postal_code or "",
        "country": country or "",
        "organization_type": organization_type or "",
        "created_at": created_at.isoformat(timespec="seconds") if created_at else "",
        "updated_at": updated_at.isoformat(timespec="seconds") if updated_at else "",
    }


@disciplines_bp.route("/api/pces-admin/hospitals/parents", methods=["GET"])
@handle_route_errors
def pces_admin_parent_hospitals():
    _, auth_error = _pces_admin_require_login()
    if auth_error:
        return auth_error

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT party_id, name, hospital_code
                    FROM ehr_ccm_schema.p_party
                    WHERE party_type = 'ORGANIZATION'
                      AND COALESCE(is_active, TRUE) = TRUE
                    ORDER BY name NULLS LAST, hospital_code NULLS LAST
                    """
                )
                rows = cursor.fetchall()

        return jsonify([
            {
                "party_id": str(party_id),
                "name": name or "",
                "hospital_code": hospital_code or "",
            }
            for party_id, name, hospital_code in rows
        ])

    except Exception as exc:
        logger.exception("Unable to load parent hospitals: %s", exc)
        return jsonify({"error": "Unable to load parent hospitals"}), 500


@disciplines_bp.route("/api/pces-admin/hospitals", methods=["GET"])
@handle_route_errors
def pces_admin_search_hospitals():
    _, auth_error = _pces_admin_require_login()
    if auth_error:
        return auth_error

    name = (request.args.get("name") or "").strip()
    code = (request.args.get("code") or "").strip()

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                sql = """
                    SELECT p.party_id
                    FROM ehr_ccm_schema.p_party p
                    WHERE p.party_type = 'ORGANIZATION'
                      AND COALESCE(p.is_active, TRUE) = TRUE
                """
                params = []

                if name:
                    sql += " AND p.name ILIKE %s"
                    params.append(f"%{name}%")

                if code:
                    sql += " AND p.hospital_code ILIKE %s"
                    params.append(f"%{code}%")

                sql += " ORDER BY p.name NULLS LAST, p.hospital_code NULLS LAST LIMIT 200"

                cursor.execute(sql, tuple(params))
                ids = [row[0] for row in cursor.fetchall()]

                records = [
                    _pces_admin_hospital_row(cursor, party_id)
                    for party_id in ids
                ]

        return jsonify([record for record in records if record])

    except Exception as exc:
        logger.exception("Unable to search hospitals: %s", exc)
        return jsonify({"error": "Unable to search hospitals"}), 500


@disciplines_bp.route("/api/pces-admin/hospitals", methods=["POST"])
@handle_route_errors
def pces_admin_create_hospital():
    _, auth_error = _pces_admin_require_login()
    if auth_error:
        return auth_error

    data = request.get_json(silent=True) or {}

    name = (data.get("name") or "").strip()
    hospital_code = (data.get("hospital_code") or "").strip()
    line1 = (data.get("line1") or "").strip()
    line2 = (data.get("line2") or "").strip()
    city = (data.get("city") or "").strip()
    state = (data.get("state") or "").strip()
    postal_code = (data.get("postal_code") or "").strip()
    country = (data.get("country") or "").strip()
    par_row_id = str(data.get("par_row_id") or "").strip()
    actor = _pces_admin_actor(data)

    if not name:
        return jsonify({"error": "Hospital Name is required"}), 400
    if not hospital_code:
        return jsonify({"error": "Party Code is required"}), 400
    if not line1:
        return jsonify({"error": "Address 1 is required"}), 400
    if not city:
        return jsonify({"error": "City is required"}), 400
    if not country:
        return jsonify({"error": "Country is required"}), 400

    try:
        parent_uuid = uuid.UUID(par_row_id) if par_row_id else None
    except ValueError:
        return jsonify({"error": "Invalid Parent Hospital ID"}), 400

    party_id = uuid.uuid4()
    address_id = uuid.uuid4()

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                if parent_uuid:
                    cursor.execute(
                        """
                        SELECT 1
                        FROM ehr_ccm_schema.p_party
                        WHERE party_id = %s
                          AND party_type = 'ORGANIZATION'
                          AND COALESCE(is_active, TRUE) = TRUE
                        LIMIT 1
                        """,
                        (parent_uuid,),
                    )
                    if cursor.fetchone() is None:
                        return jsonify({"error": "Parent Hospital was not found"}), 400

                cursor.execute(
                    """
                    SELECT party_id
                    FROM ehr_ccm_schema.p_party
                    WHERE party_type = 'ORGANIZATION'
                      AND UPPER(COALESCE(hospital_code, '')) = UPPER(%s)
                      AND COALESCE(is_active, TRUE) = TRUE
                    LIMIT 1
                    """,
                    (hospital_code,),
                )
                if cursor.fetchone():
                    return jsonify({"error": f"Party Code '{hospital_code}' already exists"}), 409

                # Insert party first with address_id NULL to avoid the circular FK.
                cursor.execute(
                    """
                    INSERT INTO ehr_ccm_schema.p_party (
                        party_id,
                        party_type,
                        name,
                        organization_type,
                        hospital_code,
                        hospital_location,
                        par_row_id,
                        address_type,
                        created_at,
                        created_by,
                        is_active,
                        version_no
                    )
                    VALUES (
                        %s, 'ORGANIZATION', %s, 'HOSPITAL',
                        %s, %s, %s, 'PRIMARY',
                        NOW(), %s, TRUE, 1
                    )
                    """,
                    (
                        party_id,
                        name,
                        hospital_code,
                        city,
                        parent_uuid,
                        actor,
                    ),
                )

                cursor.execute(
                    """
                    INSERT INTO ehr_ccm_schema.p_address (
                        address_id,
                        party_id,
                        line1,
                        line2,
                        city,
                        state,
                        postal_code,
                        country,
                        created_at,
                        created_by,
                        is_active,
                        version_no
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s,
                        NOW(), %s, TRUE, 1
                    )
                    """,
                    (
                        address_id,
                        party_id,
                        line1,
                        line2 or None,
                        city,
                        state or None,
                        postal_code or None,
                        country,
                        actor,
                    ),
                )

                cursor.execute(
                    """
                    UPDATE ehr_ccm_schema.p_party
                    SET address_id = %s
                    WHERE party_id = %s
                    """,
                    (address_id, party_id),
                )

                hospital = _pces_admin_hospital_row(cursor, party_id)

        return jsonify({
            "success": True,
            "hospital": hospital,
        }), 201

    except Exception as exc:
        logger.exception("Unable to create hospital: %s", exc)
        return jsonify({"error": "Unable to create hospital"}), 500


@disciplines_bp.route("/api/pces-admin/hospitals/<party_id>", methods=["PUT"])
@handle_route_errors
def pces_admin_update_hospital(party_id: str):
    _, auth_error = _pces_admin_require_login()
    if auth_error:
        return auth_error

    try:
        party_uuid = uuid.UUID(party_id)
    except ValueError:
        return jsonify({"error": "Invalid Party ID"}), 400

    data = request.get_json(silent=True) or {}

    name = (data.get("name") or "").strip()
    hospital_code = (data.get("hospital_code") or "").strip()
    line1 = (data.get("line1") or "").strip()
    line2 = (data.get("line2") or "").strip()
    city = (data.get("city") or "").strip()
    state = (data.get("state") or "").strip()
    postal_code = (data.get("postal_code") or "").strip()
    country = (data.get("country") or "").strip()
    par_row_id = str(data.get("par_row_id") or "").strip()
    actor = _pces_admin_actor(data)

    if not name or not hospital_code or not line1 or not city or not country:
        return jsonify({
            "error": "Hospital Name, Party Code, Address 1, City, and Country are required"
        }), 400

    try:
        parent_uuid = uuid.UUID(par_row_id) if par_row_id else None
    except ValueError:
        return jsonify({"error": "Invalid Parent Hospital ID"}), 400

    if parent_uuid == party_uuid:
        return jsonify({"error": "A hospital cannot be its own Parent Hospital"}), 400

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT address_id
                    FROM ehr_ccm_schema.p_party
                    WHERE party_id = %s
                      AND party_type = 'ORGANIZATION'
                      AND COALESCE(is_active, TRUE) = TRUE
                    LIMIT 1
                    """,
                    (party_uuid,),
                )
                existing = cursor.fetchone()
                if not existing:
                    return jsonify({"error": "Hospital not found"}), 404

                address_id = existing[0]

                cursor.execute(
                    """
                    SELECT party_id
                    FROM ehr_ccm_schema.p_party
                    WHERE party_type = 'ORGANIZATION'
                      AND UPPER(COALESCE(hospital_code, '')) = UPPER(%s)
                      AND party_id <> %s
                      AND COALESCE(is_active, TRUE) = TRUE
                    LIMIT 1
                    """,
                    (hospital_code, party_uuid),
                )
                if cursor.fetchone():
                    return jsonify({"error": f"Party Code '{hospital_code}' already exists"}), 409

                if parent_uuid:
                    cursor.execute(
                        """
                        SELECT 1
                        FROM ehr_ccm_schema.p_party
                        WHERE party_id = %s
                          AND party_type = 'ORGANIZATION'
                          AND COALESCE(is_active, TRUE) = TRUE
                        LIMIT 1
                        """,
                        (parent_uuid,),
                    )
                    if cursor.fetchone() is None:
                        return jsonify({"error": "Parent Hospital was not found"}), 400

                cursor.execute(
                    """
                    UPDATE ehr_ccm_schema.p_party
                    SET
                        name = %s,
                        hospital_code = %s,
                        hospital_location = %s,
                        par_row_id = %s,
                        organization_type = COALESCE(organization_type, 'HOSPITAL'),
                        updated_at = NOW(),
                        updated_by = %s,
                        version_no = COALESCE(version_no, 0) + 1
                    WHERE party_id = %s
                    """,
                    (
                        name,
                        hospital_code,
                        city,
                        parent_uuid,
                        actor,
                        party_uuid,
                    ),
                )

                if address_id:
                    cursor.execute(
                        """
                        UPDATE ehr_ccm_schema.p_address
                        SET
                            line1 = %s,
                            line2 = %s,
                            city = %s,
                            state = %s,
                            postal_code = %s,
                            country = %s,
                            updated_at = NOW(),
                            updated_by = %s,
                            version_no = COALESCE(version_no, 0) + 1
                        WHERE address_id = %s
                        """,
                        (
                            line1,
                            line2 or None,
                            city,
                            state or None,
                            postal_code or None,
                            country,
                            actor,
                            address_id,
                        ),
                    )
                else:
                    address_id = uuid.uuid4()
                    cursor.execute(
                        """
                        INSERT INTO ehr_ccm_schema.p_address (
                            address_id, party_id, line1, line2, city, state,
                            postal_code, country, created_at, created_by,
                            is_active, version_no
                        )
                        VALUES (
                            %s, %s, %s, %s, %s, %s, %s, %s,
                            NOW(), %s, TRUE, 1
                        )
                        """,
                        (
                            address_id,
                            party_uuid,
                            line1,
                            line2 or None,
                            city,
                            state or None,
                            postal_code or None,
                            country,
                            actor,
                        ),
                    )
                    cursor.execute(
                        """
                        UPDATE ehr_ccm_schema.p_party
                        SET address_id = %s
                        WHERE party_id = %s
                        """,
                        (address_id, party_uuid),
                    )

                hospital = _pces_admin_hospital_row(cursor, party_uuid)

        return jsonify({"success": True, "hospital": hospital})

    except Exception as exc:
        logger.exception("Unable to update hospital %s: %s", party_id, exc)
        return jsonify({"error": "Unable to update hospital"}), 500


def _pces_admin_tenant_row(cursor, tenant_id):
    cursor.execute(
        """
        SELECT
            t.tenant_id,
            t.tenant_code,
            t.tenant_name,
            t.status,
            t.organization_party_id,
            p.name,
            p.hospital_code,
            t.created_at,
            t.updated_at
        FROM ehr_ccm_schema.p_tenant t
        LEFT JOIN ehr_ccm_schema.p_party p
          ON p.party_id = t.organization_party_id
        WHERE t.tenant_id = %s
          AND COALESCE(t.is_active, TRUE) = TRUE
        LIMIT 1
        """,
        (tenant_id,),
    )
    row = cursor.fetchone()
    if not row:
        return None

    (
        tenant_id,
        tenant_code,
        tenant_name,
        status,
        organization_party_id,
        hospital_name,
        hospital_code,
        created_at,
        updated_at,
    ) = row

    return {
        "tenant_id": str(tenant_id),
        "tenant_code": tenant_code or "",
        "tenant_name": tenant_name or "",
        "status": status or "",
        "organization_party_id": (
            str(organization_party_id) if organization_party_id else ""
        ),
        "hospital_name": hospital_name or "",
        "hospital_code": hospital_code or "",
        "created_at": created_at.isoformat(timespec="seconds") if created_at else "",
        "updated_at": updated_at.isoformat(timespec="seconds") if updated_at else "",
    }


@disciplines_bp.route("/api/pces-admin/tenants", methods=["GET"])
@handle_route_errors
def pces_admin_search_tenants():
    _, auth_error = _pces_admin_require_login()
    if auth_error:
        return auth_error

    organization_party_id = str(
        request.args.get("organization_party_id") or ""
    ).strip()

    try:
        org_uuid = uuid.UUID(organization_party_id) if organization_party_id else None
    except ValueError:
        return jsonify({"error": "Invalid Organization Party ID"}), 400

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                sql = """
                    SELECT tenant_id
                    FROM ehr_ccm_schema.p_tenant
                    WHERE COALESCE(is_active, TRUE) = TRUE
                """
                params = []

                if org_uuid:
                    sql += " AND organization_party_id = %s"
                    params.append(org_uuid)

                sql += " ORDER BY tenant_name, tenant_code LIMIT 200"

                cursor.execute(sql, tuple(params))
                ids = [row[0] for row in cursor.fetchall()]

                records = [
                    _pces_admin_tenant_row(cursor, tenant_id)
                    for tenant_id in ids
                ]

        return jsonify([record for record in records if record])

    except Exception as exc:
        logger.exception("Unable to search PCES admin tenants: %s", exc)
        return jsonify({"error": "Unable to search tenants"}), 500


@disciplines_bp.route("/api/pces-admin/tenants", methods=["POST"])
@handle_route_errors
def pces_admin_create_tenant():
    _, auth_error = _pces_admin_require_login()
    if auth_error:
        return auth_error

    data = request.get_json(silent=True) or {}
    organization_party_id = str(data.get("organization_party_id") or "").strip()
    actor = _pces_admin_actor(data)

    try:
        org_uuid = uuid.UUID(organization_party_id)
    except ValueError:
        return jsonify({"error": "A valid Hospital Party ID is required"}), 400

    tenant_id = uuid.uuid4()
    party_tenant_id = uuid.uuid4()

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT name, hospital_code
                    FROM ehr_ccm_schema.p_party
                    WHERE party_id = %s
                      AND party_type = 'ORGANIZATION'
                      AND COALESCE(is_active, TRUE) = TRUE
                    LIMIT 1
                    """,
                    (org_uuid,),
                )
                hospital = cursor.fetchone()
                if not hospital:
                    return jsonify({"error": "Hospital was not found"}), 404

                hospital_name, hospital_code = hospital
                tenant_name = (hospital_name or "").strip()
                tenant_code = (hospital_code or "").strip()

                if not tenant_name:
                    return jsonify({"error": "Hospital Name is required before creating a Tenant"}), 409
                if not tenant_code:
                    return jsonify({"error": "Party Code is required before creating a Tenant"}), 409

                cursor.execute(
                    """
                    SELECT tenant_id
                    FROM ehr_ccm_schema.p_tenant
                    WHERE UPPER(tenant_code) = UPPER(%s)
                    LIMIT 1
                    """,
                    (tenant_code,),
                )
                if cursor.fetchone():
                    return jsonify({
                        "error": f"Tenant Code '{tenant_code}' already exists"
                    }), 409

                cursor.execute(
                    """
                    INSERT INTO ehr_ccm_schema.p_tenant (
                        tenant_id,
                        tenant_code,
                        tenant_name,
                        status,
                        created_at,
                        created_by,
                        is_active,
                        version_no,
                        organization_party_id
                    )
                    VALUES (
                        %s, %s, %s, 'ACTIVE',
                        NOW(), %s, TRUE, 1, %s
                    )
                    """,
                    (
                        tenant_id,
                        tenant_code,
                        tenant_name,
                        actor,
                        org_uuid,
                    ),
                )

                cursor.execute(
                    """
                    INSERT INTO ehr_ccm_schema.p_party_tenant (
                        party_tenant_id,
                        party_id,
                        tenant_id,
                        status,
                        created_at,
                        created_by,
                        is_active,
                        version_no
                    )
                    VALUES (
                        %s, %s, %s, 'ACTIVE',
                        NOW(), %s, TRUE, 1
                    )
                    ON CONFLICT (party_id, tenant_id) DO NOTHING
                    """,
                    (
                        party_tenant_id,
                        org_uuid,
                        tenant_id,
                        actor,
                    ),
                )

                tenant = _pces_admin_tenant_row(cursor, tenant_id)

        return jsonify({"success": True, "tenant": tenant}), 201

    except Exception as exc:
        logger.exception("Unable to create PCES admin tenant: %s", exc)
        return jsonify({"error": "Unable to create tenant"}), 500


@disciplines_bp.route("/api/pces-admin/tenants/<tenant_id>", methods=["PUT"])
@handle_route_errors
def pces_admin_update_tenant(tenant_id: str):
    _, auth_error = _pces_admin_require_login()
    if auth_error:
        return auth_error

    try:
        tenant_uuid = uuid.UUID(tenant_id)
    except ValueError:
        return jsonify({"error": "Invalid Tenant ID"}), 400

    data = request.get_json(silent=True) or {}
    organization_party_id = str(data.get("organization_party_id") or "").strip()
    actor = _pces_admin_actor(data)

    try:
        org_uuid = uuid.UUID(organization_party_id)
    except ValueError:
        return jsonify({"error": "A valid Hospital Party ID is required"}), 400

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT name, hospital_code
                    FROM ehr_ccm_schema.p_party
                    WHERE party_id = %s
                      AND party_type = 'ORGANIZATION'
                      AND COALESCE(is_active, TRUE) = TRUE
                    LIMIT 1
                    """,
                    (org_uuid,),
                )
                hospital = cursor.fetchone()
                if not hospital:
                    return jsonify({"error": "Hospital was not found"}), 404

                tenant_name, tenant_code = hospital
                tenant_name = (tenant_name or "").strip()
                tenant_code = (tenant_code or "").strip()

                cursor.execute(
                    """
                    SELECT tenant_id
                    FROM ehr_ccm_schema.p_tenant
                    WHERE UPPER(tenant_code) = UPPER(%s)
                      AND tenant_id <> %s
                    LIMIT 1
                    """,
                    (tenant_code, tenant_uuid),
                )
                if cursor.fetchone():
                    return jsonify({
                        "error": f"Tenant Code '{tenant_code}' already exists"
                    }), 409

                cursor.execute(
                    """
                    UPDATE ehr_ccm_schema.p_tenant
                    SET
                        tenant_name = %s,
                        tenant_code = %s,
                        organization_party_id = %s,
                        updated_at = NOW(),
                        updated_by = %s,
                        version_no = COALESCE(version_no, 0) + 1
                    WHERE tenant_id = %s
                      AND COALESCE(is_active, TRUE) = TRUE
                    RETURNING tenant_id
                    """,
                    (
                        tenant_name,
                        tenant_code,
                        org_uuid,
                        actor,
                        tenant_uuid,
                    ),
                )
                updated = cursor.fetchone()
                if not updated:
                    return jsonify({"error": "Tenant not found"}), 404

                cursor.execute(
                    """
                    INSERT INTO ehr_ccm_schema.p_party_tenant (
                        party_tenant_id,
                        party_id,
                        tenant_id,
                        status,
                        created_at,
                        created_by,
                        is_active,
                        version_no
                    )
                    VALUES (
                        %s, %s, %s, 'ACTIVE',
                        NOW(), %s, TRUE, 1
                    )
                    ON CONFLICT (party_id, tenant_id)
                    DO UPDATE SET
                        status = 'ACTIVE',
                        is_active = TRUE,
                        updated_at = NOW(),
                        updated_by = EXCLUDED.created_by,
                        version_no = COALESCE(ehr_ccm_schema.p_party_tenant.version_no, 0) + 1
                    """,
                    (
                        uuid.uuid4(),
                        org_uuid,
                        tenant_uuid,
                        actor,
                    ),
                )

                tenant = _pces_admin_tenant_row(cursor, tenant_uuid)

        return jsonify({"success": True, "tenant": tenant})

    except Exception as exc:
        logger.exception("Unable to update PCES admin tenant %s: %s", tenant_id, exc)
        return jsonify({"error": "Unable to update tenant"}), 500

# ============================================================
# PCES ADMIN - Hospital User Management
# ============================================================

def _session_is_pces_admin() -> bool:
    identity = session.get("pces_identity") or {}
    party_type = str(identity.get("party_type") or "").strip().upper()
    role_tokens = {
        token.strip().upper()
        for token in str(identity.get("pces_role") or "").split(",")
        if token.strip()
    }
    return party_type == "PCES_ADMIN" or "PCES_ADMIN" in role_tokens


def _require_pces_admin():
    """Phase 1 user-management access guard.

    For now, allow every authenticated PCES user to access the Hospital User
    Management APIs. The PCES_ADMIN-only check can be restored later by
    re-enabling the role validation here.
    """
    identity = session.get("pces_identity") or {}
    if not identity.get("party_id"):
        return jsonify({"error": "Please log in first."}), 401
    return None


@disciplines_bp.route("/api/pces-admin/user-management/hospitals", methods=["GET"])
@handle_route_errors
def pces_admin_user_hospitals():
    auth_error = _require_pces_admin()
    if auth_error:
        return auth_error
    name = (request.args.get("name") or "").strip()
    patient_id = (request.args.get("patient_id") or "").strip()
    if not patient_id:
        return jsonify({"error": "Select a patient to view affiliated hospitals"}), 400
    try:
        patient_uuid = uuid.UUID(patient_id)
    except ValueError:
        return jsonify({"error": "Invalid patient_id"}), 400

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                sql = """
                    SELECT
                        p.party_id,
                        p.name,
                        p.hospital_location,
                        t.tenant_id
                    FROM ehr_ccm_schema.p_party p
                    JOIN ehr_ccm_schema.p_tenant t
                      ON t.organization_party_id = p.party_id
                    WHERE p.party_type = 'ORGANIZATION'
                      AND COALESCE(p.is_active, TRUE) = TRUE
                      AND COALESCE(t.is_active, TRUE) = TRUE
                      AND t.status = 'ACTIVE'
                      AND EXISTS (
                          SELECT 1
                          FROM ehr_ccm_schema.p_party_tenant ppt
                          WHERE ppt.party_id = %s
                            AND ppt.tenant_id = t.tenant_id
                            AND COALESCE(ppt.is_active, TRUE) = TRUE
                            AND ppt.status = 'ACTIVE'
                      )
                """
                params = [patient_uuid]
                if name:
                    sql += " AND p.name ILIKE %s"
                    params.append(f"%{name}%")
                sql += " ORDER BY p.name ASC NULLS LAST, p.party_id LIMIT 10"
                cursor.execute(sql, tuple(params))
                rows = cursor.fetchall()
        return jsonify([
            {
                "party_id": str(party_id),
                "hospital_name": hospital_name or "",
                "location_id": hospital_location or "",
                "tenant_id": str(tenant_id),
            }
            for party_id, hospital_name, hospital_location, tenant_id in rows
        ])
    except Exception as exc:
        logger.exception("Unable to load PCES admin hospitals for user management: %s", exc)
        return jsonify({"error": "Unable to load hospitals"}), 500


@disciplines_bp.route("/api/pces-admin/user-management/roles", methods=["GET"])
@handle_route_errors
def pces_admin_user_roles():
    auth_error = _require_pces_admin()
    if auth_error:
        return auth_error
    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute("""
                    SELECT DISTINCT role
                    FROM ehr_ccm_schema.p_party,
                         LATERAL regexp_split_to_table(pces_role, '\\s*,\\s*') AS role
                    WHERE pces_role IS NOT NULL
                      AND BTRIM(role) <> ''
                    ORDER BY role
                """)
                rows = cursor.fetchall()
        return jsonify([row[0] for row in rows if row and row[0]])
    except Exception as exc:
        logger.exception("Unable to load PCES roles: %s", exc)
        return jsonify({"error": "Unable to load PCES roles"}), 500


@disciplines_bp.route("/api/pces-admin/user-management/users", methods=["GET"])
@handle_route_errors
def pces_admin_list_users():
    auth_error = _require_pces_admin()
    if auth_error:
        return auth_error

    tenant_id = str(request.args.get("tenant_id") or "").strip()
    query = (request.args.get("q") or "").strip()
    last_name = (request.args.get("last_name") or "").strip()
    party_type = (request.args.get("party_type") or "").strip().upper()
    email = (request.args.get("email") or "").strip()

    try:
        tenant_uuid = uuid.UUID(tenant_id)
    except ValueError:
        return jsonify({"error": "A valid tenant_id is required"}), 400

    allowed_types = {"DOCTOR", "NURSE", "OFFICE_ADMIN", "PCES_ADMIN"}
    if party_type and party_type not in allowed_types:
        return jsonify({"error": "Invalid Party Type filter"}), 400

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                sql = """
                    SELECT
                        p.party_id, p.first_name, p.middle_name, p.last_name,
                        p.party_type, p.pces_role, p.email, p.username,
                        p.entra_object_id, p.created_at, pt.on_board, pt.on_board_date
                    FROM ehr_ccm_schema.p_party_tenant pt
                    JOIN ehr_ccm_schema.p_party p ON p.party_id = pt.party_id
                    WHERE pt.tenant_id = %s
                      AND COALESCE(pt.is_active, TRUE) = TRUE
                      AND pt.status = 'ACTIVE'
                      AND COALESCE(p.is_active, TRUE) = TRUE
                      AND p.party_type IN ('DOCTOR','NURSE','OFFICE_ADMIN','PCES_ADMIN')
                """
                params = [tenant_uuid]

                if last_name:
                    sql += " AND COALESCE(p.last_name, '') ILIKE %s"
                    params.append(f"%{last_name}%")
                if party_type:
                    sql += " AND p.party_type = %s"
                    params.append(party_type)
                if email:
                    sql += " AND COALESCE(p.email, '') ILIKE %s"
                    params.append(f"%{email}%")
                if query:
                    like = f"%{query}%"
                    sql += """
                      AND (
                        COALESCE(p.first_name,'') ILIKE %s OR
                        COALESCE(p.middle_name,'') ILIKE %s OR
                        COALESCE(p.last_name,'') ILIKE %s OR
                        COALESCE(p.email,'') ILIKE %s OR
                        COALESCE(p.username,'') ILIKE %s
                      )
                    """
                    params.extend([like, like, like, like, like])

                sql += " ORDER BY p.created_at DESC NULLS LAST, p.last_name, p.first_name LIMIT 100"
                cursor.execute(sql, tuple(params))
                rows = cursor.fetchall()

        return jsonify([
            {
                "party_id": str(row[0]),
                "first_name": row[1] or "",
                "middle_name": row[2] or "",
                "last_name": row[3] or "",
                "party_type": row[4] or "",
                "pces_role": row[5] or "",
                "email": row[6] or "",
                "username": row[7] or "",
                "entra_id": str(row[8] or ""),
                "on_boarded": bool(row[10]),
                "on_board_date": row[11].isoformat() if row[11] else "",
                "created_at": row[9].isoformat(timespec="seconds") if row[9] else "",
            }
            for row in rows
        ])
    except Exception as exc:
        logger.exception("Unable to load users for tenant %s: %s", tenant_id, exc)
        return jsonify({"error": "Unable to load users"}), 500


@disciplines_bp.route("/api/pces-admin/user-management/users", methods=["POST"])
@handle_route_errors
def pces_admin_create_user():
    auth_error = _require_pces_admin()
    if auth_error:
        return auth_error
    data = request.get_json(silent=True) or {}
    tenant_id = str(data.get("tenant_id") or "").strip()
    first_name = (data.get("first_name") or "").strip()
    middle_name = (data.get("middle_name") or "").strip()
    last_name = (data.get("last_name") or "").strip()
    party_type = (data.get("party_type") or "").strip().upper()
    pces_role = (data.get("pces_role") or "").strip()
    email = (data.get("email") or "").strip()
    username = (data.get("username") or "").strip()
    actor = ((data.get("actor") or "PCES_UI").strip() or "PCES_UI")[:100]
    allowed_types = {"DOCTOR", "NURSE", "OFFICE_ADMIN", "PCES_ADMIN"}
    if not all([first_name, last_name, party_type, pces_role, email, username]):
        return jsonify({"error": "First Name, Last Name, Party Type, PCES Role, Email and User Name are required"}), 400
    if party_type not in allowed_types:
        return jsonify({"error": "Invalid Party Type"}), 400
    try:
        tenant_uuid = uuid.UUID(tenant_id)
    except ValueError:
        return jsonify({"error": "A valid tenant_id is required"}), 400
    party_id = uuid.uuid4()
    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute("SELECT 1 FROM ehr_ccm_schema.p_tenant WHERE tenant_id=%s AND COALESCE(is_active,TRUE)=TRUE AND status='ACTIVE'", (tenant_uuid,))
                if cursor.fetchone() is None:
                    return jsonify({"error": "Selected hospital tenant was not found"}), 404
                cursor.execute("SELECT party_id FROM ehr_ccm_schema.p_party WHERE LOWER(username)=LOWER(%s) LIMIT 1", (username,))
                if cursor.fetchone():
                    return jsonify({"error": f"User Name '{username}' already exists"}), 409
                cursor.execute("SELECT party_id FROM ehr_ccm_schema.p_party WHERE LOWER(email)=LOWER(%s) LIMIT 1", (email,))
                if cursor.fetchone():
                    return jsonify({"error": f"Email '{email}' already exists"}), 409
                cursor.execute("""
                    INSERT INTO ehr_ccm_schema.p_party (
                        party_id, party_type, first_name, middle_name, last_name,
                        email, username, pces_role, created_at, created_by,
                        is_active, version_no
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,NOW(),%s,TRUE,1)
                """, (party_id, party_type, first_name, middle_name or None, last_name, email, username, pces_role, actor))
                cursor.execute("""
                    INSERT INTO ehr_ccm_schema.p_party_tenant (
                        party_tenant_id, party_id, tenant_id, status,
                        created_at, created_by, is_active, version_no
                    ) VALUES (%s,%s,%s,'ACTIVE',NOW(),%s,TRUE,1)
                """, (uuid.uuid4(), party_id, tenant_uuid, actor))
        return jsonify({"success": True, "party_id": str(party_id)}), 201
    except Exception as exc:
        logger.exception("Unable to create PCES managed user: %s", exc)
        if "uk_p_party_username" in str(exc) or "duplicate key" in str(exc).lower():
            return jsonify({"error": "User Name already exists"}), 409
        return jsonify({"error": "Unable to create user"}), 500


@disciplines_bp.route("/api/pces-admin/user-management/users/<party_id>", methods=["PUT"])
@handle_route_errors
def pces_admin_update_user(party_id: str):
    auth_error = _require_pces_admin()
    if auth_error:
        return auth_error

    try:
        party_uuid = uuid.UUID(party_id)
    except ValueError:
        return jsonify({"error": "Invalid Party ID"}), 400

    data = request.get_json(silent=True) or {}
    tenant_id = str(data.get("tenant_id") or "").strip()
    first_name = (data.get("first_name") or "").strip()
    middle_name = (data.get("middle_name") or "").strip()
    last_name = (data.get("last_name") or "").strip()
    party_type = (data.get("party_type") or "").strip().upper()
    pces_role = (data.get("pces_role") or "").strip()
    email = (data.get("email") or "").strip()
    username = (data.get("username") or "").strip()
    actor = ((data.get("actor") or "PCES_UI").strip() or "PCES_UI")[:100]

    allowed_types = {"DOCTOR", "NURSE", "OFFICE_ADMIN", "PCES_ADMIN"}
    if not all([first_name, last_name, party_type, pces_role, email, username]):
        return jsonify({
            "error": "First Name, Last Name, Party Type, PCES Role, Email and User Name are required"
        }), 400
    if party_type not in allowed_types:
        return jsonify({"error": "Invalid Party Type"}), 400

    try:
        tenant_uuid = uuid.UUID(tenant_id)
    except ValueError:
        return jsonify({"error": "A valid tenant_id is required"}), 400

    try:
        with _ehr_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute("""
                    SELECT 1 FROM ehr_ccm_schema.p_party_tenant
                    WHERE party_id=%s AND tenant_id=%s
                      AND COALESCE(is_active,TRUE)=TRUE AND status='ACTIVE'
                    LIMIT 1
                """, (party_uuid, tenant_uuid))
                if cursor.fetchone() is None:
                    return jsonify({"error": "User is not assigned to the selected hospital"}), 403

                cursor.execute("""
                    SELECT party_id FROM ehr_ccm_schema.p_party
                    WHERE LOWER(username)=LOWER(%s) AND party_id<>%s
                    LIMIT 1
                """, (username, party_uuid))
                if cursor.fetchone():
                    return jsonify({"error": f"User Name '{username}' already exists"}), 409

                cursor.execute("""
                    SELECT party_id FROM ehr_ccm_schema.p_party
                    WHERE LOWER(email)=LOWER(%s) AND party_id<>%s
                    LIMIT 1
                """, (email, party_uuid))
                if cursor.fetchone():
                    return jsonify({"error": f"Email '{email}' already exists"}), 409

                cursor.execute("""
                    UPDATE ehr_ccm_schema.p_party
                    SET first_name=%s,
                        middle_name=%s,
                        last_name=%s,
                        party_type=%s,
                        pces_role=%s,
                        email=%s,
                        username=%s,
                        updated_at=NOW(),
                        updated_by=%s,
                        version_no=COALESCE(version_no,0)+1
                    WHERE party_id=%s
                      AND COALESCE(is_active,TRUE)=TRUE
                      AND party_type IN ('DOCTOR','NURSE','OFFICE_ADMIN','PCES_ADMIN')
                    RETURNING party_id
                """, (
                    first_name,
                    middle_name or None,
                    last_name,
                    party_type,
                    pces_role,
                    email,
                    username,
                    actor,
                    party_uuid,
                ))
                if cursor.fetchone() is None:
                    return jsonify({"error": "User not found"}), 404

        return jsonify({"success": True, "party_id": str(party_uuid)})
    except Exception as exc:
        logger.exception("Unable to update PCES managed user %s: %s", party_id, exc)
        return jsonify({"error": "Unable to update user"}), 500
