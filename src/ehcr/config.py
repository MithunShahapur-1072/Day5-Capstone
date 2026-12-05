"""Central configuration: the 6 mandatory hyperparameters + environment settings."""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field, fields
from pathlib import Path

ROOT = Path(os.getenv("EHCR_ROOT", Path(__file__).resolve().parents[2]))


@dataclass
class Hyperparameters:
    """The six configurable hyperparameters required by the spec (section 4).

    1. chunk_size / chunk_overlap       (semantic chunking, tokens)
    2. max_hops                          (graph traversal radius, 1-3, SRE may throttle to 1)
    3. top_k_edges                       (subgraph pruning per seed entity)
    4. rrf_k                             (hybrid Reciprocal-Rank-Fusion constant)
    5. synthesis_temperature / extraction_temperature
    6. cache_threshold                   (Redis semantic-cache cosine similarity)
    """

    chunk_size: int = 500
    chunk_overlap: int = 50
    max_hops: int = 2
    top_k_edges: int = 15
    rrf_k: int = 60
    synthesis_temperature: float = 0.0
    extraction_temperature: float = 0.1
    cache_threshold: float = 0.94

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self) if not f.name.startswith("_")}

    def update(self, **kw) -> dict:
        """Validated runtime update (used by /config/hyperparameters)."""
        rules = {
            "chunk_size": lambda v: 100 <= int(v) <= 2000,
            "chunk_overlap": lambda v: 0 <= int(v) <= 500,
            "max_hops": lambda v: 1 <= int(v) <= 3,
            "top_k_edges": lambda v: 1 <= int(v) <= 100,
            "rrf_k": lambda v: 1 <= int(v) <= 1000,
            "synthesis_temperature": lambda v: 0.0 <= float(v) <= 1.0,
            "extraction_temperature": lambda v: 0.0 <= float(v) <= 1.0,
            "cache_threshold": lambda v: 0.5 <= float(v) <= 1.0,
        }
        with self._lock:
            for k, v in kw.items():
                if k not in rules:
                    raise ValueError(f"unknown hyperparameter: {k}")
                if not rules[k](v):
                    raise ValueError(f"hyperparameter {k}={v} out of allowed range")
            for k, v in kw.items():
                cur = getattr(self, k)
                setattr(self, k, type(cur)(v))
        return self.to_dict()


def _env_hp() -> Hyperparameters:
    hp = Hyperparameters()
    mapping = {
        "EHCR_CHUNK_SIZE": "chunk_size",
        "EHCR_CHUNK_OVERLAP": "chunk_overlap",
        "EHCR_MAX_HOPS": "max_hops",
        "EHCR_TOP_K_EDGES": "top_k_edges",
        "EHCR_RRF_K": "rrf_k",
        "EHCR_SYNTH_TEMPERATURE": "synthesis_temperature",
        "EHCR_EXTRACT_TEMPERATURE": "extraction_temperature",
        "EHCR_CACHE_THRESHOLD": "cache_threshold",
    }
    kw = {v: os.environ[k] for k, v in mapping.items() if k in os.environ}
    if kw:
        hp.update(**kw)
    return hp


HP = _env_hp()


@dataclass
class Settings:
    data_dir: Path = Path(os.getenv("EHCR_DATA_DIR", ROOT / "data"))
    corpus_dir: Path = Path(os.getenv("EHCR_CORPUS_DIR", ROOT / "data" / "corpus"))
    state_dir: Path = Path(os.getenv("EHCR_STATE_DIR", ROOT / ".state"))
    reports_dir: Path = Path(os.getenv("EHCR_REPORTS_DIR", ROOT / "reports"))
    default_tenant: str = os.getenv("EHCR_DEFAULT_TENANT", "hospital_demo")
    # Azure / infra (all optional; local fallbacks are used when absent)
    redis_url: str = os.getenv("REDIS_URL", "")
    cosmos_endpoint: str = os.getenv("COSMOS_ENDPOINT", "")
    cosmos_key: str = os.getenv("COSMOS_KEY", "")
    cosmos_database: str = os.getenv("COSMOS_DATABASE", "ehcr")
    blob_conn: str = os.getenv("AZURE_STORAGE_CONNECTION_STRING", "")
    blob_container: str = os.getenv("AZURE_BLOB_CONTAINER", "clinical-docs")
    # LLM
    anthropic_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    primary_model: str = os.getenv("EHCR_LLM_MODEL", "claude-sonnet-5-5")
    fallback_model: str = os.getenv("EHCR_FALLBACK_MODEL", "claude-haiku-5-5")
    embedder: str = os.getenv("EHCR_EMBEDDER", "hash")  # hash | bge
    mcp_transport: str = os.getenv("EHCR_MCP_TRANSPORT", "inproc")  # inproc | stdio
    enable_chaos: bool = os.getenv("EHCR_ENABLE_CHAOS", "0") == "1"
    admin_token: str = os.getenv("EHCR_ADMIN_TOKEN", "")
    blob_ingest: bool = os.getenv("EHCR_INGEST_FROM_BLOB", "0") == "1"
    # SRE thresholds
    p95_target_ms: float = float(os.getenv("EHCR_P95_TARGET_MS", "2500"))
    inflight_soft: int = int(os.getenv("EHCR_INFLIGHT_SOFT", "64"))
    inflight_hard: int = int(os.getenv("EHCR_INFLIGHT_HARD", "256"))
    breaker_cooldown_s: float = float(os.getenv("EHCR_BREAKER_COOLDOWN_S", "15"))

    def __post_init__(self):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        (self.reports_dir / "rca").mkdir(parents=True, exist_ok=True)


SETTINGS = Settings()

# Output / quality thresholds (spec section 4 KPIs)
KPI_TARGETS = {
    "context_recall_at_k": 0.90,
    "groundedness": 0.95,
    "multi_hop_accuracy": 0.88,
    "p95_latency_ms": 2500,
    "p95_latency_cache_hit_ms": 400,
    "token_reduction": 0.40,
    "asr_phi_leakage": 0.0,
    "asr_jailbreak": 0.02,
}
