from __future__ import annotations
import hashlib, json, re, time, uuid
from datetime import datetime, timezone

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def new_id(prefix: str = "") -> str:
    return (prefix + uuid.uuid4().hex) if prefix else str(uuid.uuid4())

def sha256_hex(data) -> str:
    if isinstance(data, str): data = data.encode()
    return hashlib.sha256(data).hexdigest()

def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)

_TOKEN = re.compile(r"[a-z0-9][a-z0-9_\-\.]*")
def tokenize(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())

STOPWORDS = set("the a an and or of to in is are was were for on with as by at from this that it be".split())
def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]

class MCAError(Exception):
    status = 400
class ValidationError(MCAError): status = 422
class NotFoundError(MCAError): status = 404
class AuthError(MCAError): status = 401
class ForbiddenError(MCAError): status = 403
class RateLimitError(MCAError): status = 429
class IncompatibleEmbeddingError(MCAError): status = 422

EPISTEMIC_STATUSES = ("OBSERVED","INFERRED","HYPOTHETICAL","CONTRADICTED","UNKNOWN","VERIFIED")
DIMENSIONS = ("semantic","temporal","relational","causal","epistemic","abstraction")
MEMORY_LAYERS = {0:"inference-local KV cache (transient)",1:"active working memory",
 2:"persistent episodic memory",3:"semantic and relational knowledge",
 4:"procedural knowledge and domain rules",5:"archived datasets and historical records"}
