"""Production configuration, fail-closed (v0.3.0).

Auth is REQUIRED by default. The only way to disable it is the explicit
dev flag MCA_X_DEV_MODE=1, which is loudly logged at startup and reported
by /health and /ready. Startup validation fails with clear, actionable
errors instead of booting into an insecure or half-configured state.
Secrets come from the environment only and are never logged.
"""
from __future__ import annotations
import json, logging, os, sys
from dataclasses import dataclass, field

ROLES = ("reader", "writer", "admin")


class ConfigError(Exception):
    pass


def _truthy(v) -> bool:
    return str(v or "").lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    dev_mode: bool = False
    api_keys: dict = field(default_factory=dict)  # key -> (role, tenant), hashed by gateway
    db_path: str = "mca_x.db"
    database_url: str = ""
    host: str = "127.0.0.1"
    port: int = 8765
    rate_limit_per_min: int = 240
    max_body_bytes: int = 1_000_000
    request_timeout_secs: int = 30
    cors_origins: list = field(default_factory=list)
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env=None) -> "Settings":
        env = os.environ if env is None else env
        keys = {}
        for entry in env.get("MCA_X_API_KEYS", "").split(","):
            entry = entry.strip()
            if not entry:
                continue
            parts = entry.split(":")
            if len(parts) != 3 or not parts[0]:
                raise ConfigError(
                    "MCA_X_API_KEYS entries must be 'key:role:tenant' "
                    f"(roles: {'|'.join(ROLES)}); got a malformed entry")
            if parts[1] not in ROLES:
                raise ConfigError(f"MCA_X_API_KEYS role must be one of {ROLES}, got '{parts[1]}'")
            if len(parts[0]) < 12:
                raise ConfigError("MCA_X_API_KEYS keys must be at least 12 characters "
                                  "(generate one: python3 -c \"import secrets; print(secrets.token_urlsafe(32))\")")
            keys[parts[0]] = (parts[1], parts[2])
        try:
            port = int(env.get("MCA_X_PORT", "8765"))
            rate = int(env.get("MCA_X_RATE_LIMIT_PER_MIN", "240"))
            max_body = int(env.get("MCA_X_MAX_BODY_BYTES", "1000000"))
            timeout = int(env.get("MCA_X_REQUEST_TIMEOUT_SECS", "30"))
        except ValueError as e:
            raise ConfigError(f"numeric MCA_X_* setting is not an integer: {e}")
        if not (1 <= port <= 65535):
            raise ConfigError("MCA_X_PORT must be 1..65535")
        if rate <= 0 or max_body <= 0 or timeout <= 0:
            raise ConfigError("MCA_X_RATE_LIMIT_PER_MIN / MCA_X_MAX_BODY_BYTES / "
                              "MCA_X_REQUEST_TIMEOUT_SECS must be positive")
        return cls(
            dev_mode=_truthy(env.get("MCA_X_DEV_MODE")),
            api_keys=keys,
            db_path=env.get("MCA_X_DB", "mca_x.db"),
            database_url=env.get("DATABASE_URL", ""),
            host=env.get("MCA_X_HOST", "127.0.0.1"),
            port=port, rate_limit_per_min=rate, max_body_bytes=max_body,
            request_timeout_secs=timeout,
            cors_origins=[o.strip() for o in env.get("MCA_X_CORS_ORIGINS", "").split(",") if o.strip()],
            log_level=env.get("MCA_X_LOG_LEVEL", "INFO").upper(),
        )

    def validate_startup(self) -> list[str]:
        """Fail closed. Returns warnings (non-fatal) for the startup log."""
        warnings = []
        if not self.dev_mode and not self.api_keys:
            raise ConfigError(
                "refusing to start without authentication: set "
                "MCA_X_API_KEYS='key:role:tenant,...' (generate a key: "
                "python3 -c \"import secrets; print(secrets.token_urlsafe(32))\"), "
                "or set MCA_X_DEV_MODE=1 for local development ONLY")
        if self.dev_mode:
            warnings.append("MCA_X_DEV_MODE=1: AUTHENTICATION DISABLED, admin on "
                            "tenant 'default'. Never use in production.")
        if self.database_url and not self.database_url.startswith(("postgres://", "postgresql://")):
            raise ConfigError("DATABASE_URL must be a postgres:// or postgresql:// URL")
        if not self.database_url:
            warnings.append("SQLite single-node profile (MCA_X_DB). For multi-process/"
                            "production scale set DATABASE_URL to Postgres+pgvector.")
        return warnings


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Structured JSON logs to stderr (one object per line)."""
    logger = logging.getLogger("mca_x")
    if not getattr(logger, "_mca_configured", False):
        handler = logging.StreamHandler(sys.stderr)

        class JsonFormatter(logging.Formatter):
            def format(self, record):
                payload = {"ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
                           "level": record.levelname, "logger": record.name,
                           "msg": record.getMessage()}
                for k in ("method", "path", "status", "latency_ms", "trace_id", "tenant"):
                    if hasattr(record, k):
                        payload[k] = getattr(record, k)
                if record.exc_info:
                    payload["exc"] = self.formatException(record.exc_info)
                return json.dumps(payload)

        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.propagate = False
        logger._mca_configured = True
    logger.setLevel(getattr(logging, level, logging.INFO))
    return logger
