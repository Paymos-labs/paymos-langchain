from __future__ import annotations

import re
from collections.abc import Iterable

REDACTED = "[REDACTED]"

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:sk|rk)_(?:test|live)_[A-Za-z0-9_-]+"),
    re.compile(r"\bwhsec_[A-Za-z0-9_-]+"),
    re.compile(r"HMAC-SHA256\s+[^\s,;]+", re.IGNORECASE),
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/-]+=*", re.IGNORECASE),
)


class PaymosToolError(Exception):
    """Base exception raised when a Paymos AI agent tool fails."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "tool_error",
        tool_name: str | None = None,
        status_code: int | None = None,
    ) -> None:
        self.code = code
        self.tool_name = tool_name
        self.status_code = status_code
        super().__init__(message)


class ToolPermissionError(PaymosToolError):
    """Raised when a tool is disabled by permissions or outside the configured API key scope."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "tool_permission_denied",
        tool_name: str | None = None,
    ) -> None:
        super().__init__(message, code=code, tool_name=tool_name)


class ToolValidationError(PaymosToolError):
    """Raised when tool arguments fail schema or runtime validation."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "tool_validation_error",
        tool_name: str | None = None,
    ) -> None:
        super().__init__(message, code=code, tool_name=tool_name)


def sanitize_error_message(message: str, secrets: Iterable[str] | None = None) -> str:
    """Redact explicit secret values and common Paymos/HTTP credential patterns from an error message."""
    sanitized = str(message)
    if secrets is not None:
        unique_secrets = sorted(
            {secret for secret in secrets if isinstance(secret, str) and secret},
            key=len,
            reverse=True,
        )
        for secret in unique_secrets:
            sanitized = sanitized.replace(secret, REDACTED)

    for pattern in _SECRET_PATTERNS:
        sanitized = pattern.sub(REDACTED, sanitized)

    return sanitized
