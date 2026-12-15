"""Thin wrapper around the Anthropic SDK with a template fallback.

- The key comes from settings as a SecretStr and is only unwrapped to build the client.
- `complete()` returns None when the LLM is disabled, refuses, or keeps failing; callers then
  use their deterministic template and record why in `generated_by`.
- No sampling parameters are sent (the current API rejects them), so outputs vary between runs;
  callers that need reproducibility cache results by prompt hash.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

import anthropic
from anthropic.types import MessageParam, OutputConfigParam

from claims_core.settings import Settings, get_settings

log = logging.getLogger(__name__)
# keep HTTP client debug logging (which can include request headers) switched off
for _name in ("anthropic", "httpx", "httpx2", "httpcore"):
    logging.getLogger(_name).setLevel(logging.WARNING)


@dataclass(frozen=True)
class LLMResult:
    text: str | None
    generated_by: str  # model id, or "template:<reason>"
    request_id: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0  # includes thinking


@lru_cache(maxsize=1)
def _client(timeout: float, max_retries: int) -> anthropic.Anthropic:
    key = get_settings().anthropic_api_key
    assert key is not None
    return anthropic.Anthropic(
        api_key=key.get_secret_value(), timeout=timeout, max_retries=max_retries
    )


def complete(
    system: str,
    user: str,
    *,
    effort: str = "low",
    max_tokens: int = 4000,
    settings: Settings | None = None,
) -> LLMResult:
    s = settings or get_settings()
    if s.llm_provider != "anthropic":
        return LLMResult(None, "template:provider")
    if not s.llm_enabled:
        return LLMResult(None, "template:no-key")
    try:
        messages: list[MessageParam] = [{"role": "user", "content": user}]
        output_config: OutputConfigParam = {"effort": effort}  # type: ignore[typeddict-item]
        msg = _client(60.0, 4).messages.create(
            model=s.llm_model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            output_config=output_config,
        )
    except anthropic.AuthenticationError:
        log.warning("LLM authentication failed; using templates")
        return LLMResult(None, "template:auth-error")
    except anthropic.RateLimitError:
        log.warning("LLM still rate limited after retries; using a template")
        return LLMResult(None, "template:rate-limited")
    except anthropic.APIStatusError as exc:
        log.warning("LLM API error %s; using a template", exc.status_code)
        return LLMResult(None, f"template:api-error-{exc.status_code}")
    except anthropic.APIConnectionError:
        log.warning("LLM unreachable; using a template")
        return LLMResult(None, "template:connection-error")
    used = {"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}
    if msg.stop_reason == "refusal":
        return LLMResult(None, "template:refusal", msg._request_id, **used)
    text = "".join(block.text for block in msg.content if block.type == "text").strip()
    if not text or msg.stop_reason == "max_tokens":
        return LLMResult(None, "template:empty-or-truncated", msg._request_id, **used)
    return LLMResult(text, s.llm_model, msg._request_id, **used)
