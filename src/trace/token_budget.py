"""Per-episode actor-token budget enforcement for matched token-cap sweeps.

Implements the budget accounting contract:
  - Cumulative actor input and output tokens are tracked across extraction,
    method-specific processing, answering, and recorded retries.
  - A call is admitted only if its input-token estimate plus the fixed
    completion reservation (default 8,192 tokens) fits within the remaining
    per-episode allowance.
  - Judge and embedding usage are tracked separately and excluded from the
    actor budget.
  - Budget exhaustion raises ``TokenBudgetExhaustedError`` so the caller can
    score all native probes as zero while keeping the episode in the denominator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping


DEFAULT_COMPLETION_RESERVATION = 8_192


class TokenBudgetExhaustedError(RuntimeError):
    """Raised when an episode exceeds its per-episode actor-token cap."""

    def __init__(
        self,
        message: str,
        *,
        cap_tokens: int,
        used_tokens: int,
        requested_input_tokens: int,
        completion_reservation: int,
    ) -> None:
        super().__init__(message)
        self.cap_tokens = cap_tokens
        self.used_tokens = used_tokens
        self.requested_input_tokens = requested_input_tokens
        self.completion_reservation = completion_reservation


def estimate_prompt_tokens(*parts: str | None) -> int:
    """Conservative character-based input-token estimator (~3.5 chars/token)."""

    total_chars = sum(len(part) for part in parts if part)
    if total_chars == 0:
        return 0
    return max(1, math.ceil(total_chars / 3.5))


@dataclass
class EpisodeTokenBudget:
    cap_tokens: int
    completion_reservation: int = DEFAULT_COMPLETION_RESERVATION
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    admitted_calls: int = 0
    exhausted: bool = False
    exhaustion_reason: str | None = None
    call_log: list[dict[str, object]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.cap_tokens < 1:
            raise ValueError("cap_tokens must be positive")
        if self.completion_reservation < 0:
            raise ValueError("completion_reservation must be non-negative")

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.cap_tokens - self.total_tokens)

    def check_admissible(
        self,
        *,
        prompt: str,
        system: str | None = None,
        estimated_input_tokens: int | None = None,
    ) -> int:
        input_est = (
            estimated_input_tokens
            if estimated_input_tokens is not None
            else estimate_prompt_tokens(system, prompt)
        )
        required = input_est + self.completion_reservation
        if self.exhausted or self.total_tokens + required > self.cap_tokens:
            self.exhausted = True
            self.exhaustion_reason = (
                f"actor token budget exhausted: used={self.total_tokens}, "
                f"estimated_input={input_est}, "
                f"reservation={self.completion_reservation}, "
                f"cap={self.cap_tokens}"
            )
            raise TokenBudgetExhaustedError(
                self.exhaustion_reason,
                cap_tokens=self.cap_tokens,
                used_tokens=self.total_tokens,
                requested_input_tokens=input_est,
                completion_reservation=self.completion_reservation,
            )
        return input_est

    def charge(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int | None = None,
        stage: str = "actor_call",
    ) -> None:
        p = max(0, int(prompt_tokens))
        c = max(0, int(completion_tokens))
        t = max(p + c, int(total_tokens)) if total_tokens is not None else p + c
        self.prompt_tokens += p
        self.completion_tokens += c
        self.total_tokens += t
        self.admitted_calls += 1
        self.call_log.append(
            {
                "stage": stage,
                "prompt_tokens": p,
                "completion_tokens": c,
                "total_tokens": t,
                "cumulative_total_tokens": self.total_tokens,
            }
        )
        if self.total_tokens > self.cap_tokens:
            self.exhausted = True
            self.exhaustion_reason = (
                f"billed actor tokens exceeded cap: used={self.total_tokens}, "
                f"cap={self.cap_tokens}"
            )
            raise TokenBudgetExhaustedError(
                self.exhaustion_reason,
                cap_tokens=self.cap_tokens,
                used_tokens=self.total_tokens,
                requested_input_tokens=p,
                completion_reservation=self.completion_reservation,
            )

    def record(self) -> dict[str, object]:
        return {
            "cap_tokens": self.cap_tokens,
            "completion_reservation": self.completion_reservation,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "admitted_calls": self.admitted_calls,
            "exhausted": self.exhausted,
            "exhaustion_reason": self.exhaustion_reason,
        }


class BudgetedActorProvider:
    """Proxy wrapping an actor LLM provider with per-episode token-cap guards."""

    def __init__(self, provider: Any, budget: EpisodeTokenBudget) -> None:
        self._provider = provider
        self.budget = budget

    def __getattr__(self, name: str) -> Any:
        return getattr(self._provider, name)

    def complete(self, prompt: str, *args: Any, **kwargs: Any) -> Any:
        system = kwargs.get("system")
        self.budget.check_admissible(prompt=prompt, system=system)
        completion = self._provider.complete(prompt, *args, **kwargs)
        self.budget.charge(
            prompt_tokens=getattr(completion, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(completion, "completion_tokens", 0) or 0,
            total_tokens=getattr(completion, "total_tokens", None),
            stage="complete",
        )
        return completion

    def complete_with_forced_tool(
        self, prompt: str, *args: Any, **kwargs: Any
    ) -> Any:
        system = kwargs.get("system")
        self.budget.check_admissible(prompt=prompt, system=system)
        completion = self._provider.complete_with_forced_tool(
            prompt, *args, **kwargs
        )
        self.budget.charge(
            prompt_tokens=getattr(completion, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(completion, "completion_tokens", 0) or 0,
            total_tokens=getattr(completion, "total_tokens", None),
            stage="complete_with_forced_tool",
        )
        return completion


__all__ = [
    "BudgetedActorProvider",
    "DEFAULT_COMPLETION_RESERVATION",
    "EpisodeTokenBudget",
    "TokenBudgetExhaustedError",
    "estimate_prompt_tokens",
]
