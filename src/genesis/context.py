# ContextManager:
# This component determines what information should be sent to the AI model on each inference request.
"""
Instead of simply increasing context capacity indefinitely, we will eventually use a combination of 
recent conversation history, summarized history, relevant retrieved information, persistent user 
preferences and reserved generation capacity.

This is part of a broader AI engineering discipline known as context engineering.
"""

from dataclasses import dataclass

from genesis.config import Settings
from genesis.tokenizer import TokenCounter


class ContextOverflowError(ValueError):
    """Raised when estimated input exceeds its context budget."""


@dataclass(frozen=True)
class ContextBudget:

    context_window: int
    reserved_output_tokens: int
    safety_margin: int = 128

    def __post_init__(self) -> None:

        if self.context_window <= 0:
            raise ValueError(
                "Context window must be positive."
            )

        if self.reserved_output_tokens <= 0:
            raise ValueError(
                "Reserved output tokens must be positive."
            )

        if self.safety_margin < 0:
            raise ValueError(
                "Safety margin cannot be negative."
            )

        if self.input_budget <= 0:
            raise ValueError(
                "No available input capacity."
            )

    @property
    def input_budget(self) -> int:

        return (
            self.context_window
            - self.reserved_output_tokens
            - self.safety_margin
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings
    ) -> "ContextBudget":

        return cls(
            context_window=settings.context_window,
            reserved_output_tokens=settings.max_output_tokens,
            safety_margin=settings.context_safety_margin
        )


@dataclass(frozen=True)
class ContextUsage:

    budget: ContextBudget
    input_tokens: int
    message_count: int

    def __post_init__(self) -> None:

        if self.input_tokens < 0:
            raise ValueError(
                "Input token count cannot be negative."
            )

    @property
    def remaining_tokens(self) -> int:

        return (
            self.budget.input_budget
            - self.input_tokens
        )

    @property
    def utilization(self) -> float:

        return (
            self.input_tokens
            / self.budget.input_budget
            * 100
        )

    @property
    def fits_budget(self) -> bool:

        return self.remaining_tokens >= 0

    @property
    def overflow_tokens(self) -> int:

        return max(0, -self.remaining_tokens)


@dataclass(frozen=True)
class ContextSelection:

    messages: list[dict[str, str]]

    original_usage: ContextUsage

    selected_usage: ContextUsage

    @property
    def dropped_messages(self) -> int:

        return (
            self.original_usage.message_count
            - self.selected_usage.message_count
        )

    @property
    def dropped_turns(self) -> int:

        return self.dropped_messages // 2

    @property
    def saved_tokens(self) -> int:

        return (
            self.original_usage.input_tokens
            - self.selected_usage.input_tokens
        )

    @property
    def was_trimmed(self) -> bool:

        return self.dropped_messages > 0

    @property
    def retention_rate(self) -> float:

        original = self.original_usage.input_tokens

        if original == 0:
            return 100.0

        return (
            self.selected_usage.input_tokens
            / original
            * 100
        )


class ContextManager:

    def __init__(
        self,
        settings: Settings,
        token_counter: TokenCounter
    ):

        self.settings = settings

        self.token_counter = token_counter

    @property
    def budget(self) -> ContextBudget:

        return ContextBudget.from_settings(
            self.settings
        )

    def inspect(
        self,
        messages: list[dict[str, str]]
    ) -> ContextUsage:

        input_tokens = (
            self.token_counter.count_messages(
                messages,
                thinking_enabled=(
                    self.settings.thinking_enabled
                )
            )
        )

        return ContextUsage(
            budget=self.budget,
            input_tokens=input_tokens,
            message_count=len(messages)
        )

    def validate(
        self,
        messages: list[dict[str, str]]
    ) -> ContextUsage:

        usage = self.inspect(messages)

        if not usage.fits_budget:

            raise ContextOverflowError(
                f"Input requires approximately "
                f"{usage.input_tokens:,} tokens, "
                f"but only "
                f"{usage.budget.input_budget:,} "
                f"are available. "
                f"Reduce input by approximately "
                f"{usage.overflow_tokens:,} tokens."
            )

        return usage
