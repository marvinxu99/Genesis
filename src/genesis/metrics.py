
import csv

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

from genesis.config import Settings, PROJECT_ROOT
from genesis.inference import InferenceResult


BENCHMARK_FILE = PROJECT_ROOT / "logs" / "benchmarks.csv"


def seconds(nanoseconds: int | None) -> float | None:

    if nanoseconds is None:
        return None

    return nanoseconds / 1e9


def tokens_per_second(
    count: int | None,
    duration: int | None
) -> float | None:

    if count is None or not duration:
        return None

    return count * 1e9 / duration


@dataclass(frozen=True)
class InferenceMetrics:

    timestamp: str
    model: str

    # Model configuration
    temperature: float
    top_p: float
    thinking_enabled: bool
    context_window: int
    max_output_tokens: int

    # Response measurements
    word_count: int
    character_count: int
    input_tokens: int | None
    output_tokens: int | None
    conversation_messages: int

    # Timing measurements
    server_duration: float | None
    elapsed_time: float
    ttft: float | None
    load_duration: float | None
    prompt_duration: float | None
    generation_duration: float | None

    # Performance measurements
    prompt_speed: float | None
    generation_speed: float | None
    context_utilization: float | None

    # Completion status
    completion_reason: str | None


def calculate_metrics(
    result: InferenceResult,
    settings: Settings,
    message_count: int
) -> InferenceMetrics:

    response = result.response

    input_tokens = response.prompt_eval_count
    output_tokens = response.eval_count

    context_utilization = None

    if input_tokens is not None and output_tokens is not None:

        context_utilization = (
            (input_tokens + output_tokens)
            / settings.context_window
            * 100
        )

    return InferenceMetrics(

        timestamp=datetime.now(
            timezone.utc
        ).isoformat(),

        model=response.model or settings.model_name,

        temperature=settings.temperature,
        top_p=settings.top_p,
        thinking_enabled=settings.thinking_enabled,
        context_window=settings.context_window,
        max_output_tokens=settings.max_output_tokens,

        word_count=len(result.answer.split()),
        character_count=len(result.answer),

        input_tokens=input_tokens,
        output_tokens=output_tokens,
        conversation_messages=message_count,

        server_duration=seconds(
            response.total_duration
        ),

        elapsed_time=result.elapsed_time,

        ttft=result.first_content_time,

        load_duration=seconds(
            response.load_duration
        ),

        prompt_duration=seconds(
            response.prompt_eval_duration
        ),

        generation_duration=seconds(
            response.eval_duration
        ),

        prompt_speed=tokens_per_second(
            input_tokens,
            response.prompt_eval_duration
        ),

        generation_speed=tokens_per_second(
            output_tokens,
            response.eval_duration
        ),

        context_utilization=context_utilization,

        completion_reason=response.done_reason
    )


def format_number(
    value: float | None,
    unit: str = ""
) -> str:

    if value is None:
        return "N/A"

    return f"{value:.2f}{unit}"


def display_metrics(metrics: InferenceMetrics) -> None:

    print("\nPerformance Statistics")
    print("-" * 50)

    print(f"Model: {metrics.model}")

    print(f"Temperature: {metrics.temperature}")

    print(f"Thinking enabled: {metrics.thinking_enabled}")

    print(f"Word count: {metrics.word_count}")

    print(f"Character count: {metrics.character_count}")

    print(f"Input tokens: {metrics.input_tokens}")

    print(f"Output tokens: {metrics.output_tokens}")

    print(
        f"Server duration: "
        f"{format_number(metrics.server_duration, ' s')}"
    )

    print(
        f"End-to-end latency: "
        f"{format_number(metrics.elapsed_time, ' s')}"
    )

    print(
        f"TTFT: "
        f"{format_number(metrics.ttft, ' s')}"
    )

    print(
        f"Model load time: "
        f"{format_number(metrics.load_duration, ' s')}"
    )

    print(
        f"Prompt speed: "
        f"{format_number(metrics.prompt_speed, ' tokens/s')}"
    )

    print(
        f"Generation speed: "
        f"{format_number(metrics.generation_speed, ' tokens/s')}"
    )

    print(
        f"Estimated context utilization: "
        f"{format_number(metrics.context_utilization, '%')}"
    )

    print(
        f"Conversation messages: "
        f"{metrics.conversation_messages}"
    )

    print(
        f"Completion reason: "
        f"{metrics.completion_reason}"
    )

    if metrics.completion_reason == "length":

        print(
            "Warning: Generation stopped at a length limit."
        )


def save_metrics(
    metrics: InferenceMetrics,
    filepath: Path = BENCHMARK_FILE
) -> Path:

    filepath.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    record = asdict(metrics)

    write_header = (
        not filepath.exists()
        or filepath.stat().st_size == 0
    )

    with filepath.open(
        mode="a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(record.keys())
        )

        if write_header:
            writer.writeheader()

        writer.writerow(record)

    return filepath
