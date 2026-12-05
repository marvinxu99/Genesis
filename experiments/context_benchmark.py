
import csv

from dataclasses import replace
from pathlib import Path
from statistics import mean

from genesis.config import settings, PROJECT_ROOT
from genesis.conversation import Conversation
from genesis.inference import InferenceEngine
from genesis.metrics import calculate_metrics


CONTEXT_SIZES = [
    4096,
    8192,
    16384
]

RUNS_PER_CONTEXT = 3

PROMPT = (
    "Explain what artificial intelligence is "
    "in approximately 100 words."
)

RESULT_FILE = (
    PROJECT_ROOT
    / "logs"
    / "context_benchmarks.csv"
)


def benchmark_context(context_size: int) -> list:

    configuration = replace(
        settings,
        context_window=context_size,
        thinking_enabled=False,
        temperature=0.0,
        max_output_tokens=256
    )

    engine = InferenceEngine(configuration)

    conversation = Conversation(
        configuration.system_prompt
    )

    conversation.add_user_message(PROMPT)

    print("\n" + "=" * 60)
    print(f"Context window: {context_size:,} tokens")
    print("=" * 60)

    # Warm-up request
    print("Warming up model...")

    engine.generate(
        messages=[
            {
                "role": "user",
                "content": "Say hello."
            }
        ]
    )

    results = []

    for run in range(1, RUNS_PER_CONTEXT + 1):

        print(f"\nBenchmark run {run}")

        result = engine.generate(
            messages=conversation.messages
        )

        metrics = calculate_metrics(
            result=result,
            settings=configuration,
            message_count=3
        )

        results.append(metrics)

        print(
            f"Total latency: "
            f"{metrics.elapsed_time:.2f} seconds"
        )

        print(f"Input tokens: {metrics.input_tokens}")
        print(f"Output tokens: {metrics.output_tokens}")

        if metrics.ttft is not None:
            print(f"TTFT: {metrics.ttft:.2f} seconds")

        if metrics.generation_speed is not None:
            print(
                f"Generation speed: "
                f"{metrics.generation_speed:.2f} tokens/s"
            )

        print(
            f"Completion reason: "
            f"{metrics.completion_reason}"
        )

    # Pause to allow runtime inspection
    print("\nOpen another CMD window and execute:")
    print("ollama ps")

    input(
        "\nRecord runtime memory and context size, "
        "then press Enter to continue..."
    )

    return results


def save_results(context_size: int, results: list):

    RESULT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    write_header = (
        not RESULT_FILE.exists()
        or RESULT_FILE.stat().st_size == 0
    )

    fields = [
        "context_window",
        "run",
        "input_tokens",
        "output_tokens",
        "latency",
        "ttft",
        "generation_speed",
        "prompt_speed",
        "load_duration",
        "completion_reason"
    ]

    with RESULT_FILE.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        if write_header:
            writer.writeheader()

        for run, metrics in enumerate(
            results,
            start=1
        ):

            writer.writerow({
                "context_window": context_size,
                "run": run,
                "input_tokens": metrics.input_tokens,
                "output_tokens": metrics.output_tokens,
                "latency": metrics.elapsed_time,
                "ttft": metrics.ttft,
                "generation_speed": metrics.generation_speed,
                "prompt_speed": metrics.prompt_speed,
                "load_duration": metrics.load_duration,
                "completion_reason": metrics.completion_reason
            })


def main() -> None:

    print("Genesis Context Window Benchmark")
    print("=" * 60)

    for context_size in CONTEXT_SIZES:

        results = benchmark_context(context_size)

        save_results(context_size, results)

        speeds = [
            m.generation_speed
            for m in results
            if m.generation_speed is not None
        ]

        print(f"\nContext: {context_size:,}")

        print(
            f"Average latency: "
            f"{mean(m.elapsed_time for m in results):.2f} s"
        )

        if speeds:
            print(
                f"Average generation speed: "
                f"{mean(speeds):.2f} tokens/s"
            )

    print(f"\nResults saved to: {RESULT_FILE}")


if __name__ == "__main__":
    main()
