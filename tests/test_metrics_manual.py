
from genesis.config import settings
from genesis.conversation import Conversation
from genesis.inference import InferenceEngine

from genesis.metrics import (
    calculate_metrics,
    display_metrics,
    save_metrics
)


def display_content(content: str) -> None:

    print(content, end="", flush=True)


def main() -> None:

    engine = InferenceEngine(settings)

    conversation = Conversation(
        settings.system_prompt
    )

    conversation.add_user_message(
        "Explain the history of artificial intelligence "
        "in 100 words."
    )

    print("Genesis Performance Monitoring Test")
    print("-" * 50)

    print("\nGenesis: ", end="", flush=True)

    result = engine.generate(
        messages=conversation.messages,
        on_content=display_content
    )

    conversation.add_assistant_message(
        result.answer
    )

    print()

    metrics = calculate_metrics(
        result=result,
        settings=settings,
        message_count=conversation.message_count
    )

    display_metrics(metrics)

    filepath = save_metrics(metrics)

    print(f"\nBenchmark saved to: {filepath}")

    assert metrics.word_count > 0

    assert metrics.conversation_messages == 3

    assert metrics.elapsed_time > 0

    assert filepath.exists()

    print("\nPerformance monitoring test passed.")


if __name__ == "__main__":

    main()
