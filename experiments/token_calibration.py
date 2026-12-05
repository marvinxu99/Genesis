
from dataclasses import replace
from statistics import mean

from genesis.config import settings
from genesis.conversation import Conversation
from genesis.inference import InferenceEngine
from genesis.tokenizer import TokenCounter


TEST_PROMPTS = [
    "What is AI?",

    "Explain the difference between machine learning "
    "and deep learning.",

    "我正在学习人工智能技术。请解释什么是机器学习。",

    'Explain this Python code: print("Hello World")',

    "Explain RAG, embeddings, and semantic search.",

    "What does the number 12345678901234567890 represent?"
]


def main() -> None:

    counter = TokenCounter()

    configuration = replace(
        settings,
        thinking_enabled=False,
        temperature=0.0,
        max_output_tokens=64
    )

    engine = InferenceEngine(configuration)

    errors = []

    print("Genesis Token Calibration")
    print("=" * 60)

    for index, prompt in enumerate(
        TEST_PROMPTS,
        start=1
    ):

        conversation = Conversation(
            configuration.system_prompt
        )

        conversation.add_user_message(prompt)

        messages = conversation.messages

        estimated = counter.count_messages(
            messages,
            thinking_enabled=False
        )

        result = engine.generate(
            messages=messages
        )

        reported = result.response.prompt_eval_count

        print(f"\nTest {index}")
        print("-" * 60)

        print(f"Prompt: {prompt}")

        print(f"Estimated tokens: {estimated}")

        print(f"Ollama reported tokens: {reported}")

        if reported is None:
            continue

        difference = reported - estimated

        errors.append(difference)

        print(f"Difference: {difference:+d}")

        if reported > 0:

            error_rate = (
                abs(difference) / reported * 100
            )

            print(f"Absolute error: {error_rate:.2f}%")

    print("\nCalibration Summary")
    print("=" * 60)

    if errors:

        print(f"Completed comparisons: {len(errors)}")

        print(
            f"Mean signed error: "
            f"{mean(errors):.2f} tokens"
        )

        print(
            f"Mean absolute error: "
            f"{mean(abs(e) for e in errors):.2f} tokens"
        )

        print(
            f"Maximum observed underestimation: "
            f"{max(0, max(errors))} tokens"
        )

        print(
            f"Maximum absolute error: "
            f"{max(abs(e) for e in errors)} tokens"
        )


if __name__ == "__main__":
    main()
