
from genesis.config import settings
from genesis.conversation import Conversation
from genesis.inference import InferenceEngine


def display_content(content: str) -> None:

    print(content, end="", flush=True)


def main() -> None:

    print("Genesis Inference Engine Test")
    print("-" * 50)

    engine = InferenceEngine(settings)

    conversation = Conversation(
        settings.system_prompt
    )

    conversation.add_user_message(
        "Explain what artificial intelligence is in 50 words."
    )

    print(f"Model: {settings.model_name}")
    print(f"Temperature: {settings.temperature}")
    print(f"Context window: {settings.context_window}")

    print("\nGenesis: ", end="", flush=True)

    result = engine.generate(
        messages=conversation.messages,
        on_content=display_content
    )

    conversation.add_assistant_message(
        result.answer
    )

    print("\n\nTest Results")
    print("-" * 50)

    print(f"Word count: {len(result.answer.split())}")

    print(
        f"Elapsed time: "
        f"{result.elapsed_time:.2f} seconds"
    )

    if result.first_content_time is not None:

        print(
            f"TTFT: "
            f"{result.first_content_time:.2f} seconds"
        )

    print(f"Input tokens: {result.response.prompt_eval_count}")

    print(f"Output tokens: {result.response.eval_count}")

    print(f"Completion reason: {result.response.done_reason}")

    print(f"Conversation messages: {conversation.message_count}")

    assert result.answer.strip(), "Empty AI response."

    assert result.response.done, "Incomplete inference."

    assert conversation.message_count == 3

    print("\nInference engine test passed.")


if __name__ == "__main__":

    main()
