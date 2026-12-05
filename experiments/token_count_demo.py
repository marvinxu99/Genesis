
from genesis.config import settings
from genesis.conversation import Conversation
from genesis.tokenizer import TokenCounter


def main() -> None:

    counter = TokenCounter()

    conversation = Conversation(
        settings.system_prompt
    )

    conversation.add_user_message(
        "What is artificial intelligence?"
    )

    conversation.add_assistant_message(
        "Artificial intelligence enables machines "
        "to perform tasks associated with human intelligence."
    )

    conversation.add_user_message(
        "Give me three examples."
    )

    messages = conversation.messages

    raw_total = 0

    print("Genesis Token Counting Experiment")
    print("=" * 60)

    for message in messages:

        content = message["content"]
        count = counter.count_text(content)

        raw_total += count

        print(f"\nRole: {message['role']}")
        print(f"Content: {content}")
        print(f"Tokens: {count}")

    formatted_total = counter.count_messages(
        messages,
        thinking_enabled=settings.thinking_enabled
    )

    overhead = formatted_total - raw_total

    print("\nToken Counting Summary")
    print("=" * 60)

    print(f"Raw content tokens: {raw_total}")

    print(f"Formatted tokens: {formatted_total}")

    print(f"Net template overhead: {overhead}")

    print("\nFormatted Conversation")
    print("=" * 60)

    print(
        counter.format_messages(
            messages,
            thinking_enabled=settings.thinking_enabled
        )
    )


if __name__ == "__main__":
    main()
