# This experiment will simulate a long conversation and demonstrate that Genesis can select 
# an appropriate context without losing the original history.

from genesis.config import settings

from genesis.conversation import Conversation

from genesis.tokenizer import TokenCounter

from genesis.context import ContextManager

def main() -> None:

    counter = TokenCounter()

    manager = ContextManager(
        settings=settings,
        token_counter=counter
    )

    conversation = Conversation(
        settings.system_prompt
    )

    print("Genesis Sliding Window Experiment")
    print("=" * 60)

    # Construct 40 synthetic conversation turns.
    for turn in range(1, 41):

        conversation.add_user_message(
            f"Turn {turn}: Explain artificial "
            f"intelligence and its applications."
        )

        conversation.add_assistant_message(
            (
                f"Turn {turn}: Artificial intelligence "
                "enables computer systems to perform "
                "tasks associated with learning, reasoning, "
                "pattern recognition and decision making. "
            ) * 10
        )

    conversation.add_user_message(
        "Summarize our most recent discussion."
    )

    original_messages = conversation.messages

    selection = manager.select_messages(
        original_messages
    )

    print("\nOriginal Conversation")
    print("-" * 60)

    print(
        f"Messages: "
        f"{selection.original_usage.message_count:,}"
    )

    print(
        f"Input tokens: "
        f"{selection.original_usage.input_tokens:,}"
    )

    print(
        f"Utilization: "
        f"{selection.original_usage.utilization:.2f}%"
    )

    print("\nSelected Context")
    print("-" * 60)

    print(
        f"Messages: "
        f"{selection.selected_usage.message_count:,}"
    )

    print(
        f"Input tokens: "
        f"{selection.selected_usage.input_tokens:,}"
    )

    print(
        f"Remaining capacity: "
        f"{selection.selected_usage.remaining_tokens:,}"
    )

    print(
        f"Utilization: "
        f"{selection.selected_usage.utilization:.2f}%"
    )

    print("\nOptimization Results")
    print("-" * 60)

    print(f"Dropped messages: {selection.dropped_messages}")

    print(f"Dropped turns: {selection.dropped_turns}")

    print(f"Saved tokens: {selection.saved_tokens:,}")

    print(f"Retention rate: {selection.retention_rate:.2f}%")

    print(f"Was trimmed: {selection.was_trimmed}")

    print("\nSelected Messages")
    print("-" * 60)

    for message in selection.messages:

        content = message["content"]

        print(
            f"{message['role']:10} | "
            f"{content[:75]}"
        )

    # Verify the selected context.
    assert selection.selected_usage.fits_budget

    assert selection.messages[0] == original_messages[0]

    assert selection.messages[-1] == original_messages[-1]

    # Verify application history was preserved.
    assert conversation.messages == original_messages

    print("\nAll verification checks passed.")

    print(
        f"Original history still contains "
        f"{conversation.message_count} messages."
    )

if __name__ == "__main__":
    main()