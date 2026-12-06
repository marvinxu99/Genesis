
from genesis.config import settings
from genesis.conversation import Conversation
from genesis.tokenizer import TokenCounter

from genesis.context import (
    ContextManager,
    ContextOverflowError
)


def main() -> None:

    counter = TokenCounter()

    manager = ContextManager(
        settings=settings,
        token_counter=counter
    )

    conversation = Conversation(
        settings.system_prompt
    )

    print("Genesis Context Budget Experiment")
    print("=" * 60)

    print(
        f"Context window: "
        f"{manager.budget.context_window:,}"
    )

    print(
        f"Input budget: "
        f"{manager.budget.input_budget:,}"
    )

    print(
        f"Reserved output: "
        f"{manager.budget.reserved_output_tokens:,}"
    )

    print(
        f"Safety margin: "
        f"{manager.budget.safety_margin:,}"
    )

    user_text = (
        "Explain the fundamental principles "
        "of artificial intelligence."
    )

    assistant_text = (
        "Artificial intelligence is a field of "
        "computer science that develops systems "
        "capable of learning, reasoning, recognizing "
        "patterns and solving complex problems. "
    ) * 10

    for turn in range(1, 101):

        conversation.add_user_message(user_text)

        try:

            usage = manager.validate(
                conversation.messages
            )

        except ContextOverflowError as error:

            print(f"\nOverflow detected at turn {turn}")

            print(error)

            conversation.rollback_user_message()

            break

        print(
            f"Turn {turn:3} | "
            f"Input: {usage.input_tokens:5,} | "
            f"Remaining: {usage.remaining_tokens:5,} | "
            f"Utilization: {usage.utilization:6.2f}%"
        )

        conversation.add_assistant_message(
            assistant_text
        )

    else:

        print("\nNo overflow within 100 turns.")

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
