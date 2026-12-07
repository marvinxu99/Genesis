
from genesis.config import settings

from genesis.tokenizer import TokenCounter

from genesis.summarizer import (
    ConversationSummarizer,
    RollingSummary
)

def main() -> None:

    counter = TokenCounter()

    summarizer = ConversationSummarizer(
        settings=settings,
        token_counter=counter
    )

    history = [
        {
            "role": "user",
            "content": (
                "My name is Marvin. I am developing "
                "a private AI assistant called Genesis."
            )
        },
        {
            "role": "assistant",
            "content": (
                "Genesis will be a local-first AI "
                "application designed to protect "
                "personal information."
            )
        },
        {
            "role": "user",
            "content": (
                "I am using Qwen3 1.7B through Ollama. "
                "My context window is 8192 tokens."
            )
        },
        {
            "role": "assistant",
            "content": (
                "We will reserve 2048 tokens for "
                "generation and 128 tokens as "
                "a safety margin."
            )
        },
        {
            "role": "user",
            "content": (
                "I grow seven fig varieties in Burnaby. "
                "Violette de Bordeaux will be grown "
                "in a container. I have five "
                "Ronde de Bordeaux trees."
            )
        },
        {
            "role": "assistant",
            "content": (
                "We can preserve your gardening "
                "preferences using future persistent "
                "memory functionality."
            )
        }
    ]

    # Add repetitive background information.
    for _ in range(5):

        history.extend([
            {
                "role": "user",
                "content": (
                    "Explain again why context "
                    "management is important."
                )
            },
            {
                "role": "assistant",
                "content": (
                    "Context management allows an "
                    "AI assistant to operate within "
                    "a finite token budget while "
                    "preserving relevant information. "
                ) * 8
            }
        ])

    print("Genesis Conversation Compression")
    print("=" * 60)

    result = summarizer.summarize(history)

    print("\nGenerated Summary")
    print("-" * 60)
    print(result.summary)

    print("\nCompression Statistics")
    print("-" * 60)

    print(f"Original tokens: {result.original_tokens:,}")

    print(f"Summary tokens: {result.summary_tokens:,}")

    print(f"Saved tokens: {result.saved_tokens:,}")

    print(
        f"Compression ratio: "
        f"{result.compression_ratio:.2f}:1"
    )

    print(
        f"Reduction: "
        f"{result.reduction_percentage:.2f}%"
    )

    print(
        f"Elapsed time: "
        f"{result.elapsed_time:.2f} seconds"
    )

    # Test incremental summarization.
    rolling = RollingSummary(summarizer)

    first = rolling.update(history)

    print("\nRolling summary revision:", first.revision)

    history.extend([
        {
            "role": "user",
            "content": (
                "Correction: the Genesis project "
                "will also support optional cloud AI."
            )
        },
        {
            "role": "assistant",
            "content": (
                "Understood. Local inference remains "
                "the default, with optional cloud "
                "integration."
            )
        }
    ])

    updated = rolling.update(history)

    print("\nUpdated Rolling Summary")
    print("-" * 60)
    print(updated.text)

    print("\nRevision:", updated.revision)

    print(
        "Summarized messages:",
        updated.summarized_messages
    )

if __name__ == "__main__":
    main()