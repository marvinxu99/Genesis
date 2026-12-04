
from transformers import AutoTokenizer


TOKENIZER_MODEL = "Qwen/Qwen3-1.7B"


def main() -> None:

    print("Genesis Tokenization Experiment")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_MODEL,
        trust_remote_code=False,
        local_files_only=True
    )

    print(f"Tokenizer: {TOKENIZER_MODEL}")
    print(f"Base vocabulary size: {tokenizer.vocab_size}")
    print(f"Total tokenizer size: {len(tokenizer)}")

    while True:

        text = input("\nEnter text: ").strip()

        if text.lower() == "exit":
            break

        if not text:
            continue

        # Convert text to token IDs
        token_ids = tokenizer.encode(
            text,
            add_special_tokens=False
        )

        # Convert token IDs to token strings
        tokens = tokenizer.convert_ids_to_tokens(
            token_ids
        )

        # Reconstruct original text
        decoded_text = tokenizer.decode(
            token_ids,
            clean_up_tokenization_spaces=False
        )

        print("\nTokenization Results")
        print("-" * 60)

        print(f"Original text: {text}")
        print(f"Character count: {len(text)}")
        print(f"Word count: {len(text.split())}")
        print(f"Token count: {len(token_ids)}")

        print(f"\nTokens: {tokens}")
        print(f"\nToken IDs: {token_ids}")

        print("\nIndividual Tokens")
        print("-" * 60)

        for index, (token, token_id) in enumerate(
            zip(tokens, token_ids),
            start=1
        ):

            print(
                f"{index:3} | "
                f"{token_id:7} | "
                f"{token!r}"
            )

        print(f"\nDecoded text: {decoded_text}")

        print(
            f"Round-trip match: "
            f"{decoded_text == text}"
        )

    print("\nTokenization experiment ended.")


if __name__ == "__main__":
    main()
