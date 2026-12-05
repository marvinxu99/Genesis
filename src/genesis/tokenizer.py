# This component will be responsible for counting raw text tokens, counting formatted conversation tokens, 
# measuring chat-template overhead and comparing estimated token counts against Ollama's reported counts.

# We will use the original Qwen3 tokenizer and its chat template. The Qwen3 template supports generation 
# formatting and explicit thinking-mode configuration.


from transformers import AutoTokenizer


DEFAULT_TOKENIZER = "Qwen/Qwen3-1.7B"


class TokenCounter:

    def __init__(
        self,
        model_name: str = DEFAULT_TOKENIZER,
        local_files_only: bool = True
    ):

        self.model_name = model_name

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=False,
            local_files_only=local_files_only
        )

    def encode(self, text: str) -> list[int]:

        return self.tokenizer.encode(
            text,
            add_special_tokens=False
        )

    def decode(self, token_ids: list[int]) -> str:

        return self.tokenizer.decode(
            token_ids,
            clean_up_tokenization_spaces=False
        )

    def count_text(self, text: str) -> int:

        return len(self.encode(text))

    def format_messages(
        self,
        messages: list[dict[str, str]],
        thinking_enabled: bool = False
    ) -> str:

        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking_enabled
        )

    def count_messages(
        self,
        messages: list[dict[str, str]],
        thinking_enabled: bool = False
    ) -> int:

        formatted_text = self.format_messages(
            messages,
            thinking_enabled=thinking_enabled
        )

        return self.count_text(formatted_text)

    @property
    def vocabulary_size(self) -> int:

        return len(self.tokenizer)
