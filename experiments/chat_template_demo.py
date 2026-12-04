
from transformers import AutoTokenizer

from genesis.config import settings


tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen3-1.7B",
    trust_remote_code=False,
    local_files_only=True
)

messages = [
    {
        "role": "system",
        "content": settings.system_prompt
    },
    {
        "role": "user",
        "content": "What is AI?"
    }
]

# Format the conversation without tokenizing it
formatted_text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False
)

# Tokenize the formatted conversation
token_ids = tokenizer.encode(
    formatted_text,
    add_special_tokens=False
)

# Count tokens in the user prompt alone
user_tokens = tokenizer.encode(
    messages[-1]["content"],
    add_special_tokens=False
)

print("Formatted Conversation")
print("=" * 60)
print(formatted_text)

print("\nTokenization Statistics")
print("=" * 60)

print(f"User prompt tokens: {len(user_tokens)}")

print(f"Formatted conversation tokens: {len(token_ids)}")

print(
    f"Additional tokens: "
    f"{len(token_ids) - len(user_tokens)}"
)
