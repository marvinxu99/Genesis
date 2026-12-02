
from ollama import Client

# Configuration
MODEL_NAME = "qwen3:1.7b"
OLLAMA_HOST = "http://localhost:11434"

THINKING_ENABLED = False
KEEP_ALIVE = "30m"
CONTEXT_WINDOW = 8192

# Initialize the Ollama client
client = Client(host=OLLAMA_HOST)

messages = [
    {
        "role": "system",
        "content": (
            "You are Genesis, a private personal AI assistant. "
            "Provide accurate, concise and useful answers. "
            "Acknowledge uncertainty when appropriate."
        )
    }
]

print("Genesis AI Assistant v0.1")
print("Type 'exit' to quit or 'clear' to reset the conversation.")

while True:

    prompt = input("\nYou: ").strip()

    if prompt.lower() == "exit":
        break

    if prompt.lower() == "clear":
        messages = messages[:1]
        print("Conversation cleared.")
        continue

    if not prompt:
        continue

    messages.append({
        "role": "user",
        "content": prompt
    })

    try:
        response = client.chat(
            model=MODEL_NAME,
            messages=messages,
            think=THINKING_ENABLED,
            stream=False,
            keep_alive=KEEP_ALIVE,
            options = {
                "num_ctx": CONTEXT_WINDOW
            }
        )

        answer = response.message.content

        word_count = len(answer.split())
        print(f"Word count: {word_count}")

    except Exception as error:
        messages.pop()
        print(f"Error: {error}")
        continue

    messages.append({
        "role": "assistant",
        "content": answer
    })

    print(f"\nGenesis: {answer}")
    
    # Display performance statistics
    print("\nPerformance Statistics")
    print("-" * 50)

    print(f"Model: {response.model}")
    print(f"Input tokens: {response.prompt_eval_count}")
    print(f"Generated tokens: {response.eval_count}")
    print(f"Total duration: {response.total_duration / 1e9:.2f} seconds")

    if response.eval_duration and response.eval_count:
        speed = response.eval_count * 1e9 / response.eval_duration
        print(f"Generation speed: {speed:.2f} tokens/sec")

print("Genesis session ended.")
