
from ollama import Client

MODEL = "qwen3:1.7b"

client = Client(host="http://localhost:11434")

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
            model=MODEL,
            messages=messages,
            think=False,
            keep_alive="30m",
            options = {
                "num_ctx": 8192
            }
        )

        answer = response.message.content

        word_count = len(answer.split())
        print("content length:", word_count)

    except Exception as error:
        messages.pop()
        print(f"Error: {error}")
        continue

    messages.append({
        "role": "assistant",
        "content": answer
    })

    print(f"\nGenesis: {answer}")

print("Genesis session ended.")
