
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
            messages=messages
        )

        answer = response.message.content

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
