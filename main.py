
from ollama import Client
from time import perf_counter

# Configuration
MODEL_NAME = "qwen3:1.7b"
OLLAMA_HOST = "http://localhost:11434"

THINKING_ENABLED = False
KEEP_ALIVE = "30m"
CONTEXT_WINDOW = 8192

# Initialize the Ollama client
client = Client(host=OLLAMA_HOST)

# Initialize conversation context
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

print("Genesis AI Assistant v0.2")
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

    answer = ""
    final_response = None
    first_content_time = None
    start_time = perf_counter()

    try:
        stream = client.chat(
            model=MODEL_NAME,
            messages=messages,
            think=THINKING_ENABLED,
            stream=True,
            keep_alive=KEEP_ALIVE,
            options={
                "num_ctx": CONTEXT_WINDOW
            }
        )

        print("\nGenesis: ", end="", flush=True)

        # Process incremental response chunks
        for chunk in stream:

            content = chunk.message.content or ""

            if content:

                if first_content_time is None:
                    first_content_time = (
                        perf_counter() - start_time
                    )

                print(content, end="", flush=True)

                # Reconstruct the complete answer
                answer += content

            if chunk.done:
                final_response = chunk

        if final_response is None:
            raise RuntimeError("Incomplete model response.")

        print()

    except KeyboardInterrupt:
        messages.pop()
        print("\nGeneration interrupted.")
        continue

    except Exception as error:
        messages.pop()
        print(f"\nError: {error}")
        continue

    # Save the complete answer to conversation history
    messages.append({
        "role": "assistant",
        "content": answer
    })

    # Calculate response statistics
    word_count = len(answer.split())

    print("\nPerformance Statistics")
    print("-" * 50)

    print(f"Model: {final_response.model}")
    print(f"Word count: {word_count}")
    print(f"Input tokens: {final_response.prompt_eval_count}")
    print(f"Generated tokens: {final_response.eval_count}")

    if final_response.total_duration is not None:
        total_time = final_response.total_duration / 1e9
        print(f"Total duration: {total_time:.2f} seconds")

    if first_content_time is not None:
        print(
            f"Time to first content: "
            f"{first_content_time:.2f} seconds"
        )

    if final_response.eval_duration and final_response.eval_count:
        speed = (
            final_response.eval_count * 1e9
            / final_response.eval_duration
        )
        print(f"Generation speed: {speed:.2f} tokens/sec")

    print(f"Conversation messages: {len(messages)}")

print("Genesis session ended.")
