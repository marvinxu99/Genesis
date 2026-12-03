
from dataclasses import replace

from genesis import __version__
from genesis.config import Settings, settings
from genesis.conversation import Conversation
from genesis.inference import InferenceEngine
from genesis.metrics import (
    InferenceMetrics,
    calculate_metrics,
    display_metrics,
    save_metrics
)


class GenesisCLI:

    def __init__(self, configuration: Settings):

        self.settings = configuration

        self.engine = InferenceEngine(
            self.settings
        )

        self.conversation = Conversation(
            self.settings.system_prompt
        )

        self.last_metrics: InferenceMetrics | None = None

        self.running = True

    def display_banner(self) -> None:

        print("=" * 60)
        print(f"Genesis AI Assistant v{__version__}")
        print("Private, local-first AI assistant")
        print("=" * 60)

        print(f"Model: {self.settings.model_name}")
        print(f"Context window: {self.settings.context_window}")
        print(f"Thinking: {self.settings.thinking_enabled}")

        print("\nType /help for available commands.")

    def display_help(self) -> None:

        print("\nAvailable Commands")
        print("-" * 50)

        print("/help       Show available commands")
        print("/config     Show current configuration")
        print("/stats      Show latest inference statistics")
        print("/think on   Enable thinking mode")
        print("/think off  Disable thinking mode")
        print("/history    Show conversation history")
        print("/clear      Clear conversation history")
        print("/exit       Exit Genesis")

    def display_config(self) -> None:

        print("\nGenesis Configuration")
        print("-" * 50)

        print(f"Model: {self.settings.model_name}")
        print(f"Ollama host: {self.settings.ollama_host}")
        print(f"Thinking: {self.settings.thinking_enabled}")
        print(f"Keep alive: {self.settings.keep_alive}")
        print(f"Context window: {self.settings.context_window}")
        print(f"Temperature: {self.settings.temperature}")
        print(f"Top-p: {self.settings.top_p}")
        print(f"Output limit: {self.settings.max_output_tokens}")

    def display_history(self) -> None:

        print("\nConversation History")
        print("-" * 50)

        for message in self.conversation.messages:

            role = message["role"]

            if role == "system":
                continue

            content = message["content"]

            print(f"\n{role.upper()}: {content}")

        print(
            f"\nTotal messages: "
            f"{self.conversation.message_count}"
        )

    def set_thinking(self, enabled: bool) -> None:

        self.settings = replace(
            self.settings,
            thinking_enabled=enabled
        )

        self.engine.settings = self.settings

        status = "enabled" if enabled else "disabled"

        print(f"Thinking mode {status}.")

    def handle_command(self, prompt: str) -> bool:

        command = prompt.lower().split()

        if command in [["/exit"], ["exit"]]:

            self.running = False

        elif command in [["/clear"], ["clear"]]:

            self.conversation.clear()

            self.last_metrics = None

            print("Conversation cleared.")

        elif command == ["/help"]:

            self.display_help()

        elif command == ["/config"]:

            self.display_config()

        elif command == ["/stats"]:

            if self.last_metrics is None:

                print("No inference statistics available.")

            else:

                display_metrics(self.last_metrics)

        elif command == ["/history"]:

            self.display_history()

        elif command == ["/think", "on"]:

            self.set_thinking(True)

        elif command == ["/think", "off"]:

            self.set_thinking(False)

        elif prompt.startswith("/"):

            print("Unknown command. Type /help.")

        else:

            return False

        return True

    @staticmethod
    def display_content(content: str) -> None:

        print(content, end="", flush=True)

    def process_prompt(self, prompt: str) -> None:

        self.conversation.add_user_message(prompt)

        try:

            print("\nGenesis: ", end="", flush=True)

            result = self.engine.generate(
                messages=self.conversation.messages,
                on_content=self.display_content
            )

            if not result.answer.strip():
                raise RuntimeError("Model returned no visible answer.")

            print()

        except KeyboardInterrupt:

            self.conversation.rollback_user_message()

            print("\nGeneration interrupted.")

            return

        except Exception as error:

            self.conversation.rollback_user_message()

            print(f"\nInference error: {error}")

            return

        # Preserve the successful conversation turn
        self.conversation.add_assistant_message(
            result.answer
        )

        # Calculate and display performance metrics
        self.last_metrics = calculate_metrics(
            result=result,
            settings=self.settings,
            message_count=self.conversation.message_count
        )

        display_metrics(self.last_metrics)

        # Persist benchmark measurements
        try:

            save_metrics(self.last_metrics)

        except OSError as error:

            print(f"Warning: Unable to save benchmark: {error}")

    def run(self) -> None:

        self.display_banner()

        while self.running:

            try:

                prompt = input("\nYou: ").strip()

            except (KeyboardInterrupt, EOFError):

                print()
                break

            if not prompt:
                continue

            if self.handle_command(prompt):
                continue

            self.process_prompt(prompt)

        print("\nGenesis session ended.")


def main() -> None:

    cli = GenesisCLI(settings)

    cli.run()
