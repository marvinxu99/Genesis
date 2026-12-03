
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

from ollama import Client, ChatResponse

from genesis.config import Settings


@dataclass(frozen=True)
class InferenceResult:
    answer: str
    response: ChatResponse
    elapsed_time: float
    first_content_time: float | None


class InferenceEngine:

    def __init__(self, settings: Settings):

        self.settings = settings

        self.client = Client(
            host=settings.ollama_host
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        on_content: Callable[[str], None] | None = None
    ) -> InferenceResult:

        answer_parts: list[str] = []
        final_response = None
        first_content_time = None
        stream = None

        start_time = perf_counter()

        try:

            stream = self.client.chat(
                model=self.settings.model_name,
                messages=messages,
                think=self.settings.thinking_enabled,
                stream=True,
                keep_alive=self.settings.keep_alive,
                options={
                    "num_ctx": self.settings.context_window,
                    "temperature": self.settings.temperature,
                    "top_p": self.settings.top_p,
                    "num_predict": self.settings.max_output_tokens
                }
            )

            for chunk in stream:

                content = chunk.message.content or ""

                if content:

                    if first_content_time is None:

                        first_content_time = (
                            perf_counter() - start_time
                        )

                    answer_parts.append(content)

                    if on_content is not None:
                        on_content(content)

                if chunk.done:
                    final_response = chunk

            if final_response is None:
                raise RuntimeError(
                    "Incomplete model response."
                )

            return InferenceResult(
                answer="".join(answer_parts),
                response=final_response,
                elapsed_time=perf_counter() - start_time,
                first_content_time=first_content_time
            )

        finally:

            if stream is not None:
                stream.close()
