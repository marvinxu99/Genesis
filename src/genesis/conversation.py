
class Conversation:

    def __init__(self, system_prompt: str):

        self._system_prompt = system_prompt

        self.clear()

    def clear(self) -> None:

        self._messages = [
            {
                "role": "system",
                "content": self._system_prompt
            }
        ]

    def add_user_message(self, content: str) -> None:

        self._messages.append({
            "role": "user",
            "content": content
        })

    def add_assistant_message(self, content: str) -> None:

        self._messages.append({
            "role": "assistant",
            "content": content
        })

    def rollback_user_message(self) -> None:

        if (
            len(self._messages) > 1
            and self._messages[-1]["role"] == "user"
        ):
            self._messages.pop()

    @property
    def messages(self) -> list[dict[str, str]]:

        return [
            message.copy()
            for message in self._messages
        ]

    @property
    def message_count(self) -> int:

        return len(self._messages)
