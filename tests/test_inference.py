
import unittest

from types import SimpleNamespace
from unittest.mock import patch

from genesis.config import Settings
from genesis.inference import InferenceEngine


def make_chunk(content="", done=False):

    return SimpleNamespace(
        message=SimpleNamespace(
            content=content
        ),
        done=done
    )


class TestInferenceEngine(unittest.TestCase):

    def setUp(self):

        self.settings = Settings()

        self.messages = [
            {
                "role": "user",
                "content": "What is AI?"
            }
        ]

    @patch("genesis.inference.Client")
    def test_generate_answer(self, mock_client):

        mock_client.return_value.chat.return_value = (
            chunk for chunk in [
                make_chunk("Artificial"),
                make_chunk(" intelligence"),
                make_chunk(".", done=True)
            ]
        )

        engine = InferenceEngine(self.settings)

        result = engine.generate(self.messages)

        self.assertEqual(
            result.answer,
            "Artificial intelligence."
        )

        self.assertTrue(result.response.done)

        self.assertGreaterEqual(
            result.elapsed_time,
            0
        )

        self.assertIsNotNone(
            result.first_content_time
        )

    @patch("genesis.inference.Client")
    def test_streaming_callback(self, mock_client):

        mock_client.return_value.chat.return_value = (
            chunk for chunk in [
                make_chunk("Hello"),
                make_chunk(" Genesis"),
                make_chunk("!", done=True)
            ]
        )

        engine = InferenceEngine(self.settings)

        received = []

        result = engine.generate(
            self.messages,
            on_content=received.append
        )

        self.assertEqual(
            received,
            ["Hello", " Genesis", "!"]
        )

        self.assertEqual(
            result.answer,
            "Hello Genesis!"
        )

    @patch("genesis.inference.Client")
    def test_model_configuration(self, mock_client):

        mock_client.return_value.chat.return_value = (
            chunk for chunk in [
                make_chunk("Test", done=True)
            ]
        )

        engine = InferenceEngine(self.settings)

        engine.generate(self.messages)

        mock_client.return_value.chat.assert_called_once_with(
            model=self.settings.model_name,
            messages=self.messages,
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

    @patch("genesis.inference.Client")
    def test_connection_error(self, mock_client):

        mock_client.return_value.chat.side_effect = (
            ConnectionError("Ollama unavailable")
        )

        engine = InferenceEngine(self.settings)

        with self.assertRaises(ConnectionError):

            engine.generate(self.messages)

    @patch("genesis.inference.Client")
    def test_incomplete_stream(self, mock_client):

        mock_client.return_value.chat.return_value = (
            chunk for chunk in [
                make_chunk("Incomplete response")
            ]
        )

        engine = InferenceEngine(self.settings)

        with self.assertRaisesRegex(
            RuntimeError,
            "Incomplete model response"
        ):

            engine.generate(self.messages)


if __name__ == "__main__":
    unittest.main()
