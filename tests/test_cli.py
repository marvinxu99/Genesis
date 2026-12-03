
import unittest

from unittest.mock import patch

from app.cli import GenesisCLI
from genesis.config import Settings


class TestGenesisCLI(unittest.TestCase):

    def setUp(self):

        self.engine_patch = patch(
            "app.cli.InferenceEngine"
        )

        self.mock_engine = self.engine_patch.start()

        self.addCleanup(
            self.engine_patch.stop
        )

        self.cli = GenesisCLI(
            Settings()
        )

    @patch("builtins.print")
    def test_help_command(self, mock_print):

        handled = self.cli.handle_command("/help")

        self.assertTrue(handled)

        mock_print.assert_called()

        self.cli.engine.generate.assert_not_called()

    @patch("builtins.print")
    def test_thinking_on(self, mock_print):

        self.cli.handle_command("/think on")

        self.assertTrue(
            self.cli.settings.thinking_enabled
        )

        self.assertTrue(
            self.cli.engine.settings.thinking_enabled
        )

    @patch("builtins.print")
    def test_thinking_off(self, mock_print):

        self.cli.handle_command("/think on")
        self.cli.handle_command("/think off")

        self.assertFalse(
            self.cli.settings.thinking_enabled
        )

    @patch("builtins.print")
    def test_clear_command(self, mock_print):

        self.cli.conversation.add_user_message(
            "Hello"
        )

        self.cli.conversation.add_assistant_message(
            "Hi"
        )

        self.cli.handle_command("/clear")

        self.assertEqual(
            self.cli.conversation.message_count,
            1
        )

        self.assertIsNone(self.cli.last_metrics)

    def test_exit_command(self):

        self.cli.handle_command("/exit")

        self.assertFalse(self.cli.running)

    def test_normal_prompt(self):

        handled = self.cli.handle_command(
            "What is artificial intelligence?"
        )

        self.assertFalse(handled)

    @patch("builtins.print")
    def test_unknown_command(self, mock_print):

        handled = self.cli.handle_command(
            "/unknown"
        )

        self.assertTrue(handled)

        self.cli.engine.generate.assert_not_called()

    @patch("builtins.print")
    def test_failed_inference_rollback(self, mock_print):

        self.cli.engine.generate.side_effect = (
            ConnectionError("Ollama unavailable")
        )

        self.cli.process_prompt("Hello")

        self.assertEqual(
            self.cli.conversation.message_count,
            1
        )

        self.assertIsNone(self.cli.last_metrics)


if __name__ == "__main__":
    unittest.main()
