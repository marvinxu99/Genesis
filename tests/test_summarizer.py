
import unittest

from types import SimpleNamespace
from unittest.mock import Mock, patch

from genesis.config import Settings

from genesis.summarizer import (
    ConversationSummarizer,
    RollingSummary,
    SummaryResult,
    SummaryError
)

class FakeTokenCounter:

    def count_text(self, text):

        return len(text.split())

    def count_messages(
        self,
        messages,
        thinking_enabled=False
    ):

        return sum(
            self.count_text(message["content"]) + 2
            for message in messages
        )

class TestSummarizer(unittest.TestCase):

    def setUp(self):

        self.settings = Settings()

        self.counter = FakeTokenCounter()

        patcher = patch(
            "genesis.summarizer.InferenceEngine"
        )

        self.mock_engine = patcher.start()

        self.addCleanup(patcher.stop)

        self.summarizer = ConversationSummarizer(
            settings=self.settings,
            token_counter=self.counter
        )

        self.history = [
            {
                "role": "user",
                "content": "My name is Marvin."
            },
            {
                "role": "assistant",
                "content": (
                    "Your name is Marvin. "
                    "I will use that information."
                )
            }
        ]

        self.summarizer.engine.generate.return_value = (
            SimpleNamespace(
                answer="User: Marvin.",
                elapsed_time=1.2,
                response=SimpleNamespace(
                    done_reason="stop"
                )
            )
        )

    def test_summary_configuration(self):

        configuration = (
            self.summarizer.summary_settings
        )

        self.assertFalse(
            configuration.thinking_enabled
        )

        self.assertEqual(
            configuration.temperature,
            0.0
        )

        self.assertEqual(
            configuration.max_output_tokens,
            512
        )

    def test_original_settings_unchanged(self):

        self.assertEqual(
            self.settings.max_output_tokens,
            2048
        )

    def test_build_messages(self):

        messages = self.summarizer.build_messages(
            self.history,
            previous_summary="Previous memory."
        )

        self.assertEqual(
            messages[0]["role"],
            "system"
        )

        self.assertEqual(
            messages[1]["role"],
            "user"
        )

        self.assertIn(
            "Previous memory.",
            messages[1]["content"]
        )

        self.assertIn(
            "My name is Marvin.",
            messages[1]["content"]
        )

    def test_generate_summary(self):

        result = self.summarizer.summarize(
            self.history
        )

        self.assertEqual(
            result.summary,
            "User: Marvin."
        )

        self.assertEqual(
            result.summary_tokens,
            2
        )

        self.assertEqual(
            result.processed_messages,
            2
        )

    def test_empty_history(self):

        with self.assertRaises(ValueError):

            self.summarizer.summarize([])

    def test_empty_summary(self):

        self.summarizer.engine.generate\
            .return_value.answer = ""

        with self.assertRaises(SummaryError):

            self.summarizer.summarize(self.history)

    def test_truncated_summary(self):

        self.summarizer.engine.generate\
            .return_value.response.done_reason = "length"

        with self.assertRaises(SummaryError):

            self.summarizer.summarize(self.history)

    def test_oversized_summary(self):

        self.summarizer.engine.generate\
            .return_value.answer = "word " * 513

        with self.assertRaises(SummaryError):

            self.summarizer.summarize(self.history)

    def test_non_compressing_summary(self):

        self.summarizer.engine.generate\
            .return_value.answer = "word " * 100

        with self.assertRaises(SummaryError):

            self.summarizer.summarize(self.history)

    def test_invalid_history(self):

        with self.assertRaises(ValueError):

            self.summarizer.summarize(
                self.history[:1]
            )

    def test_incremental_summary_can_grow(self):

        previous_summary = "Existing memory."

        # Simulate a summary larger than the previous
        # summary and new history combined.
        updated_summary = "word " * 30

        self.summarizer.engine.generate.return_value.answer = (
            updated_summary
        )

        result = self.summarizer.summarize(
            history=self.history,
            previous_summary=previous_summary
        )

        self.assertEqual(
            result.summary_tokens,
            30
        )

        self.assertGreater(
            result.summary_tokens,
            result.original_tokens
        )

        self.assertLessEqual(
            result.summary_tokens,
            self.settings.summary_max_tokens
        )

class TestSummaryResult(unittest.TestCase):

    def test_compression_statistics(self):

        result = SummaryResult(
            summary="Compressed memory.",
            original_tokens=1000,
            summary_tokens=100,
            processed_messages=20,
            elapsed_time=5.0
        )

        self.assertEqual(
            result.saved_tokens,
            900
        )

        self.assertEqual(
            result.compression_ratio,
            10.0
        )

        self.assertEqual(
            result.reduction_percentage,
            90.0
        )

class TestRollingSummary(unittest.TestCase):

    def setUp(self):

        self.summarizer = Mock()

        self.summarizer.context_manager.inspect\
            .return_value.fits_budget = True

        self.summarizer.summarize.return_value = (
            SummaryResult(
                summary="Updated memory.",
                original_tokens=100,
                summary_tokens=10,
                processed_messages=2,
                elapsed_time=1.0
            )
        )

        self.rolling = RollingSummary(
            self.summarizer
        )

        self.history = [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"}
        ]

    def test_initial_state(self):

        self.assertEqual(
            self.rolling.state.summarized_messages,
            0
        )

        self.assertEqual(
            self.rolling.state.text,
            ""
        )

    def test_first_update(self):

        state = self.rolling.update(self.history)

        self.assertEqual(
            state.summarized_messages,
            2
        )

        self.assertEqual(state.revision, 1)

    def test_no_duplicate_processing(self):

        self.rolling.update(self.history)

        self.rolling.update(self.history)

        self.summarizer.summarize\
            .assert_called_once()

    def test_incremental_update(self):

        self.rolling.update(self.history)

        new_turn = [
            {"role": "user", "content": "New question"},
            {"role": "assistant", "content": "New answer"}
        ]

        state = self.rolling.update(
            self.history + new_turn
        )

        self.summarizer.summarize\
            .assert_called_with(
                history=new_turn,
                previous_summary="Updated memory."
            )

        self.assertEqual(
            state.summarized_messages,
            4
        )

        self.assertEqual(state.revision, 2)

    def test_failed_update_preserves_state(self):

        original = self.rolling.state

        self.summarizer.summarize.side_effect = (
            SummaryError("Generation failed.")
        )

        with self.assertRaises(SummaryError):

            self.rolling.update(self.history)

        self.assertEqual(
            self.rolling.state,
            original
        )

    def test_clear(self):

        self.rolling.update(self.history)

        self.rolling.clear()

        self.assertEqual(
            self.rolling.state.text,
            ""
        )

        self.assertEqual(
            self.rolling.state.summarized_messages,
            0
        )

if __name__ == "__main__":
    unittest.main()