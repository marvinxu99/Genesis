'''
For deterministic testing, we will introduce a simplified fake tokenizer that treats each 
whitespace-separated word as one token and adds two formatting tokens per message.
'''

import unittest

from genesis.config import Settings

from genesis.context import (
    ContextManager,
    ContextOverflowError
)

class FakeTokenCounter:

    def count_messages(
        self,
        messages,
        thinking_enabled=False
    ):

        return sum(
            len(message["content"].split()) + 2
            for message in messages
        )

def make_message(role: str, content: str) -> dict:

    return {
        "role": role,
        "content": content
    }

class TestSlidingWindow(unittest.TestCase):

    def setUp(self):

        self.settings = Settings(
            context_window=100,
            max_output_tokens=20,
            context_safety_margin=10
        )

        # Available input budget = 70 tokens.
        self.manager = ContextManager(
            settings=self.settings,
            token_counter=FakeTokenCounter()
        )

        self.system = make_message(
            "system", "You are Genesis."
        )

        self.current = make_message(
            "user", "Continue our discussion."
        )

    def make_history(self, turns):

        messages = [self.system.copy()]

        for turn in range(1, turns + 1):

            messages.append(
                make_message(
                    "user",
                    f"Question {turn}"
                )
            )

            messages.append(
                make_message(
                    "assistant",
                    "word " * 20
                )
            )

        messages.append(self.current.copy())

        return messages

    def test_no_trimming_required(self):

        messages = self.make_history(1)

        selection = self.manager.select_messages(
            messages
        )

        self.assertEqual(selection.messages, messages)

        self.assertFalse(selection.was_trimmed)

        self.assertEqual(selection.dropped_turns, 0)

    def test_trim_oldest_turns(self):

        messages = self.make_history(4)

        selection = self.manager.select_messages(
            messages
        )

        self.assertTrue(selection.was_trimmed)

        self.assertEqual(
            selection.dropped_turns,
            2
        )

        self.assertTrue(
            selection.selected_usage.fits_budget
        )

    def test_preserve_system_message(self):

        messages = self.make_history(4)

        selection = self.manager.select_messages(
            messages
        )

        self.assertEqual(
            selection.messages[0],
            self.system
        )

    def test_preserve_current_user_message(self):

        messages = self.make_history(4)

        selection = self.manager.select_messages(
            messages
        )

        self.assertEqual(
            selection.messages[-1],
            self.current
        )

    def test_retain_chronological_order(self):

        messages = self.make_history(4)

        selection = self.manager.select_messages(
            messages
        )

        self.assertEqual(
            selection.messages[1]["content"],
            "Question 3"
        )

        self.assertEqual(
            selection.messages[3]["content"],
            "Question 4"
        )

    def test_original_history_unchanged(self):

        messages = self.make_history(4)

        original = [
            message.copy()
            for message in messages
        ]

        self.manager.select_messages(messages)

        self.assertEqual(messages, original)

    def test_selected_message_isolation(self):

        messages = self.make_history(1)

        selection = self.manager.select_messages(
            messages
        )

        selection.messages[0]["content"] = "Modified"

        self.assertEqual(
            messages[0]["content"],
            "You are Genesis."
        )

    def test_mandatory_context_overflow(self):

        messages = [
            self.system.copy(),
            make_message("user", "word " * 100)
        ]

        with self.assertRaises(ContextOverflowError):

            self.manager.select_messages(messages)

    def test_invalid_message_structure(self):

        messages = [
            self.system.copy(),
            make_message("assistant", "Orphan answer"),
            self.current.copy()
        ]

        with self.assertRaises(ValueError):

            self.manager.select_messages(messages)

    def test_no_history_fits(self):

        messages = [
            self.system.copy(),
            make_message("user", "Old question"),
            make_message("assistant", "word " * 100),
            self.current.copy()
        ]

        selection = self.manager.select_messages(
            messages
        )

        self.assertEqual(
            len(selection.messages),
            2
        )

        self.assertEqual(
            selection.dropped_turns,
            1
        )

    def test_exact_budget_boundary(self):

        messages = [
            self.system.copy(),
            make_message("user", "word " * 63)
        ]

        selection = self.manager.select_messages(
            messages
        )

        self.assertEqual(
            selection.selected_usage.input_tokens,
            70
        )

        self.assertTrue(
            selection.selected_usage.fits_budget
        )

        self.assertFalse(selection.was_trimmed)

    def test_saved_token_calculation(self):

        messages = self.make_history(4)

        selection = self.manager.select_messages(
            messages
        )

        self.assertEqual(
            selection.saved_tokens,
            52
        )

if __name__ == "__main__":
    unittest.main()