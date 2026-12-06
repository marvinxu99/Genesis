
import unittest

from unittest.mock import Mock

from genesis.config import Settings

from genesis.context import (
    ContextBudget,
    ContextUsage,
    ContextManager,
    ContextOverflowError
)


class TestContextBudget(unittest.TestCase):

    def test_default_input_budget(self):

        budget = ContextBudget(
            context_window=8192,
            reserved_output_tokens=2048,
            safety_margin=128
        )

        self.assertEqual(
            budget.input_budget,
            6016
        )

    def test_from_settings(self):

        budget = ContextBudget.from_settings(
            Settings()
        )

        self.assertEqual(
            budget.input_budget,
            6016
        )

    def test_invalid_context_window(self):

        with self.assertRaises(ValueError):

            ContextBudget(
                context_window=0,
                reserved_output_tokens=2048
            )

    def test_invalid_output_reservation(self):

        with self.assertRaises(ValueError):

            ContextBudget(
                context_window=8192,
                reserved_output_tokens=0
            )

    def test_negative_safety_margin(self):

        with self.assertRaises(ValueError):

            ContextBudget(
                context_window=8192,
                reserved_output_tokens=2048,
                safety_margin=-128
            )

    def test_no_input_capacity(self):

        with self.assertRaises(ValueError):

            ContextBudget(
                context_window=4096,
                reserved_output_tokens=4096
            )


class TestContextUsage(unittest.TestCase):

    def setUp(self):

        self.budget = ContextBudget(
            context_window=8192,
            reserved_output_tokens=2048
        )

    def test_remaining_tokens(self):

        usage = ContextUsage(
            budget=self.budget,
            input_tokens=4500,
            message_count=21
        )

        self.assertEqual(
            usage.remaining_tokens,
            1516
        )

    def test_utilization(self):

        usage = ContextUsage(
            budget=self.budget,
            input_tokens=3008,
            message_count=11
        )

        self.assertAlmostEqual(
            usage.utilization,
            50.0
        )

    def test_exact_budget_boundary(self):

        usage = ContextUsage(
            budget=self.budget,
            input_tokens=6016,
            message_count=21
        )

        self.assertTrue(
            usage.fits_budget
        )

        self.assertEqual(
            usage.remaining_tokens,
            0
        )

    def test_one_token_over_budget(self):

        usage = ContextUsage(
            budget=self.budget,
            input_tokens=6017,
            message_count=21
        )

        self.assertFalse(
            usage.fits_budget
        )

        self.assertEqual(
            usage.overflow_tokens,
            1
        )


class TestContextManager(unittest.TestCase):

    def setUp(self):

        self.settings = Settings()

        self.counter = Mock()

        self.manager = ContextManager(
            settings=self.settings,
            token_counter=self.counter
        )

        self.messages = [
            {
                "role": "system",
                "content": "You are Genesis."
            },
            {
                "role": "user",
                "content": "What is AI?"
            }
        ]

    def test_inspect(self):

        self.counter.count_messages.return_value = 100

        usage = self.manager.inspect(
            self.messages
        )

        self.assertEqual(
            usage.input_tokens,
            100
        )

        self.assertEqual(
            usage.message_count,
            2
        )

        self.counter.count_messages\
            .assert_called_once_with(
                self.messages,
                thinking_enabled=False
            )

    def test_validate_success(self):

        self.counter.count_messages.return_value = 5000

        usage = self.manager.validate(
            self.messages
        )

        self.assertTrue(
            usage.fits_budget
        )

    def test_validate_overflow(self):

        self.counter.count_messages.return_value = 7000

        with self.assertRaises(ContextOverflowError):

            self.manager.validate(
                self.messages
            )

    def test_thinking_configuration(self):

        manager = ContextManager(
            settings=Settings(
                thinking_enabled=True
            ),
            token_counter=self.counter
        )

        self.counter.count_messages.return_value = 100

        manager.inspect(self.messages)

        self.counter.count_messages\
            .assert_called_once_with(
                self.messages,
                thinking_enabled=True
            )


if __name__ == "__main__":
    unittest.main()
