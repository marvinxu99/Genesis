
import unittest

from unittest.mock import patch

from genesis.tokenizer import TokenCounter


class TestTokenCounter(unittest.TestCase):

    def setUp(self):

        patcher = patch(
            "genesis.tokenizer.AutoTokenizer"
        )

        self.mock_auto_tokenizer = patcher.start()

        self.addCleanup(patcher.stop)

        self.mock_tokenizer = (
            self.mock_auto_tokenizer
            .from_pretrained.return_value
        )

        self.counter = TokenCounter()

    def test_local_loading(self):

        self.mock_auto_tokenizer.from_pretrained\
            .assert_called_once_with(
                "Qwen/Qwen3-1.7B",
                trust_remote_code=False,
                local_files_only=True
            )

    def test_encode(self):

        self.mock_tokenizer.encode.return_value = [
            101, 102, 103
        ]

        result = self.counter.encode("Hello Genesis")

        self.assertEqual(
            result,
            [101, 102, 103]
        )

    def test_count_text(self):

        self.mock_tokenizer.encode.return_value = [
            101, 102, 103
        ]

        result = self.counter.count_text(
            "Hello Genesis"
        )

        self.assertEqual(result, 3)

    def test_empty_text(self):

        self.mock_tokenizer.encode.return_value = []

        self.assertEqual(
            self.counter.count_text(""),
            0
        )

    def test_decode(self):

        self.mock_tokenizer.decode.return_value = (
            "Hello Genesis"
        )

        self.assertEqual(
            self.counter.decode([101, 102]),
            "Hello Genesis"
        )

    def test_format_messages(self):

        messages = [
            {
                "role": "user",
                "content": "Hello"
            }
        ]

        self.mock_tokenizer.apply_chat_template\
            .return_value = "Formatted conversation"

        result = self.counter.format_messages(
            messages
        )

        self.assertEqual(
            result,
            "Formatted conversation"
        )

        self.mock_tokenizer.apply_chat_template\
            .assert_called_once_with(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            )

    def test_count_messages(self):

        self.mock_tokenizer.apply_chat_template\
            .return_value = "Formatted conversation"

        self.mock_tokenizer.encode.return_value = [
            101, 102, 103, 104, 105
        ]

        messages = [
            {
                "role": "user",
                "content": "Hello"
            }
        ]

        self.assertEqual(
            self.counter.count_messages(messages),
            5
        )

    def test_vocabulary_size(self):

        self.mock_tokenizer.__len__.return_value = (
            1000
        )

        self.assertEqual(
            self.counter.vocabulary_size,
            1000
        )


if __name__ == "__main__":
    unittest.main()
