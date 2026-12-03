
import unittest

from genesis.config import Settings


class TestSettings(unittest.TestCase):

    def test_default_settings(self):

        settings = Settings()

        self.assertEqual(
            settings.model_name,
            "qwen3:1.7b"
        )

        self.assertEqual(
            settings.context_window,
            8192
        )

        self.assertFalse(
            settings.thinking_enabled
        )

    def test_empty_model_name(self):

        with self.assertRaises(ValueError):

            Settings(model_name="")

    def test_invalid_context_window(self):

        with self.assertRaises(ValueError):

            Settings(context_window=-100)

    def test_invalid_temperature(self):

        with self.assertRaises(ValueError):

            Settings(temperature=3.0)

    def test_invalid_top_p(self):

        with self.assertRaises(ValueError):

            Settings(top_p=1.5)

    def test_invalid_output_limit(self):

        with self.assertRaises(ValueError):

            Settings(
                context_window=4096,
                max_output_tokens=8192
            )

    def test_valid_custom_settings(self):

        settings = Settings(
            temperature=0.3,
            context_window=4096,
            max_output_tokens=1024
        )

        self.assertEqual(settings.temperature, 0.3)
        self.assertEqual(settings.context_window, 4096)
        self.assertEqual(settings.max_output_tokens, 1024)


if __name__ == "__main__":
    unittest.main()
