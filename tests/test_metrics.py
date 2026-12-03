
import csv
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from genesis.config import Settings
from genesis.inference import InferenceResult

from genesis.metrics import (
    seconds,
    tokens_per_second,
    calculate_metrics,
    save_metrics
)


class TestMetrics(unittest.TestCase):

    def setUp(self):

        self.settings = Settings()

        response = SimpleNamespace(
            model="qwen3:1.7b",
            prompt_eval_count=100,
            eval_count=120,
            total_duration=10_000_000_000,
            load_duration=1_000_000_000,
            prompt_eval_duration=1_000_000_000,
            eval_duration=8_000_000_000,
            done_reason="stop"
        )

        self.result = InferenceResult(
            answer="Artificial intelligence enables learning.",
            response=response,
            elapsed_time=10.2,
            first_content_time=2.1
        )

    def test_seconds_conversion(self):

        self.assertEqual(
            seconds(1_000_000_000),
            1.0
        )

    def test_missing_duration(self):

        self.assertIsNone(seconds(None))

    def test_generation_speed(self):

        self.assertEqual(
            tokens_per_second(
                120,
                8_000_000_000
            ),
            15.0
        )

    def test_zero_duration(self):

        self.assertIsNone(
            tokens_per_second(120, 0)
        )

    def test_calculate_metrics(self):

        metrics = calculate_metrics(
            result=self.result,
            settings=self.settings,
            message_count=3
        )

        self.assertEqual(metrics.word_count, 4)
        self.assertEqual(metrics.input_tokens, 100)
        self.assertEqual(metrics.output_tokens, 120)
        self.assertEqual(metrics.generation_speed, 15.0)
        self.assertEqual(metrics.prompt_speed, 100.0)
        self.assertEqual(metrics.completion_reason, "stop")

        self.assertAlmostEqual(
            metrics.context_utilization,
            220 / 8192 * 100
        )

    def test_save_metrics(self):

        metrics = calculate_metrics(
            result=self.result,
            settings=self.settings,
            message_count=3
        )

        with TemporaryDirectory() as directory:

            filepath = Path(directory) / "benchmarks.csv"

            save_metrics(metrics, filepath)
            save_metrics(metrics, filepath)

            with filepath.open(
                encoding="utf-8",
                newline=""
            ) as file:

                records = list(csv.DictReader(file))

            self.assertEqual(len(records), 2)

            self.assertEqual(
                records[0]["model"],
                "qwen3:1.7b"
            )

            self.assertEqual(
                records[0]["generation_speed"],
                "15.0"
            )

            self.assertNotIn(
                "answer",
                records[0]
            )


if __name__ == "__main__":
    unittest.main()
