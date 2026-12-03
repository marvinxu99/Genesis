
import csv

from collections import defaultdict
from statistics import mean

from genesis.metrics import BENCHMARK_FILE


def main() -> None:

    if not BENCHMARK_FILE.exists():

        print("No benchmark data found.")
        return

    groups = defaultdict(list)

    with BENCHMARK_FILE.open(
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            key = (
                row["model"],
                row["temperature"],
                row["top_p"],
                row["thinking_enabled"],
                row["context_window"],
                row["max_output_tokens"]
            )

            groups[key].append(row)

    print("Genesis Benchmark Analysis")
    print("=" * 60)

    for key, records in groups.items():

        model, temp, top_p, thinking, ctx, limit = key

        print(f"\nModel: {model}")
        print(f"Temperature: {temp}")
        print(f"Top-p: {top_p}")
        print(f"Thinking: {thinking}")
        print(f"Context window: {ctx}")
        print(f"Output limit: {limit}")
        print(f"Total runs: {len(records)}")

        for field, label in [
            ("elapsed_time", "Average latency (s)"),
            ("ttft", "Average TTFT (s)"),
            ("generation_speed", "Average tokens/s"),
            ("word_count", "Average word count")
        ]:

            values = [
                float(row[field])
                for row in records
                if row.get(field) not in ("", None)
            ]

            if values:
                print(f"{label}: {mean(values):.2f}")

        print("-" * 60)


if __name__ == "__main__":

    main()
