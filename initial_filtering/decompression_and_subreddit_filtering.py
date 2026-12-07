import csv
import os
import sys
import time
import subprocess

import orjson

INPUT_DIR = r"C:\Users\User\Downloads\reddit"
OUTPUT_DIR = r"C:\reddit-parsing-results"

TARGET_SUBREDDITS = {
    "ukraine",
    "europe",
    "worldnews",
}

FIELDNAMES = [
    "id",
    "link_id",
    "author",
    "subreddit",
    "body",
    "created_utc",
    "permalink",
    "url"
]

def get_value(obj, key, default=None):
    value = obj.get(key, default)
    if value is None:
        return None
    return value

def normalize_string(value):
    if value is None:
        return None

    if isinstance(value, str):
        return value

    return str(value)

def process_file(input_path, output_path):
    filename = os.path.basename(input_path)

    print()
    print("=" * 70)
    print(f"Processing: {filename}")
    print(f"Input:     {input_path}")
    print(f"Output:    {output_path}")
    print("=" * 70)

    start_time = time.time()

    processed = 0
    matched = 0

    process = subprocess.Popen(
        ["zstd", "-dc", "--long=31", input_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=1024 * 1024,
    )

    try:
        with open(
            output_path,
            "w",
            encoding="utf-8",
            newline="",
            buffering=1024 * 1024,
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=FIELDNAMES,
                extrasaction="ignore",
            )

            writer.writeheader()

            for line in process.stdout:
                processed += 1

                try:
                    obj = orjson.loads(line)
                except orjson.JSONDecodeError:
                    continue

                subreddit = obj.get("subreddit")

                if not subreddit:
                    continue

                subreddit_lower = subreddit.lower()

                if subreddit_lower not in TARGET_SUBREDDITS:
                    continue

                record = {
                    "id": get_value(obj, "id"),
                    "link_id": get_value(obj, "link_id"),
                    "author": get_value(obj, "author"),
                    "subreddit": subreddit,
                    "body" : get_value(obj, "body"),
                    "created_utc": get_value(obj, "created_utc"),
                    "permalink": get_value(obj, "permalink"),
                    "url": get_value(obj, "url")
                }

                writer.writerow(record)
                matched += 1

                if processed % 1_000_000 == 0:
                    elapsed = time.time() - start_time

                    print(
                        f"Processed: {processed:,} | "
                        f"Matched: {matched:,} | "
                        f"Time: {elapsed / 60:.1f} min"
                    )

    finally:
        process.stdout.close()

        return_code = process.wait()

        stderr = process.stderr.read()
        process.stderr.close()

        if return_code != 0:
            print("zstd failed:")
            print(stderr.decode(errors="replace"))

            raise RuntimeError(
                f"zstd exited with code {return_code}"
            )

    elapsed = time.time() - start_time

    print()
    print(f"Finished:  {filename}")
    print(f"Processed: {processed:,}")
    print(f"Matched:   {matched:,}")
    print(f"Time:      {elapsed / 60:.2f} minutes")

    if elapsed > 0:
        print(
            f"Throughput: "
            f"{os.path.getsize(input_path) / elapsed / 1024 / 1024:.2f} MB/s"
        )

    print(
        f"Output size: "
        f"{os.path.getsize(output_path) / 1024 / 1024:.2f} MB"
    )

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    files = [
        f
        for f in os.listdir(INPUT_DIR)
        if f.lower().endswith(".zst")
    ]

    files.sort()

    if not files:
        print(f"No .zst files found in {INPUT_DIR}")
        sys.exit(1)

    print(f"Found {len(files)} archive(s).")

    for filename in files:

        input_path = os.path.join(INPUT_DIR, filename)

        output_filename = filename.replace(
            ".zst",
            ".csv"
        )

        output_path = os.path.join(
            OUTPUT_DIR,
            output_filename
        )

        if os.path.exists(output_path):
            print()
            print(f"Skipping {filename} — output already exists:")
            print(f"  {output_path}")
            continue

        process_file(
            input_path,
            output_path
        )

if __name__ == "__main__":
    main()