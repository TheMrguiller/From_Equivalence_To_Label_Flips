import pandas as pd
import json
import os

# CONFIGURE THESE PATHS (absolute paths)
CSV_PATH = "/home/TRI.LAN/111044/Documentos/Semantic_Consistency/data/processed/meaning_preservation_datasets.csv"
CACHE1_PATH = "/home/TRI.LAN/111044/Documentos/Semantic_Consistency/data/processed/meaning_preservation_datasets_cache1.jsonl"  # sentence1 transformations
CACHE2_PATH = "/home/TRI.LAN/111044/Documentos/Semantic_Consistency/data/processed/meaning_preservation_datasets_cache2.jsonl"  # sentence2 transformations
OUTPUT_PATH = "/home/TRI.LAN/111044/Documentos/Semantic_Consistency/data/processed/alignment_check_results.csv"


def load_cache(cache_path):
    cache = []
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                cache.append(json.loads(line))
            except Exception:
                cache.append(None)
    return cache


def main():
    df = pd.read_csv(CSV_PATH)
    cache1 = load_cache(CACHE1_PATH)
    cache2 = load_cache(CACHE2_PATH)
    results = []
    n = min(len(df), len(cache1), len(cache2))
    print(f"Checking {n} rows (CSV: {len(df)}, Cache1: {len(cache1)}, Cache2: {len(cache2)})")
    for idx in range(n):
        row = df.iloc[idx]
        sentence1 = row.get("sentence1", "")
        sentence2 = row.get("sentence2", "")
        transf1 = cache1[idx]
        transf2 = cache2[idx]
        print("\n--- Row", idx, "---")
        print("Sentence 1:", sentence1)
        print("Sentence 2:", sentence2)
        print("Sentence 1 Transformations:", json.dumps(transf1, ensure_ascii=False, indent=2))
        print("Sentence 2 Transformations:", json.dumps(transf2, ensure_ascii=False, indent=2))
        user_input = input("Is this alignment correct? (y/n/skip): ").strip().lower()
        results.append({
            "index": idx,
            "sentence1": sentence1,
            "sentence2": sentence2,
            "alignment_ok": user_input,
        })
        if user_input == "skip":
            continue
    pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)
    print(f"Results saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
