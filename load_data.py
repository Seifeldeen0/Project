"""
load_data.py
------------
Downloads the Customer Support FAQs dataset from Hugging Face
(https://huggingface.co/datasets/MakTek/Customer_support_faqs_dataset)
and saves a clean local CSV copy for the RAG AI Agent.
"""

import os
import pandas as pd
from datasets import load_dataset

DATASET_NAME = "MakTek/Customer_support_faqs_dataset"
DEFAULT_CSV_PATH = "customer_support_faqs.csv"


def load_or_download_dataset(csv_path: str = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Load the dataset from local CSV if present; otherwise download from Hugging Face."""
    if os.path.exists(csv_path):
        print(f"[Data] Loading cached dataset from '{csv_path}'...")
        df = pd.read_csv(csv_path)
    else:
        print(f"[Data] Downloading '{DATASET_NAME}' from Hugging Face...")
        dataset = load_dataset(DATASET_NAME, split="train")
        df = dataset.to_pandas()
        df = df.dropna(subset=["question", "answer"]).drop_duplicates().reset_index(drop=True)
        df.to_csv(csv_path, index=False, encoding="utf-8")
        print(f"[Data] Saved {len(df)} FAQ records to '{csv_path}'.")

    return df


if __name__ == "__main__":
    df = load_or_download_dataset()
    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("\nSample entries:")
    for i, row in df.head(3).iterrows():
        print(f"  {i + 1}. Q: {row['question']}")
        print(f"     A: {row['answer']}\n")