"""Simple inference runner that loads a saved model and scores transactions from JSON/CSV."""
import argparse
from pathlib import Path
import json
import pandas as pd

from src.model import FraudModel


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/fraud_pipeline.joblib")
    parser.add_argument("--input-file", type=str, required=True, help="JSON or CSV file with transactions")
    parser.add_argument("--output-file", type=str, default=None, help="Optional output path for scored data")
    return parser.parse_args()


def main():
    args = parse_args()
    model = FraudModel.load(args.model)

    input_path = Path(args.input_file)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if input_path.suffix.lower() == ".json":
        df = pd.read_json(input_path)
    else:
        df = pd.read_csv(input_path)

    scores = model.predict_proba(df)
    out = df.copy()
    out["fraud_score"] = scores

    if args.output_file:
        out.to_csv(args.output_file, index=False)
        print(f"Scored data saved to {args.output_file}")
    else:
        # print a small sample for quick check
        print(out.head().to_dict(orient="records"))


if __name__ == "__main__":
    main()

