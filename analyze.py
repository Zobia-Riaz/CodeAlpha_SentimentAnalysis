"""Run analysis from the command line and save a results CSV."""
import argparse
from pathlib import Path
import pandas as pd
from src.analyzer import analyze_dataframe

parser = argparse.ArgumentParser(description="Analyze sentiment in a CSV file.")
parser.add_argument("--input", default="data/sample_reviews.csv", help="Input CSV containing text and source columns.")
parser.add_argument("--output", default="outputs/analyzed_results.csv", help="Path for analyzed CSV output.")
args = parser.parse_args()

df = pd.read_csv(args.input)
results = analyze_dataframe(df)
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
results.to_csv(args.output, index=False)
print(results["sentiment"].value_counts())
print(f"Saved {len(results)} analyzed records to {args.output}")
