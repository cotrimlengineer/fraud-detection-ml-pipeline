"""Train script: simulate data, balance, train and save model."""
import argparse
from pathlib import Path
import logging
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import pandas as pd
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt 
from src.data import simulate_transactions, balance_via_upsample
from src.model import FraudModel
from src.visualize import plot_all



def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--fraud-ratio", type=float, default=0.05)
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="models/fraud_pipeline.joblib")
    parser.add_argument("--loglevel", default="INFO")
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.loglevel.upper(), logging.INFO))
    logger = logging.getLogger("train")

    logger.info("Simulating data")
    df = simulate_transactions(n_samples=args.samples, fraud_ratio=args.fraud_ratio, seed=args.seed)

    logger.info("Balancing dataset via upsample")
    df_bal = balance_via_upsample(df, target_col="Fraud", seed=args.seed)

    X = df_bal.drop(columns=["Fraud"])
    y = df_bal["Fraud"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, random_state=args.seed)

    logger.info("Training model")
    model = FraudModel()
    model.fit(X_train, y_train)

    logger.info("Evaluating model")
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)

    report = classification_report(y_test, preds, digits=4)
    try:
        roc = roc_auc_score(y_test, probs)
    except Exception:
        roc = float("nan")

    logger.info("Classification report:\n%s", report)
    logger.info("ROC-AUC: %.4f", roc)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    logger.info("Model saved to %s", args.output)
    plot_all(df, df_bal, y_test, probs, roc)


if __name__ == "__main__":
    main()
    
