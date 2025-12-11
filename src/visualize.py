import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve
import pandas as pd
import numpy as np


def plot_all(df: pd.DataFrame, df_bal: pd.DataFrame, y_test, y_prob, roc):
    """
    Show basic visualizations:
      - Histogram of Transaction Amount
      - Correlation Heatmap
      - ROC Curve
    """

    # 1) Histogram
    plt.figure(figsize=(8, 5))
    sns.histplot(df["TransactionAmount"], bins=40, kde=True, color="purple")
    plt.title("Distribution of Transaction Amounts")
    plt.xlabel("Amount")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

    # 2) Heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(df_bal.corr(), annot=True, cmap="Purples")
    plt.title("Correlation Matrix (Balanced Dataset)")
    plt.tight_layout()
    plt.show()

    # 3) ROC
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc:.3f})", linewidth=2)
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Fraud Detection")
    plt.legend()
    plt.tight_layout()
    plt.show()