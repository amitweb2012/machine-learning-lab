"""Build the average-mark feature and rule-based performance target."""
import pandas as pd

MARK_COLUMNS = ["math", "science", "english"]

def add_performance_target(df):
    result = df.copy()
    result["average_marks"] = result[MARK_COLUMNS].mean(axis=1)
    result["performance"] = pd.cut(
        result["average_marks"],
        bins=[float("-inf"), 70, 80, 90, float("inf")],
        labels=["Needs Improvement", "Average", "Good", "Excellent"],
        right=False,
    )
    return result
