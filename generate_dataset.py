import pandas as pd
import numpy as np

def generate_dataset(n=500, output_file="student_placement.csv"):
    """Generate illustrative synthetic student placement data."""
    rng = np.random.default_rng(42)

    data = pd.DataFrame({
        "cgpa": np.round(rng.uniform(5, 10, n), 2),
        "aptitude_score": rng.integers(30, 101, n),
        "technical_score": rng.integers(30, 101, n),
        "communication_score": rng.integers(30, 101, n),
        "internship": rng.integers(0, 2, n),
        "projects": rng.integers(0, 6, n),
        "backlogs": rng.integers(0, 5, n),
    })

    score = (
        (data["cgpa"] - 5) * 1.2
        + data["aptitude_score"] * 0.025
        + data["technical_score"] * 0.035
        + data["communication_score"] * 0.02
        + data["internship"] * 0.8
        + data["projects"] * 0.15
        - data["backlogs"] * 0.4
    )
    probability = 1 / (1 + np.exp(-(score - 8.0)))
    data["placement_status"] = (
        rng.random(n) < probability
    ).astype(int)

    data.to_csv(output_file, index=False)
    print(f"Saved {n} synthetic records to {output_file}")
    print(data["placement_status"].value_counts().rename(
        index={0: "Not placed", 1: "Placed"}
    ))
    return data

if __name__ == "__main__":
    generate_dataset()
