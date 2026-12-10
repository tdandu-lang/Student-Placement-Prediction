# Student Placement Prediction System

An intermediate-level Python and Machine Learning project. It trains a
Random Forest classifier using student academic and skill-related features
and provides an interactive Streamlit application.

## Important dataset note

The included `student_placement.csv` is **synthetic demonstration data**.
It is generated from an illustrative formula, not collected placement
records. Metrics measured on it are not evidence of real-world performance.
For a meaningful study, replace it with properly anonymized, representative
historical placement data and evaluate on an appropriate held-out test set.
Do not use this demo to make real hiring or student-selection decisions.

## Features

- CGPA, aptitude, technical and communication scores
- Internship experience, project count and backlog count
- Random Forest classification
- Test-set accuracy, precision, recall, F1-score and confusion matrix
- Streamlit prediction dashboard
- Probability visualization and basic improvement suggestions
- Feature importance chart

## Requirements

- Python 3.10 or later
- pip

## Setup (Windows)

Open a terminal in this folder:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

For macOS/Linux, activate with:

```bash
source venv/bin/activate
```

## Run the project

Generate the demonstration dataset:

```bash
python generate_dataset.py
```

Train and evaluate the model:

```bash
python train_model.py
```

Start the web application:

```bash
streamlit run app.py
```

Open the local address shown in the terminal (usually
http://localhost:8501).

## Files

- `generate_dataset.py` — creates 500 synthetic student records
- `student_placement.csv` — generated demonstration dataset
- `train_model.py` — trains, evaluates and saves the model
- `placement_model.pkl` — saved trained model
- `app.py` — Streamlit user interface
- `requirements.txt` — Python dependencies

## Input columns

| Column | Description |
|---|---|
| cgpa | CGPA on a 0–10 scale |
| aptitude_score | Aptitude score, 0–100 |
| technical_score | Technical score, 0–100 |
| communication_score | Communication score, 0–100 |
| internship | 1 = Yes, 0 = No |
| projects | Number of projects |
| backlogs | Number of backlogs |
| placement_status | Target: 1 = Placed, 0 = Not placed |

## Resume description

**Student Placement Prediction System Using Machine Learning**

*Technologies: Python, Pandas, NumPy, Scikit-learn, Random Forest, Streamlit, Matplotlib*

- Developed a machine learning application to estimate student placement
  outcomes using academic and skill-related features.
- Trained and evaluated a Random Forest classifier using a train-test split.
- Built an interactive Streamlit dashboard showing model predictions,
  probability estimates and skill-development suggestions.

Only include measured performance claims after evaluating the model on
appropriate real or clearly described test data.
