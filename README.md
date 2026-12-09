# <Project name>

## Problem
Who has this problem and what the project does about it, in two or three sentences.

## Design
How it works: the main components and how data flows between them.

## Trade-offs
At least two decisions you made, the alternatives, and why you chose as you did.
These become your interview stories, so write down the numbers behind each one.

## Results
Eval scores, latency and cost per request. Before-and-after tables for every improvement.

## How to run
```bash
uv sync --extra dev          # add --extra p0 / p1 / p2 / p4 for the current project
cp .env.example .env         # then fill in your key and model
uv run pytest
uv run uvicorn app.main:app --reload --app-dir src
```

## Known limitations
What does not work yet, and what you would do next.

### Baseline Model – TF-IDF + Logistic Regression

**Model architecture**
- Text vectorization: TF-IDF
- Lowercase: True
- Stop words: English
- N-gram range: (1, 2)
- Maximum features: 50,000
- Classifier: Logistic Regression
- Maximum iterations: 1,000
- Random state: 42

**Dataset**
- Training records: 17,059
- Validation records: 3,656
- Test records: 3,656
- Number of categories: 11
- Normalized-text overlap across splits: 0

**Evaluation Results**

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 99.48% | 99.64% |
| Macro F1 | 99.48% | 99.64% |

**Observations**
- Strong classification performance across all 11 categories.
- Perfect F1 for CANCEL, CONTACT and FEEDBACK on the test set.
- SUBSCRIPTION has the lowest recall at 97.32%.
- No normalized-text overlap between training, validation and test datasets.

**Saved model:** `models/baseline.joblib`
