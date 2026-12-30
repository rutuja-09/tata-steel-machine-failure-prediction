# Machine Failure Prediction

This project explores machine sensor data and compares three models that label a machine record as "failure" or "no failure". It is a machine learning capstone project set around a Tata Steel maintenance scenario.

**Built with:** Python, Pandas, Scikit-learn, Matplotlib, Seaborn, SciPy and Joblib

## Data

`train.csv` has 136,429 records. Only 2,148 of them (1.6%) are failures. `test.csv` has 90,954 records without the answer, so it cannot be used to score the models.

| Columns | Meaning |
|---|---|
| Type | Product quality: L, M or H |
| Air and process temperature, rotational speed, torque, tool wear | Machine readings |
| TWF, HDF, PWF, OSF, RNF | Type of failure: tool wear, heat, power, overstrain or random |
| Machine failure | What the models predict |

The columns match the public [AI4I 2020 dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), which is artificial. The source of this larger version was not recorded, and nothing here shows that it came from Tata Steel machines.

## What the notebook does

1. Checks missing values, duplicates and outliers
2. Explores the data with 15 charts
3. Runs three statistical tests
4. Encodes the product type, scales the readings and keeps 20% of the data for testing
5. Trains and tunes Random Forest, Decision Tree and Logistic Regression models
6. Saves and reloads the first Random Forest with Joblib

## Findings from the data

- Failed machines have higher torque on average.
- Failure rates differ between product types.
- Air and process temperature rise together (correlation 0.86).

These are links in the data. They do not prove what causes a failure.

## Results

Scores on the 27,286 records kept for testing:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random Forest | 99.61% | 95.76% | 78.84% | 86.48% |
| Random Forest, tuned | 99.63% | 97.13% | 78.60% | 86.89% |
| Decision Tree | 99.25% | 74.24% | 79.77% | 76.91% |
| Decision Tree, tuned | 99.58% | 93.17% | 79.30% | 85.68% |
| Logistic Regression | 99.64% | 98.25% | 78.37% | 87.19% |
| Logistic Regression, tuned | 99.63% | 97.97% | 78.37% | 87.08% |

Precision is the share of failure warnings that were right. Recall is the share of real failures that were found. F1 combines the two.

The notebook chose Random Forest as its final model. Logistic Regression scored slightly higher on accuracy, precision and F1, but the difference is small.

## Important limit

**These scores do not show that failures can be predicted in advance.** The models were given the failure-type columns, which are only known once a failure has happened. Accuracy is also misleading here: always answering "no failure" is right 98.4% of the time.

`compare_without_failure_flags.py` repeats the test without those columns:

| Method | Precision | Recall | F1 |
|---|---|---|---|
| Simple rule: is TWF, HDF, PWF or OSF set? | 98.54% | 78.60% | 87.45% |
| Random Forest with all columns | 95.76% | 78.84% | 86.48% |
| Random Forest with product type and readings only | 60.47% | 30.23% | 40.31% |

Predicting failures from the readings alone is much harder. That is the version to improve next, for example by handling the rare failures better and choosing a suitable warning threshold.

## Run it

```bash
pip install pandas scikit-learn matplotlib seaborn scipy joblib xgboost lightgbm imbalanced-learn notebook
jupyter notebook
```

Open the notebook and run the cells in order. To repeat only the comparison above:

```bash
python compare_without_failure_flags.py
```

## Author

**Rutuja Waghmare**
