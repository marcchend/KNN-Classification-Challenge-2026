# AI Classification Challenge 2026: k-NN from scratch

A Kaggle competition run as an ESILV course project: predict one of **4 classes** from **7 numerical features**, using a k-nearest neighbours classifier written with NumPy, without scikit-learn.

Team of two: **Marc Chen** and **Ye Lucas**.

## Result

**Kaggle score: 0.98731**, with standardised features and the Manhattan distance (k = 1, 3 and 5 all reach it).

| Data | Rows |
|---|---|
| Training set | 1,012 |
| Test set | 4,000 |

There are no missing values.

## Method

1. **Standardisation** of each feature (zero mean, unit variance), using the training statistics.
2. **Distance metric:** Euclidean, Manhattan and Minkowski (p = 3) compared.
3. **Choice of k:** 5-fold cross-validation for k = 1 to 10.
4. **Improvements tested:** inverse-distance weighting and outlier correction.

## Experiments

Distance metric (k = 5):

| Distance | Kaggle score |
|---|---|
| **Manhattan** | **0.98731** |
| Euclidean | 0.97658 |
| Minkowski (p = 3) | 0.97365 |

Cross-validation accuracy (Manhattan distance):

| k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Accuracy | **0.9881** | 0.9852 | 0.9871 | 0.9842 | 0.9792 | 0.9802 | 0.9773 | 0.9772 | 0.9763 | 0.9703 |

Other findings:

- **k = 9** drops to 0.98536 on Kaggle.
- **Inverse-distance weighting** (k = 3) does not change the score.
- **Outlier correction:** 12 training points far from their class centre were replaced by that centre, with no change in score.

## Repository

| Path | Content |
|---|---|
| `code.ipynb` | Final notebook |
| `knn_cc_2026.csv` | Predictions for the test set |
| `train.csv`, `test.csv`, `sample_submission.csv` | Competition data |
| `Rapport.pdf` | Report (in French) |
| `IA-ClassificationChallenge2026.pdf` | Assignment (in French) |
| `Archives/` | Earlier attempts and submissions |

## Run it

```bash
pip install numpy pandas jupyter
jupyter notebook code.ipynb
```

Running all cells writes the predictions to `knn_cc_2026.csv`.
