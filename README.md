# Comparing ML classifiers on bank marketing and dry bean data

Project page (video, charts and results): https://talha-0.github.io/ml-classifier-comparison/

Solo course project for my machine learning course at Hofstra University (CSC 272). I trained and tuned seven model types on two public datasets and compared them on a held-out test set.

The main lesson was about accuracy. On the bank data every model scored about 90%, but a model that always answers "no" scores 88%, because only about 12% of customers sign up. The models differed a lot in how many real sign-ups they found.

![Accuracy is almost the same, the share of sign-ups found is not](figures1/accuracy_vs_signups_found.png)

## Results

**Bank Marketing** (binary: will the customer sign up for a term deposit). 45,211 customers; test set of 9,043 with 1,058 sign-ups.

| Model | Test accuracy | Sign-ups found (recall) |
|---|---|---|
| Always "no" | 88.3% | 0% |
| Logistic regression | 90.1% | 34.9% |
| Random forest | 90.5% | 38.3% |
| Decision tree | 89.9% | 40.7% |
| Neural network (MLP) | 90.4% | 47.6% |

**Dry Bean** (7 classes, 13,611 beans). XGBoost did best with 92.8% test accuracy and 0.940 macro F1, ahead of the RBF SVM (0.936), KNN (0.931) and random forest (0.927).

Full numbers are in `results1/` and `results2/`. Tuning curves and confusion matrices are in `figures1/` and `figures2/`.

## Why it matters outside class

The same problem shows up wherever the thing you care about is rare, such as fraud detection or medical screening. If 1 in 500 transactions is fraud, a model that never flags anything is 99.8% accurate and catches nothing. So I compare models on recall, F1 and the confusion matrix, not accuracy alone.

## Data

Both datasets are from the UCI Machine Learning Repository and are included in `datasets/`.

- Bank Marketing: https://archive.ics.uci.edu/dataset/222/bank+marketing
- Dry Bean: https://archive.ics.uci.edu/dataset/602/dry+bean+dataset

## Running it

Create the environment from the project root:

```bash
conda env create -f env.yml
conda activate ml-env
```

Run the experiments from the project root, not from inside `src/`:

```bash
python src/experiments_dataset1.py   # Bank Marketing
python src/experiments_dataset2.py   # Dry Bean
python src/metric_comparison.py      # accuracy vs F1 plots, after the two runs above
```
