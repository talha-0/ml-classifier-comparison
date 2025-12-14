# CSC-272-capstone

# Machine Learning Experiments — Bank Marketing & Dry Bean

This project runs hyperparameter experiments on two datasets:

- **Bank Marketing (binary classification)**
- **Dry Bean (multiclass classification)**

It generates:
- evaluation results (`results1/`, `results2/`)
- hyperparameter curves (`figures1/`, `figures2/`)
- confusion matrices (`figures1/`, `figures2/`)
- metric trade-off plots (`figures1/`, `figures2/`)

---

## 1. Create Conda Environment

Make sure you are in the **project root directory**, where `env.yml` is located.

```bash
conda env create -f env.yml
```

Activate the environment:
```bash
conda activate ml-env
```

## 2. Running the Experiments

All code is designed to be run from the project root, not inside src/.

Bank Marketing (Dataset 1)
```python
python src/experiment_bank.py
```

Dry Bean Dataset (Dataset 2)
```python
python src/experiment_drybean.py
```

## 3. Generating Additional Figures

Once the main experiments have been run, you can reuse the output CSVs to generate:

accuracy vs F1 trade-off plots

Run:

```python 
python src/metric_comparison.py
```


