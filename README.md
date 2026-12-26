# LumoraQ
Quantum Machine Learning for Satellite Image Classification using EuroSAT.

---

## Setup

### 1. Clone
```bash
git clone https://github.com/edwinjosf/LumoraQ.git
cd LumoraQ
```

### 2. Create environment
```bash
conda env create -f environment.yml
conda activate lumoraq
```

> **Windows users:** run these commands in Git Bash or Anaconda Prompt to ensure conda initialises properly.

### 3. Register Jupyter kernel
```bash
python -m ipykernel install --user --name lumoraq --display-name "LumoraQ"
```

### 4. Run
```bash
jupyter notebook notebooks/
```

> The EuroSAT dataset (~90MB) downloads automatically on first run.

---

## Results

Test accuracy on 10 classes, one fixed 70/15/15 split:

| Model                      | Accuracy | Runs |
|----------------------------|----------|------|
| BaselineCNN                | 83.95% | 1 |
| StrongCNN                  | 90.44% | 1 |
| HybridModel (4-qubit VQC)  | 62.19 ± 2.80% | 5 seeds |
| HybridModel (8-qubit VQC)  | 70.56 ± 6.38% | 5 seeds |

These replace the June 2026 numbers (93%, 63.04%, 78.35%), which were measured partly on images
the models or their backbone had been trained on. See [experiments/headline](experiments/headline/README.md) for what was wrong.

Matched quantum-classical comparisons, and two re-tests of published quantum gains, are in
[experiments/](experiments/README.md). The paper draft is in [paper/](paper/).

---

## Project Structure

```
LumoraQ/
├── src/            Core modules (dataset, models, training, utils)
├── notebooks/      The four headline models (run 01 to 05 in order)
├── experiments/    Matched comparisons and replication studies
├── paper/          Paper draft
├── tests/          Pipeline checks (pytest tests)
├── checkpoints/    Saved model weights (gitignored)
├── results/        Metrics and outputs
└── data/           EuroSAT dataset (gitignored, auto-downloads)
```

---

## Contributing
See [CONTRIBUTING.md](CONTRIBUTING.md)
