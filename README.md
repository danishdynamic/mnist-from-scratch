# MNIST from Scratch

A handwritten digit recogniser built from first principles, then served as a full-stack app. It goes from a tiny autograd engine to NumPy backpropagation to PyTorch, with a FastAPI backend and a React drawing canvas.

![ Dashboard ](.../../frontend/public/image.png)

## What’s inside

| Notebook | Topic |
|---|---|
| `01_micrograd` | Scalar autograd engine and a small MLP |
| `02_numpy_mlp` | Forward and backward pass, SGD, momentum and Adam |
| `03_gradient_check` | Verifying backpropagation numerically |
| `04_pytorch_mnist` | PyTorch classifier and hyperparameter experiments |

**Model:** MLP (784 → hidden → 10) with ReLU and cross-entropy loss.

## Tech stack

Python 3.12, uv, NumPy, PyTorch, scikit-learn, seaborn, FastAPI, React, Vite, Tailwind CSS

## Project structure

```
├── notebooks/        # learning notebooks
├── src/mnist_app/
│   ├── model.py      # network definition
│   ├── train.py      # training script
│   └── api.py        # FastAPI prediction service
├── models/           # trained weights (not committed)
├── frontend/         # React drawing app
└── pyproject.toml
```

## Getting started

You need [uv](https://docs.astral.sh/uv/) and [Node.js](https://nodejs.org/).

```bash
uv sync
uv run python -m mnist_app.train
```

The first run downloads MNIST and saves the weights to `models/mnist_mlp.pt`.

### Run the app

```bash
# terminal 1, project root
uv run python -m uvicorn mnist_app.api:app --reload

# terminal 2
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. API docs are at http://127.0.0.1:8000/docs.

## API

`POST /predict` takes an image file (`file`) of a dark digit on a light background.

```json
{ "digit": 3, "confidence": 1.00 }
```

## Results

| Metric | Value |
|---|---|
| Test accuracy | _add the number printed by `train.py`_ |

## Roadmap

- [ ] Tests for the model and API
- [ ] Experiment tracking with MLflow
- [ ] ONNX export
- [ ] Docker and CI