# Project 3: Fashion-MNIST Image Classification — PyTorch + MLflow

A beginner-friendly deep learning project with an interactive Streamlit dashboard.

## Project description

We develop a PyTorch neural network to classify clothing images from the Fashion-MNIST dataset. Two model configurations are compared, and the better one is chosen based on validation accuracy. The selected model is then evaluated on a separate test set, while MLflow is used to track experiment parameters, training metrics, and model weight artifacts.

## Features

- Fashion-MNIST dataset download through TorchVision
- Interactive Streamlit dashboard
- Simple feedforward neural network built with PyTorch
- Two hyperparameter experiments (hidden-layer size and learning rate)
- Training loss, validation loss, and validation accuracy tracking
- Best-model selection using validation accuracy
- Final evaluation on separate test data
- MLflow tracking for parameters, metrics, and model weight artifacts
- Interactive prediction on test images

## Project structure

    fashion-mnist-pytorch-mlflow/
    ├── app.py
    ├── requirements.txt
    ├── README.md
    ├── .gitignore
    ├── .streamlit/
    │   └── config.toml
    ├── data/       (downloaded automatically; not committed)
    ├── models/     (saved model weights; not committed)
    └── mlruns/     (local MLflow runs; not committed)

## Run locally on Windows

Open the project folder in VS Code. In its terminal, run:

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    streamlit run app.py

The Fashion-MNIST dataset downloads automatically on the first launch. An internet connection is required for the initial download.

## View MLflow experiments

After running the experiments in the app, open a second terminal in the project folder, activate the same virtual environment, and run:

    mlflow ui --backend-store-uri ./mlruns

Then open http://127.0.0.1:5000 in your browser.

MLflow stores parameters, metrics, run information, and model weight files in the local mlruns directory.

## How the neural network works

1. Each image is 28 × 28 grayscale pixels.
2. Flatten converts the image into 784 input values.
3. A linear layer learns useful patterns.
4. ReLU adds non-linearity.
5. Dropout helps reduce overfitting.
6. The output layer produces scores for 10 clothing categories.
7. Cross-entropy measures classification error.
8. Adam updates the model weights.

## Experiments

The app compares two configurations using the same training/validation split:

| Experiment | Hidden units | Learning rate |
|---|---:|---:|
| 1 | 128 | 0.001 |
| 2 | 256 | 0.0005 |

The configuration with the highest validation accuracy is selected. The separate test dataset is used only for final evaluation.

## Dataset

Fashion-MNIST is available through TorchVision:
https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html

## MLflow documentation

https://mlflow.org/docs/latest/ml/tracking/

## Deployment note

The app uses a local MLflow tracking directory. On Streamlit Community Cloud, local tracking files may not persist across app restarts or rebuilds. For durable experiment history, configure a remote MLflow tracking server and artifact store. The local tracking setup is intended for learning and project demonstration.
