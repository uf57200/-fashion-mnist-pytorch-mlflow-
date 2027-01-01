from pathlib import Path
import random

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import streamlit as st
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

# 1. Project settings
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MLFLOW_DIR = BASE_DIR / "mlruns"
MODEL_DIR = BASE_DIR / "models"
for folder in (DATA_DIR, MLFLOW_DIR, MODEL_DIR):
    folder.mkdir(exist_ok=True)

MLFLOW_DB = MLFLOW_DIR / "mlflow.db"
mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
mlflow.set_experiment("Fashion-MNIST-Experiments")
st.set_page_config(page_title="Fashion AI Lab", page_icon="👕", layout="wide")

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
random.seed(42)
np.random.seed(42)


# 2. Load Fashion-MNIST
@st.cache_resource
def load_datasets():
    transform = transforms.ToTensor()
    train_data = datasets.FashionMNIST(
        root=str(DATA_DIR), train=True, download=True, transform=transform
    )
    test_data = datasets.FashionMNIST(
        root=str(DATA_DIR), train=False, download=True, transform=transform
    )
    return train_data, test_data


# 3. Define a simple neural network
class FashionClassifier(nn.Module):
    def __init__(self, hidden_units=128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),                    # 28 x 28 pixels become 784 values
            nn.Linear(784, hidden_units),    # Hidden layer
            nn.ReLU(),                       # Activation function
            nn.Dropout(0.2),                  # Helps reduce overfitting
            nn.Linear(hidden_units, 10),      # 10 clothing categories
        )

    def forward(self, images):
        return self.layers(images)


# 4. Evaluate model accuracy and loss
def evaluate_model(model, data_loader):
    model.eval()
    loss_function = nn.CrossEntropyLoss()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = loss_function(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


# 5. Train one experiment and track it with MLflow
def train_experiment(train_loader, validation_loader, config, epochs, batch_size, run_number, update_progress):
    model = FashionClassifier(config["hidden_units"]).to(DEVICE)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    history = []

    with mlflow.start_run(run_name=f"Experiment-{run_number}") as run:
        mlflow.log_params({
            "model": "Feedforward Neural Network",
            "hidden_units": config["hidden_units"],
            "learning_rate": config["learning_rate"],
            "epochs": epochs,
            "batch_size": batch_size,
            "device": str(DEVICE),
            "random_seed": 42,
        })

        for epoch in range(epochs):
            model.train()
            total_train_loss, total_seen = 0.0, 0

            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                predictions = model(images)
                loss = loss_function(predictions, labels)
                loss.backward()
                optimizer.step()
                total_train_loss += loss.item() * labels.size(0)
                total_seen += labels.size(0)

            train_loss = total_train_loss / total_seen
            validation_loss, validation_accuracy = evaluate_model(model, validation_loader)
            history.append({
                "epoch": epoch + 1,
                "training_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
            })
            mlflow.log_metrics({
                "training_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
            }, step=epoch + 1)
            update_progress(epoch + 1)

        # Save model weights as an MLflow artifact.
        model_path = MODEL_DIR / f"experiment_{run_number}_weights.pth"
        torch.save(model.cpu().state_dict(), model_path)
        mlflow.log_artifact(str(model_path), artifact_path="model-weights")
        model.to(DEVICE)

        return model, history, run.info.run_id


# 6. Compare two configurations and test the best model
def run_all_experiments(sample_count, epochs, batch_size, status, progress_bar):
    train_data, test_data = load_datasets()
    generator = torch.Generator().manual_seed(42)
    chosen_indices = torch.randperm(len(train_data), generator=generator)[:sample_count].tolist()
    selected_data = Subset(train_data, chosen_indices)

    validation_count = int(len(selected_data) * 0.2)
    training_count = len(selected_data) - validation_count
    train_part, validation_part = random_split(
        selected_data,
        [training_count, validation_count],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_part, batch_size=batch_size, shuffle=True, num_workers=0)
    validation_loader = DataLoader(validation_part, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=256, shuffle=False, num_workers=0)

    configurations = [
        {"hidden_units": 128, "learning_rate": 0.001},
        {"hidden_units": 256, "learning_rate": 0.0005},
    ]
    results = []
    best_model, best_config, best_accuracy, best_run_id = None, None, -1.0, None
    total_steps = len(configurations) * epochs

    for run_number, config in enumerate(configurations, start=1):
        status.write(
            f"Experiment {run_number}/2 — {config['hidden_units']} hidden units, "
            f"learning rate {config['learning_rate']}"
        )

        def update_progress(epoch):
            progress_bar.progress(((run_number - 1) * epochs + epoch) / total_steps)

        model, history, run_id = train_experiment(
            train_loader, validation_loader, config, epochs, batch_size,
            run_number, update_progress
        )
        validation_accuracy = history[-1]["validation_accuracy"]
        results.append({
            "Experiment": run_number,
            "Hidden units": config["hidden_units"],
            "Learning rate": config["learning_rate"],
            "Validation accuracy": validation_accuracy,
            "Run ID": run_id,
            "History": history,
        })

        if validation_accuracy > best_accuracy:
            best_model, best_config = model, config
            best_accuracy, best_run_id = validation_accuracy, run_id

    # The test set is kept separate until the final evaluation.
    test_loss, test_accuracy = evaluate_model(best_model, test_loader)
    with mlflow.start_run(run_name="Final-Test-Evaluation") as final_run:
        mlflow.set_tag("run_type", "final_test_evaluation")
        mlflow.set_tag("selected_experiment_run_id", best_run_id)
        mlflow.log_params({
            "selected_hidden_units": best_config["hidden_units"],
            "selected_learning_rate": best_config["learning_rate"],
            "selection_method": "highest validation accuracy",
        })
        mlflow.log_metrics({
            "test_accuracy": test_accuracy,
            "test_loss": test_loss,
            "best_validation_accuracy": best_accuracy,
        })
        final_path = MODEL_DIR / "final_model_weights.pth"
        torch.save(best_model.cpu().state_dict(), final_path)
        mlflow.log_artifact(str(final_path), artifact_path="final-model")
        best_model.to(DEVICE)
        final_run_id = final_run.info.run_id

    return {
        "model": best_model,
        "experiments": results,
        "best_config": best_config,
        "validation_accuracy": best_accuracy,
        "test_accuracy": test_accuracy,
        "test_loss": test_loss,
        "final_run_id": final_run_id,
    }


# 7. Streamlit dashboard
with st.sidebar:
    st.title("👕 Fashion AI Lab")
    st.caption("PyTorch + MLflow")
    st.divider()
    st.write("**Dataset:** Fashion-MNIST")
    st.write("**Model:** Feedforward Neural Network")
    st.write("**Experiment tracking:** MLflow")
    st.write(f"**Device:** {DEVICE}")
    st.divider()
    st.caption("Educational project. Predictions are model estimates.")

st.title("Fashion-MNIST Image Classifier")
st.write("Train a neural network, compare experiments, track results with MLflow, and classify clothing images.")

overview_tab, training_tab, tracking_tab, prediction_tab = st.tabs([
    "🏠 Overview", "🚀 Train & Tune", "📈 MLflow Experiments", "🔍 Predict"
])

with overview_tab:
    st.subheader("Project overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Image categories", "10")
    col2.metric("Image size", "28 × 28")
    col3.metric("Dataset images", "70,000")
    st.markdown("""
    **Problem:** Identify the type of clothing shown in a small image.

    **Our solution:** Train a simple PyTorch neural network, compare two configurations,
    select the best one using validation accuracy, evaluate it on separate test data,
    and record experiment settings, metrics, and model files with MLflow.
    """)
    st.subheader("The 10 clothing categories")
    with st.spinner("Loading Fashion-MNIST examples..."):
        _, preview_data = load_datasets()
    preview_images = []
    for class_id in range(10):
        sample_index = next(
            index for index, label in enumerate(preview_data.targets.tolist())
            if label == class_id
        )
        preview_images.append(preview_data[sample_index][0].squeeze(0).numpy())
    image_columns = st.columns(5)
    for index, class_name in enumerate(CLASS_NAMES):
        with image_columns[index % 5]:
            st.image(preview_images[index], caption=class_name, width=115)
    st.info("Fashion-MNIST contains 60,000 training images and 10,000 test images. The app downloads it automatically on first launch.")

with training_tab:
    st.subheader("Run two training experiments")
    st.write("We compare two model sizes and learning rates. MLflow records parameters, epoch metrics, and model weight files.")
    col1, col2, col3 = st.columns(3)
    with col1:
        sample_count = st.select_slider(
            "Training examples", options=[2000, 4000, 6000, 8000, 10000], value=6000
        )
    with col2:
        epochs = st.slider("Training epochs", min_value=1, max_value=5, value=2)
    with col3:
        batch_size = st.selectbox("Batch size", [64, 128, 256], index=1)
    st.caption("Keep the defaults for a quicker first run. More examples and epochs take longer.")

    if st.button("🚀 Run experiments and compare", type="primary", use_container_width=True):
        progress_bar = st.progress(0)
        status = st.status("Preparing Fashion-MNIST data...", expanded=True)
        try:
            results = run_all_experiments(sample_count, epochs, batch_size, status, progress_bar)
            st.session_state["training_results"] = results
            st.session_state["trained_model"] = results["model"]
            status.update(label="Experiments complete!", state="complete", expanded=False)
            progress_bar.progress(1.0)
            st.success("Both experiments finished. The best model was evaluated on held-out test data.")
        except Exception as error:
            status.update(label="Training failed", state="error", expanded=True)
            st.exception(error)

    if "training_results" in st.session_state:
        results = st.session_state["training_results"]
        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Best validation accuracy", f"{results['validation_accuracy'] * 100:.1f}%")
        metric2.metric("Test accuracy", f"{results['test_accuracy'] * 100:.1f}%")
        metric3.metric("Test loss", f"{results['test_loss']:.3f}")
        st.write(
            f"**Selected settings:** {results['best_config']['hidden_units']} hidden units; "
            f"learning rate {results['best_config']['learning_rate']}."
        )
        comparison = pd.DataFrame([
            {key: value for key, value in run.items() if key != "History"}
            for run in results["experiments"]
        ])
        st.dataframe(comparison.drop(columns=["Run ID"]), use_container_width=True)
        fig, ax = plt.subplots()
        for run in results["experiments"]:
            x_values = [item["epoch"] for item in run["History"]]
            y_values = [item["validation_accuracy"] * 100 for item in run["History"]]
            ax.plot(x_values, y_values, marker="o", label=f"Experiment {run['Experiment']}")
        ax.set(title="Validation accuracy by epoch", xlabel="Epoch", ylabel="Accuracy (%)")
        ax.legend()
        ax.grid(alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(f"Final MLflow run ID: {results['final_run_id']}")

with tracking_tab:
    st.subheader("MLflow experiment tracker")
    st.write("Completed runs are stored in the project's local mlruns folder.")
    try:
        experiment = mlflow.get_experiment_by_name("Fashion-MNIST-Experiments")
        runs = (
            mlflow.search_runs(
                experiment_ids=[experiment.experiment_id],
                order_by=["start_time DESC"],
            )
            if experiment else pd.DataFrame()
        )
        if runs.empty:
            st.info("No experiments yet. Open Train & Tune and run the experiments first.")
        else:
            display_columns = [
                column for column in [
                    "tags.mlflow.runName", "params.hidden_units", "params.learning_rate",
                    "params.epochs", "metrics.validation_accuracy", "metrics.test_accuracy",
                    "metrics.test_loss", "start_time",
                ] if column in runs.columns
            ]
            st.dataframe(runs[display_columns], use_container_width=True)
    except Exception as error:
        st.warning(f"Could not read MLflow runs: {error}")

    st.markdown("**Open the full MLflow interface locally**")
    st.code("mlflow ui --backend-store-uri ./mlruns", language="powershell")
    st.caption("Then open http://127.0.0.1:5000 in your browser.")

with prediction_tab:
    st.subheader("Try a clothing image")
    if "trained_model" not in st.session_state:
        st.info("Train the model first in the Train & Tune tab.")
    else:
        _, test_data = load_datasets()
        sample_index = st.slider("Choose a test image", 0, len(test_data) - 1, 25)
        image_tensor, actual_label = test_data[sample_index]
        model = st.session_state["trained_model"]
        model.eval()
        with torch.no_grad():
            output = model(image_tensor.unsqueeze(0).to(DEVICE))
            probabilities = torch.softmax(output, dim=1).squeeze(0).cpu().numpy()
        predicted_label = int(np.argmax(probabilities))
        left, right = st.columns([1, 2])
        with left:
            st.image(image_tensor.squeeze(0).numpy(), caption="Selected test image", width=220)
        with right:
            st.metric("Predicted category", CLASS_NAMES[predicted_label])
            st.write(f"Actual category: **{CLASS_NAMES[int(actual_label)]}**")
            st.write(f"Model confidence: **{probabilities[predicted_label] * 100:.1f}%**")
            st.progress(float(probabilities[predicted_label]))
            if predicted_label == int(actual_label):
                st.success("Correct prediction!")
            else:
                st.warning("The model predicted a different category.")
        chart = pd.DataFrame({
            "Category": CLASS_NAMES, "Probability": probabilities
        }).sort_values("Probability", ascending=False)
        st.bar_chart(chart.set_index("Category"))

st.divider()
st.caption("Fashion AI Lab | PyTorch + MLflow | Educational deep learning project")
