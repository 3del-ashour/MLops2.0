"""
MLflow Experiment Tracking Script
Trains a Logistic Regression classifier and logs experiment details to MLflow.
"""

import mlflow
import mlflow.sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def main():
    # Load dataset
    data = load_breast_cancer()
    X, y = data.data, data.target

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Set MLflow experiment
    mlflow.set_experiment("sales-quantity-experiment")

    # Parameters (MATCH screenshots)
    model_type = "LogisticRegression"
    max_iter = 1000

    with mlflow.start_run():
        # Train model
        model = LogisticRegression(max_iter=max_iter, random_state=42)
        model.fit(X_train, y_train)

        # Evaluate
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        # Log params & metrics
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("max_iter", max_iter)
        mlflow.log_metric("accuracy", accuracy)

        # Log model
        mlflow.sklearn.log_model(model, "model")

        run_id = mlflow.active_run().info.run_id

    # Register model
    model_uri = f"runs:/{run_id}/model"
    model_version = mlflow.register_model(
        model_uri,
        "sales-quantity-classifier"
    )

    # Assign production alias
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(
        "sales-quantity-classifier",
        "@production",
        model_version.version
    )

    print("Model registered successfully")
    print(f"Model name: sales-quantity-classifier")
    print(f"Version: {model_version.version}")
    print(f"Accuracy: {accuracy:.4f}")
    print("Alias '@production' assigned")


if __name__ == "__main__":
    main()
