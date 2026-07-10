import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay
)

DATASET_PATH = os.path.join(os.path.dirname(__file__), 'heart_disease_preprocessing', 'heart_disease_preprocessed.csv')
MLFLOW_EXPERIMENT = 'Heart-Disease-CI'

N_ESTIMATORS = int(os.environ.get('N_ESTIMATORS', 150))
MAX_DEPTH = os.environ.get('MAX_DEPTH', 'None')
MAX_DEPTH = None if MAX_DEPTH == 'None' else int(MAX_DEPTH)
MIN_SAMPLES_SPLIT = int(os.environ.get('MIN_SAMPLES_SPLIT', 5))


def load_data(path: str):
    df = pd.read_csv(path)
    X = df.drop(columns=['target'])
    y = df['target']
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def log_confusion_matrix(y_test, y_pred, run_dir: str):
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Disease', 'Disease'])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False)
    ax.set_title('Confusion Matrix')
    cm_path = os.path.join(run_dir, 'confusion_matrix.png')
    plt.tight_layout()
    plt.savefig(cm_path)
    plt.close()
    return cm_path


def log_feature_importance(model, feature_names, run_dir: str):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(range(len(importances)), importances[indices], color='steelblue')
    ax.set_xticks(range(len(importances)))
    ax.set_xticklabels([feature_names[i] for i in indices], rotation=45, ha='right')
    ax.set_title('Feature Importances')
    plt.tight_layout()
    fi_path = os.path.join(run_dir, 'feature_importance.png')
    plt.savefig(fi_path)
    plt.close()
    fi_data = {feature_names[i]: float(importances[i]) for i in indices}
    fi_json_path = os.path.join(run_dir, 'feature_importance.json')
    with open(fi_json_path, 'w') as f:
        json.dump(fi_data, f, indent=2)
    return fi_path, fi_json_path


def _train_and_log():
    X_train, X_test, y_train, y_test = load_data(DATASET_PATH)

    params = {
        'n_estimators': N_ESTIMATORS,
        'max_depth': MAX_DEPTH,
        'min_samples_split': MIN_SAMPLES_SPLIT,
        'random_state': 42
    }

    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')

    mlflow.log_params(params)
    mlflow.log_metric('accuracy', acc)
    mlflow.log_metric('f1_score', f1)
    mlflow.log_metric('precision', prec)
    mlflow.log_metric('recall', rec)
    mlflow.log_metric('roc_auc', roc_auc)
    mlflow.log_metric('cv_mean_accuracy', cv_scores.mean())
    mlflow.log_metric('cv_std_accuracy', cv_scores.std())
    mlflow.log_metric('train_accuracy', accuracy_score(y_train, model.predict(X_train)))

    tmp_dir = os.path.join(os.path.dirname(__file__), '_tmp_artifacts')
    os.makedirs(tmp_dir, exist_ok=True)

    cm_path = log_confusion_matrix(y_test, y_pred, tmp_dir)
    fi_path, fi_json_path = log_feature_importance(model, list(X_train.columns), tmp_dir)

    report = classification_report(y_test, y_pred, target_names=['No Disease', 'Disease'])
    report_path = os.path.join(tmp_dir, 'classification_report.txt')
    with open(report_path, 'w') as f:
        f.write(report)

    mlflow.log_artifact(cm_path, artifact_path='plots')
    mlflow.log_artifact(fi_path, artifact_path='plots')
    mlflow.log_artifact(fi_json_path, artifact_path='data')
    mlflow.log_artifact(report_path, artifact_path='reports')

    mlflow.sklearn.log_model(
        model, artifact_path='model',
        registered_model_name='HeartDiseaseClassifier',
        input_example=X_test.head(5),
        signature=mlflow.models.infer_signature(X_train, y_train)
    )

    run = mlflow.active_run()
    run_id = run.info.run_id if run else 'N/A'
    print(f"[CI] Training complete!")
    print(f"[CI] Accuracy: {acc:.4f} | F1: {f1:.4f} | AUC: {roc_auc:.4f}")
    print(f"[CI] Run ID: {run_id}")


def run_training():
    # Under `mlflow run`, MLFLOW_RUN_ID is set — attach to that run.
    # Do not call set_experiment() in that case (experiment mismatch).
    under_mlflow_run = bool(os.environ.get("MLFLOW_RUN_ID"))
    if not under_mlflow_run:
        mlflow.set_experiment(MLFLOW_EXPERIMENT)

    with mlflow.start_run(run_name=None if under_mlflow_run else f"CI-RF-n{N_ESTIMATORS}"):
        _train_and_log()


if __name__ == '__main__':
    run_training()
