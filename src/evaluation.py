
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report


def evaluate_model(model, loader, device=None):
    """Calculate average cross-entropy loss and accuracy."""
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0
    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            predictions = outputs.argmax(dim=1)
            batch_size = targets.size(0)

            total_loss += loss.item() * batch_size
            correct += (predictions == targets).sum().item()
            total += batch_size

            all_targets.extend(targets.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    return {
        "loss": total_loss / total,
        "accuracy": 100.0 * correct / total,
        "targets": np.asarray(all_targets),
        "predictions": np.asarray(all_predictions),
    }


def calculate_confusion_matrix(targets, predictions, num_classes=10):
    """Return a confusion matrix for the supplied predictions."""
    labels = list(range(num_classes))
    return confusion_matrix(targets, predictions, labels=labels)


def calculate_per_class_accuracy(confusion, class_names):
    """Calculate accuracy for each class from a confusion matrix."""
    per_class = {}

    for index, class_name in enumerate(class_names):
        total = confusion[index].sum()
        correct = confusion[index, index]

        accuracy = (
            100.0 * correct / total if total > 0 else 0.0
        )

        per_class[class_name] = accuracy

    return per_class


def generate_classification_report(targets, predictions, class_names):
    """Generate a detailed precision, recall, and F1-score report."""
    return classification_report(
        targets,
        predictions,
        target_names=class_names,
        zero_division=0,
    )
