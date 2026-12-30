from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict
import torch
from torch import nn
from torch.utils.data import DataLoader

@dataclass
class EpochMetrics:
    loss: float
    accuracy: float


def run_epoch(model: nn.Module, loader: DataLoader, criterion, optimizer=None) -> EpochMetrics:
    device = next(model.parameters()).device
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        with torch.set_grad_enabled(is_train):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return EpochMetrics(loss=avg_loss, accuracy=accuracy)


def train_model(
    model: nn.Module,
    dataloaders: Dict[str, DataLoader],
    criterion,
    optimizer,
    scheduler,
    num_epochs: int = 20,
    patience: int = 5,
):
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_state = None
    best_acc = float("-inf")
    patience_counter = 0

    for epoch in range(1, num_epochs + 1):
        train_metrics = run_epoch(model, dataloaders["train"], criterion, optimizer)
        val_metrics = run_epoch(model, dataloaders["val"], criterion)

        scheduler.step()

        history["train_loss"].append(train_metrics.loss)
        history["val_loss"].append(val_metrics.loss)
        history["train_acc"].append(train_metrics.accuracy)
        history["val_acc"].append(val_metrics.accuracy)

        print(
            f"Epoch {epoch:02d}/{num_epochs} | "
            f"train_loss={train_metrics.loss:.4f} val_loss={val_metrics.loss:.4f} "
            f"train_acc={train_metrics.accuracy:.3f} val_acc={val_metrics.accuracy:.3f}"
        )

        if val_metrics.accuracy > best_acc:
            best_acc = val_metrics.accuracy
            best_state = {
                "epoch": epoch,
                "model_state": deepcopy(model.state_dict()),
                "optimizer_state": deepcopy(optimizer.state_dict()),
            }
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print("Early stopping triggered.")
            break

    if best_state is not None:
        model.load_state_dict(best_state["model_state"])

    return model, history, best_acc

