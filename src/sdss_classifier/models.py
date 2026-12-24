from __future__ import annotations
import random
import numpy as np
import torch
from torch import nn
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from .features import ObservationPreprocessor


def set_seed(seed, threads=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


class MLP(nn.Module):
    def __init__(self, n_features, hidden=(128, 64), dropout=0.1):
        super().__init__()
        layers = []
        for size in hidden:
            layers.extend([nn.Linear(n_features, size), nn.BatchNorm1d(size), nn.ReLU(), nn.Dropout(dropout)])
            n_features = size
        layers.append(nn.Linear(n_features, 3))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def _class_weights(y):
    counts = np.bincount(y, minlength=3)
    if (counts == 0).any():
        raise ValueError("All three classes must occur in training data")
    return torch.tensor(len(y) / (3 * counts), dtype=torch.float32)


def _epoch(model, x, y, optimizer, criterion, batch_size, generator):
    model.train()
    order = torch.randperm(len(y), generator=generator)
    total = 0.0
    for indices in order.split(batch_size):
        if len(indices) < 2:  # BatchNorm requires at least two rows in training.
            continue
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x[indices]), y[indices])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total += float(loss.detach()) * len(indices)
    return total / len(y)


def probabilities(model, x, batch_size=8192):
    model.eval()
    chunks = []
    with torch.inference_mode():
        for batch in torch.as_tensor(x, dtype=torch.float32).split(batch_size):
            chunks.append(torch.softmax(model(batch), dim=1).cpu().numpy())
    return np.concatenate(chunks)


def fit_mlp(frame, y, seed, config, include_redshift=True, engineered=True):
    """Use an INNER split to choose epoch count, then refit on all outer-train rows.

    Outer validation never enters this function. Its labels cannot influence
    scaling, weights, learning rates, stopping or checkpoints.
    """
    set_seed(seed, config["threads"])
    indices = np.arange(len(y))
    fit_ix, stop_ix = train_test_split(indices, test_size=config["inner_val_size"], stratify=y, random_state=seed + 10000)
    inner_pre = ObservationPreprocessor(include_redshift, engineered)
    x_fit = torch.from_numpy(inner_pre.fit_transform(frame.iloc[fit_ix]))
    x_stop = inner_pre.transform(frame.iloc[stop_ix])
    y_fit = torch.tensor(y[fit_ix], dtype=torch.long)
    model = MLP(x_fit.shape[1], config["hidden"], config["dropout"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    criterion = nn.CrossEntropyLoss(weight=_class_weights(y[fit_ix]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=4, factor=0.5, min_lr=0.00003)
    generator = torch.Generator().manual_seed(seed)
    best_score, best_epoch = -1.0, 1
    history, lr_schedule = [], []
    for epoch in range(1, config["epochs"] + 1):
        lr_schedule.append(optimizer.param_groups[0]["lr"])
        loss = _epoch(model, x_fit, y_fit, optimizer, criterion, config["batch_size"], generator)
        pred = probabilities(model, x_stop).argmax(axis=1)
        score = f1_score(y[stop_ix], pred, average="macro", zero_division=0)
        history.append({"epoch": epoch, "loss": loss, "inner_macro_f1": score, "learning_rate": lr_schedule[-1]})
        if score > best_score + 0.00001:
            best_score, best_epoch = score, epoch
        scheduler.step(score)
        if epoch - best_epoch >= config["patience"]:
            break
    # Reinitialize and refit. Retaining an inner-trained network would leave
    # ten percent of the required outer training set unused.
    set_seed(seed, config["threads"])
    preprocessor = ObservationPreprocessor(include_redshift, engineered)
    x_all = torch.from_numpy(preprocessor.fit_transform(frame))
    y_all = torch.tensor(y, dtype=torch.long)
    model = MLP(x_all.shape[1], config["hidden"], config["dropout"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    criterion = nn.CrossEntropyLoss(weight=_class_weights(y))
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(best_epoch):
        optimizer.param_groups[0]["lr"] = lr_schedule[epoch]
        _epoch(model, x_all, y_all, optimizer, criterion, config["batch_size"], generator)
    return model, preprocessor, {"best_epoch": best_epoch, "inner_best_macro_f1": best_score,
        "inner_fit_rows": len(fit_ix), "inner_stop_rows": len(stop_ix),
        "refit_rows": len(frame), "history": history}
