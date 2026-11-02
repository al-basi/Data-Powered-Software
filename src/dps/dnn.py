"""Feed-forward deep neural network for task 9 (PyTorch).

The network takes the preprocessed feature table from notebook 04 as it is, one row
per hour, so it sees exactly the same inputs as the models in tasks 5 and 7.
"""
import copy

import numpy as np
import torch
from torch import nn


class MLP(nn.Module):
    """n_layers hidden layers of equal width: Linear -> [BatchNorm] -> ReLU -> Dropout.

    linear_skip adds a direct linear path from the inputs to the output ("wide and
    deep", Cheng et al. 2016): the output is a linear model plus the deep network's
    correction. Outside the training conditions the linear part still extrapolates
    the way linear regression does, instead of everything depending on ReLU units.
    """

    def __init__(self, n_in, n_layers, width, dropout=0.0, batch_norm=False, linear_skip=False):
        super().__init__()
        layers, d = [], n_in
        for _ in range(n_layers):
            layers.append(nn.Linear(d, width))
            if batch_norm:
                layers.append(nn.BatchNorm1d(width))
            layers += [nn.ReLU(), nn.Dropout(dropout)]
            d = width
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)
        self.skip = nn.Linear(n_in, 1) if linear_skip else None

    def forward(self, x):
        out = self.net(x)
        if self.skip is not None:
            out = out + self.skip(x)
        return out.squeeze(-1)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def _tensor(a):
    return torch.as_tensor(np.asarray(a, dtype=np.float32))


class DNN:
    """Fit/predict wrapper so the network is used like a scikit-learn model.

    task="regression": MSE on the standardised target, predictions returned in EUR/MWh.
    task="classification": binary cross-entropy on logits, predict() returns 0/1.

    If validation data is passed to fit(), training stops once the validation loss
    has not improved for `patience` epochs and the best epoch's weights are kept.
    Without validation data it trains for exactly `epochs` epochs.
    """

    def __init__(self, n_layers=3, width=128, dropout=0.0, lr=1e-3, weight_decay=0.0,
                 batch_size=256, batch_norm=False, linear_skip=False, task="regression",
                 max_epochs=300, patience=20, epochs=None, seed=0):
        self.params = dict(n_layers=n_layers, width=width, dropout=dropout,
                           batch_norm=batch_norm, linear_skip=linear_skip)
        self.lr, self.weight_decay, self.batch_size = lr, weight_decay, batch_size
        self.task, self.max_epochs, self.patience = task, max_epochs, patience
        self.epochs, self.seed = epochs, seed

    def _loss(self):
        return nn.MSELoss() if self.task == "regression" else nn.BCEWithLogitsLoss()

    def _encode_y(self, y):
        y = np.asarray(y, dtype=np.float32).ravel()
        return (y - self.y_mean) / self.y_std if self.task == "regression" else y

    def fit(self, X, y, X_val=None, y_val=None, on_epoch=None, base=None, base_val=None):
        """on_epoch(epoch, best_score) is called after every epoch with the best validation
        score so far: the RMSE in target units (EUR/MWh) for regression, the loss for
        classification. It is on the same scale whatever the target standardisation, so
        trials can be compared; it can raise to stop early (Optuna uses this for pruning).

        base (regression only): a known first guess that the network corrects, here a
        naive forecast known at 12:00 the day before, in EUR/MWh. The network then learns
        y - base, and predict() adds base back, so the output is still the price.
        """
        torch.manual_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)

        if base is not None:
            y = np.asarray(y, dtype=np.float32).ravel() - np.asarray(base, dtype=np.float32).ravel()
        if base_val is not None:
            y_val = np.asarray(y_val, dtype=np.float32).ravel() - np.asarray(base_val, dtype=np.float32).ravel()
        y_arr = np.asarray(y, dtype=np.float32).ravel()
        self.y_mean, self.y_std = ((float(y_arr.mean()), float(y_arr.std()))
                                   if self.task == "regression" else (0.0, 1.0))
        Xt, yt = _tensor(X), _tensor(self._encode_y(y))
        has_val = X_val is not None
        if has_val:
            Xv, yv = _tensor(X_val), _tensor(self._encode_y(y_val))

        self.model = MLP(Xt.shape[1], **self.params)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr,
                                weight_decay=self.weight_decay)
        loss_fn = self._loss()

        n_epochs = self.max_epochs if has_val else self.epochs
        if n_epochs is None:
            raise ValueError("without validation data, pass epochs= to train for a fixed number of epochs")
        best, best_state, since_best = np.inf, None, 0
        self.history = {"train_loss": [], "val_loss": []}

        for epoch in range(n_epochs):
            self.model.train()
            order = torch.randperm(len(Xt), generator=gen)
            total = 0.0
            for i in range(0, len(Xt), self.batch_size):
                idx = order[i:i + self.batch_size]
                if len(idx) < 2 and self.params["batch_norm"]:
                    continue                     # BatchNorm cannot normalise a batch of one
                opt.zero_grad()
                loss = loss_fn(self.model(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            self.history["train_loss"].append(total / len(Xt))

            if not has_val:
                continue
            val_loss = self._eval_loss(Xv, yv, loss_fn)
            self.history["val_loss"].append(val_loss)
            if val_loss < best - 1e-6:
                best, best_state, since_best = val_loss, copy.deepcopy(self.model.state_dict()), 0
                self.best_epoch = epoch + 1          # the epoch whose weights are kept
            else:
                since_best += 1
            if on_epoch is not None:
                on_epoch(epoch, self._score(best))
            if since_best >= self.patience:
                break

        if has_val:
            if best_state is None:
                raise RuntimeError("validation loss never became finite; check the inputs and learning rate")
            self.model.load_state_dict(best_state)
            self.best_val_loss = float(best)
        self.model.eval()
        return self

    @torch.no_grad()
    def _eval_loss(self, Xv, yv, loss_fn):
        self.model.eval()
        return float(loss_fn(self.model(Xv), yv))

    @torch.no_grad()
    def _raw(self, X):
        self.model.eval()
        return self.model(_tensor(X)).numpy()

    def predict(self, X, base=None):
        out = self._raw(X)
        if self.task == "regression":
            out = out * self.y_std + self.y_mean
            return out if base is None else out + np.asarray(base, dtype=np.float32).ravel()
        return (out > 0).astype(int)

    def _score(self, loss):
        """A validation loss in comparable units: RMSE in EUR/MWh for regression."""
        return float(np.sqrt(loss) * self.y_std) if self.task == "regression" else float(loss)

    def val_rmse(self):
        """Best validation RMSE in target units (EUR/MWh for regression)."""
        return self._score(self.best_val_loss)

    def predict_proba(self, X):
        """Probability of the positive class (classification only)."""
        return 1.0 / (1.0 + np.exp(-self._raw(X)))

    def n_params(self):
        return n_params(self.model)
