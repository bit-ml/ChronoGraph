import numpy as np

def scale(feats: np.ndarray, train_proc: float = 0.6):
    split_index = int(train_proc * feats.shape[-1])

    M = np.max(feats[..., :split_index], axis=-1, keepdims=True)
    m = np.min(feats[..., :split_index], axis=-1, keepdims=True)

    feats = (feats - m) / (M - m + 1e-8)
    return feats

def false_pos(preds, labels):
    fp = np.sum((preds == 1) & (labels == 0))
    tn = np.sum((preds == 0) & (labels == 0))
    
    if fp + tn == 0:
        return 0.0
    
    return fp / (fp + tn)

def false_neg(preds, labels):
    fn = np.sum((preds == 0) & (labels == 1))
    tp = np.sum((preds == 1) & (labels == 1))
    
    if fn + tp == 0:
        return 0.0
    
    return fn / (fn + tp)

def compute_z_score(preds, target):
    residuals = preds - target
    z_score = (residuals - residuals.mean()) / (residuals.std() + 1e-6)
    return z_score.mean(axis=1)

def mase2d(y_true, y_pred, y_train, m=1):
    mae_forecast = np.mean(np.abs(y_true - y_pred), axis=0)

    naive_errors = np.abs(y_train[m:, :] - y_train[:-m, :])
    mae_naive = np.mean(naive_errors, axis=0)

    return (mae_forecast / mae_naive).mean()


def mase1d(y_true, y_pred, y_train, m=1):
    errors = np.abs(y_true - y_pred)
    mae_forecast = errors.mean()

    naive_errors = np.abs(y_train[m:] - y_train[:-m])
    mae_naive = naive_errors.mean()

    return mae_forecast / mae_naive
