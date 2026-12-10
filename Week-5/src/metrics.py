import numpy as np
from scipy.optimize import linear_sum_assignment

def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 3) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.int64).ravel()
    valid = (y_true >= 0) & (y_true < num_classes)
    return np.bincount(num_classes * y_true[valid] + y_pred[valid], minlength=num_classes ** 2).reshape(num_classes, num_classes)

def iou_from_confusion(cm: np.ndarray) -> dict:
    inter = np.diag(cm).astype(np.float64)
    union = (cm.sum(axis=1) + cm.sum(axis=0) - inter).astype(np.float64)
    ious = np.where(union > 0, inter / np.maximum(union, 1.0), 0.0)
    out = {"bg_iou": float(ious[0]), "target_iou": float(ious[1]) if len(ious) > 1 else 0.0, "miou": float(ious.mean())}
    if len(ious) > 2:
        out["other_iou"] = float(ious[2])
    return out

def semantic_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 3) -> dict:
    return iou_from_confusion(confusion_matrix(y_true, y_pred, num_classes=num_classes))

def instance_matching(true_inst: np.ndarray, pred_inst: np.ndarray, iou_thresh: float = 0.5) -> dict:
    true_ids = np.unique(true_inst); true_ids = true_ids[true_ids > 0]
    pred_ids = np.unique(pred_inst); pred_ids = pred_ids[pred_ids > 0]
    n_true, n_pred = len(true_ids), len(pred_ids)
    if n_true == 0 and n_pred == 0:
        return {"tp": 0, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0, "mean_matched_iou": 1.0}
    if n_true == 0 or n_pred == 0:
        return {"tp": 0, "fp": n_pred, "fn": n_true, "precision": 0.0, "recall": 0.0, "f1": 0.0, "mean_matched_iou": 0.0}

    iou_mat = np.zeros((n_true, n_pred), dtype=np.float64)
    for i, tid in enumerate(true_ids):
        tm = (true_inst == tid)
        for j, pid in enumerate(pred_ids):
            pm = (pred_inst == pid)
            inter = np.logical_and(tm, pm).sum()
            if inter > 0:
                iou_mat[i, j] = inter / np.logical_or(tm, pm).sum()

    r_ind, c_ind = linear_sum_assignment(-iou_mat)
    matched = [iou_mat[r, c] for r, c in zip(r_ind, c_ind) if iou_mat[r, c] >= iou_thresh]
    tp, fp, fn = len(matched), n_pred - len(matched), n_true - len(matched)
    prec = tp / n_pred if n_pred > 0 else 0.0
    rec = tp / n_true if n_true > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": float(prec), "recall": float(rec),
            "f1": float(f1), "mean_matched_iou": float(np.mean(matched)) if matched else 0.0}

if __name__ == "__main__":
    t = np.array([[0,0,0,0],[0,1,1,0],[0,1,1,0],[0,0,2,2]])
    p = np.array([[0,0,0,0],[0,1,1,0],[0,1,0,0],[0,0,2,2]])
    assert np.isclose(semantic_metrics(t, p)["target_iou"], 0.75)
    ti = np.array([[1,1,0,0],[1,1,0,0],[0,0,2,2],[0,0,2,2]])
    pi = np.array([[5,5,0,3],[5,5,0,0],[0,0,1,1],[0,0,1,0]])
    m = instance_matching(ti, pi, 0.5)
    assert m["tp"] == 2 and m["fp"] == 1 and m["fn"] == 0
    print("metrics.py unit tests passed!")
