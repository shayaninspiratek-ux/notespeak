"""Shared helpers: metrics and the class -> answer mapping.

Classes: 10_front, 10_back, 20_front, ... 5000_back, none.
Answers: the seven note values plus "no note".
"""
import json, os
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

VALUES = ["10", "20", "50", "100", "500", "1000", "5000", "no note"]
NONE = 7


def to_value(class_ids):
    c = np.asarray(class_ids)
    return np.where(c >= 14, NONE, c // 2)


def value_probs(p):
    """Add the front and back probabilities of each note; keep "none" as the 8th column."""
    p = np.asarray(p)
    return np.concatenate([p[:, :14].reshape(len(p), 7, 2).sum(2), p[:, 14:].sum(1, keepdims=True)], 1)


def report(name, y_true_cls, y_pred_cls, out_dir, extra=None):
    yt, yp = to_value(y_true_cls), to_value(y_pred_cls)
    p, r, f, _ = precision_recall_fscore_support(yt, yp, labels=range(8), average="macro", zero_division=0)
    notes, empty = yt != NONE, yt == NONE
    res = {"model": name, "accuracy": round(float(accuracy_score(yt, yp)), 4),
           "macro_precision": round(float(p), 4), "macro_recall": round(float(r), 4), "macro_f1": round(float(f), 4),
           "note_accuracy": round(float((yp[notes] == yt[notes]).mean()), 4),          # real notes read correctly
           "false_alarm_rate": round(float((yp[empty] != NONE).mean()), 4) if empty.any() else None,  # "no note" pictures called a note
           "confusion_matrix": confusion_matrix(yt, yp, labels=range(8)).tolist(), "labels": VALUES}
    res.update(extra or {})
    os.makedirs(out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(out_dir, f"results_{name}.json"), "w"), indent=2)
    print(f"[{name}] accuracy {res['accuracy']:.3f}  macro-F1 {res['macro_f1']:.3f}  notes {res['note_accuracy']:.3f}  false alarms {res['false_alarm_rate']}")
    return res
