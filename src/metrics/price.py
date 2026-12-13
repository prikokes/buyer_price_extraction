import numpy as np


def evaluate(frame, predictions):
    scores = {}
    for vertical in sorted(frame.vertical.unique()):
        mask = frame.vertical.eq(vertical).to_numpy()
        truth = frame.target.to_numpy()[mask]
        pred = np.asarray(predictions)[mask]
        p, t = sum(pred != "NONE"), sum(truth != "NONE")
        c = sum((pred == truth) & (truth != "NONE"))
        scores[vertical] = 2 * c / max(p + t, 1)
    scores["macro_f1"] = float(np.mean(list(scores.values())))
    return scores
