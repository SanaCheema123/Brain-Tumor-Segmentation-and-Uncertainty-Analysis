
import numpy as np


def dice_score(prediction, target, class_id, smooth=1e-6):
    """Calculate Dice score for one tumor class."""

    pred = np.asarray(prediction) == class_id
    true = np.asarray(target) == class_id

    intersection = np.logical_and(pred, true).sum()

    return float(
        (2.0 * intersection + smooth)
        / (pred.sum() + true.sum() + smooth)
    )


def iou_score(prediction, target, class_id, smooth=1e-6):
    """Calculate Intersection over Union for one class."""

    pred = np.asarray(prediction) == class_id
    true = np.asarray(target) == class_id

    intersection = np.logical_and(pred, true).sum()
    union = np.logical_or(pred, true).sum()

    return float((intersection + smooth) / (union + smooth))


def precision_score(prediction, target, class_id, smooth=1e-6):
    """Calculate precision for one class."""

    pred = np.asarray(prediction) == class_id
    true = np.asarray(target) == class_id

    true_positive = np.logical_and(pred, true).sum()
    false_positive = np.logical_and(pred, ~true).sum()

    return float(
        (true_positive + smooth)
        / (true_positive + false_positive + smooth)
    )


def recall_score(prediction, target, class_id, smooth=1e-6):
    """Calculate recall/sensitivity for one class."""

    pred = np.asarray(prediction) == class_id
    true = np.asarray(target) == class_id

    true_positive = np.logical_and(pred, true).sum()
    false_negative = np.logical_and(~pred, true).sum()

    return float(
        (true_positive + smooth)
        / (true_positive + false_negative + smooth)
    )


def calculate_metrics(prediction, target, num_classes=4):
    """
    Calculate class-wise and overall segmentation metrics.

    BraTS labels:
        0 = Background
        1 = NCR/NET
        2 = Edema
        3 = Enhancing Tumor
    """

    prediction = np.asarray(prediction)
    target = np.asarray(target)

    if prediction.shape != target.shape:
        raise ValueError(
            f"Shape mismatch: prediction {prediction.shape}, "
            f"target {target.shape}"
        )

    if not np.isfinite(prediction).all():
        raise ValueError("Prediction contains invalid values.")

    if not np.isfinite(target).all():
        raise ValueError("Target contains invalid values.")

    class_names = {
        0: "Background",
        1: "NCR_NET",
        2: "Edema",
        3: "Enhancing_Tumor",
    }

    results = {}

    for class_id in range(1, num_classes):

        name = class_names.get(class_id, f"Class_{class_id}")

        results[name] = {
            "dice": dice_score(prediction, target, class_id),
            "iou": iou_score(prediction, target, class_id),
            "precision": precision_score(
                prediction, target, class_id
            ),
            "recall": recall_score(
                prediction, target, class_id
            ),
        }

    foreground_dice = [
        results[class_names.get(i, f"Class_{i}")]["dice"]
        for i in range(1, num_classes)
    ]

    results["mean_foreground_dice"] = float(
        np.mean(foreground_dice)
    )

    results["accuracy"] = float(
        np.mean(prediction == target)
    )

    return results
