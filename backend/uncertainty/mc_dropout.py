
import numpy as np
import torch


def predictive_entropy(probabilities, epsilon=1e-8):
    """
    Calculate predictive entropy.

    Input shape: (C, D, H, W)
    Output shape: (D, H, W)
    """

    probabilities = np.asarray(probabilities, dtype=np.float32)

    if probabilities.ndim != 4:
        raise ValueError("Expected probabilities with shape (C,D,H,W).")

    probabilities = np.clip(probabilities, epsilon, 1.0)

    entropy = -np.sum(
        probabilities * np.log(probabilities),
        axis=0,
    )

    return entropy.astype(np.float32)


def expected_entropy(mc_probabilities, epsilon=1e-8):
    """
    Calculate expected entropy across MC samples.

    Input shape: (S, C, D, H, W)
    Output shape: (D, H, W)
    """

    samples = np.asarray(mc_probabilities, dtype=np.float32)

    if samples.ndim != 5:
        raise ValueError("Expected shape (S,C,D,H,W).")

    samples = np.clip(samples, epsilon, 1.0)

    entropy_per_sample = -np.sum(
        samples * np.log(samples),
        axis=1,
    )

    return entropy_per_sample.mean(axis=0).astype(np.float32)


def predictive_variance(mc_probabilities):
    """
    Calculate mean class-wise predictive variance.

    Input shape: (S, C, D, H, W)
    Output shape: (D, H, W)
    """

    samples = np.asarray(mc_probabilities, dtype=np.float32)

    if samples.ndim != 5:
        raise ValueError("Expected shape (S,C,D,H,W).")

    variance = np.var(samples, axis=0)

    return variance.mean(axis=0).astype(np.float32)


def mutual_information(mc_probabilities, epsilon=1e-8):
    """
    Calculate mutual information.

    MI = Predictive Entropy - Expected Entropy

    Higher values indicate greater epistemic uncertainty.
    """

    samples = np.asarray(mc_probabilities, dtype=np.float32)

    if samples.ndim != 5:
        raise ValueError("Expected shape (S,C,D,H,W).")

    mean_probability = samples.mean(axis=0)

    entropy = predictive_entropy(
        mean_probability,
        epsilon,
    )

    exp_entropy = expected_entropy(
        samples,
        epsilon,
    )

    information = entropy - exp_entropy

    return np.maximum(information, 0.0).astype(np.float32)


def calculate_uncertainty(mc_probabilities):
    """
    Calculate all uncertainty maps.

    Returns:
        Predictive entropy
        Expected entropy
        Predictive variance
        Mutual information
    """

    samples = np.asarray(mc_probabilities, dtype=np.float32)

    if samples.ndim != 5:
        raise ValueError("Expected shape (S,C,D,H,W).")

    mean_probability = samples.mean(axis=0)

    return {
        "predictive_entropy": predictive_entropy(mean_probability),
        "expected_entropy": expected_entropy(samples),
        "predictive_variance": predictive_variance(samples),
        "mutual_information": mutual_information(samples),
    }


def enable_mc_dropout(model):
    """
    Enable only Dropout3d layers while keeping
    the rest of the model in evaluation mode.
    """

    model.eval()

    for module in model.modules():
        if isinstance(module, torch.nn.Dropout3d):
            module.train()

    return model
