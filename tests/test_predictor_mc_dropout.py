import numpy as np
import torch

from backend.inference.predictor import BrainTumorPredictor


def test_mc_dropout_entropy_reduces_over_class_axis():
    predictor = BrainTumorPredictor.__new__(BrainTumorPredictor)
    predictor.device = torch.device("cpu")
    predictor.mc_model = torch.nn.Sequential(torch.nn.Dropout3d(p=0.2))
    predictor._sliding_window = lambda model, volume: torch.softmax(
        torch.randn(4, 3, 4, 6), dim=0
    )

    result = predictor.predict_mc_dropout(np.zeros((4, 3, 4, 6), dtype=np.float32), mc_samples=3)

    assert result["probabilities"].shape == (4, 3, 4, 6)
    for name in ("segmentation", "variance", "entropy", "mutual_information"):
        assert result[name].shape == (3, 4, 6)
        assert np.isfinite(result[name]).all()
