
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from backend.models.unet import Small3DUNet


class BrainTumorPredictor:
    """
    Brain tumor segmentation inference engine.

    Input:
        MRI array: (4, D, H, W)

    Output:
        Segmentation: (D, H, W)
        Probabilities: (4, D, H, W)
    """

    def __init__(
        self,
        baseline_checkpoint="checkpoints/baseline/best_model.pth",
        mc_checkpoint="checkpoints/mc_dropout/mc_dropout_epoch3_checkpoint.pth",
        device=None,
        patch_size=(96, 96, 96),
        overlap=0.5,
    ):

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.patch_size = tuple(patch_size)
        self.overlap = overlap

        self.baseline_model = self._load_model(
            baseline_checkpoint,
            mc_dropout=False,
        )

        self.mc_model = self._load_model(
            mc_checkpoint,
            mc_dropout=True,
        )

    def _load_model(self, checkpoint_path, mc_dropout):

        path = Path(checkpoint_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {path.resolve()}"
            )

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=False,
        )

        model = Small3DUNet(
            mc_dropout=mc_dropout,
            dropout=0.2,
        )

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        model.to(self.device)
        model.eval()

        return model

    @staticmethod
    def _prepare_input(mri):

        if isinstance(mri, torch.Tensor):
            array = mri.detach().cpu().numpy()
        else:
            array = np.asarray(mri)

        if array.ndim != 4 or array.shape[0] != 4:
            raise ValueError(
                "MRI must have shape (4, D, H, W)."
            )

        if not np.isfinite(array).all():
            raise ValueError("MRI contains NaN or infinite values.")

        return array.astype(np.float32, copy=False)

    def _sliding_window(self, model, volume):

        _, depth, height, width = volume.shape

        patch_d, patch_h, patch_w = self.patch_size

        pad_d = max(0, patch_d - depth)
        pad_h = max(0, patch_h - height)
        pad_w = max(0, patch_w - width)

        volume = F.pad(
            volume,
            (
                0, pad_w,
                0, pad_h,
                0, pad_d,
            ),
        )

        _, depth, height, width = volume.shape

        stride_d = max(1, int(patch_d * (1 - self.overlap)))
        stride_h = max(1, int(patch_h * (1 - self.overlap)))
        stride_w = max(1, int(patch_w * (1 - self.overlap)))

        def positions(length, patch, stride):
            values = list(range(0, length - patch + 1, stride))

            if values[-1] != length - patch:
                values.append(length - patch)

            return values

        d_positions = positions(depth, patch_d, stride_d)
        h_positions = positions(height, patch_h, stride_h)
        w_positions = positions(width, patch_w, stride_w)

        probability_sum = torch.zeros(
            (1, 4, depth, height, width),
            device=self.device,
        )

        count_map = torch.zeros(
            (1, 1, depth, height, width),
            device=self.device,
        )

        with torch.inference_mode():

            for d in d_positions:
                for h in h_positions:
                    for w in w_positions:

                        patch = volume[
                            :,
                            d:d + patch_d,
                            h:h + patch_h,
                            w:w + patch_w,
                        ]

                        patch = patch.unsqueeze(0).to(self.device)

                        logits = model(patch)
                        probabilities = torch.softmax(logits, dim=1)

                        probability_sum[
                            :,
                            :,
                            d:d + patch_d,
                            h:h + patch_h,
                            w:w + patch_w,
                        ] += probabilities

                        count_map[
                            :,
                            :,
                            d:d + patch_d,
                            h:h + patch_h,
                            w:w + patch_w,
                        ] += 1

        probabilities = probability_sum / count_map.clamp_min(1)

        probabilities = probabilities[
            :,
            :,
            :depth - pad_d if pad_d else depth,
            :height - pad_h if pad_h else height,
            :width - pad_w if pad_w else width,
        ]

        return probabilities.squeeze(0)

    def predict_baseline(self, mri):

        array = self._prepare_input(mri)

        volume = torch.from_numpy(array)

        probabilities = self._sliding_window(
            self.baseline_model,
            volume,
        )

        segmentation = probabilities.argmax(dim=0)

        return {
            "segmentation": segmentation.cpu().numpy(),
            "probabilities": probabilities.cpu().numpy(),
        }

    def predict_mc_dropout(self, mri, mc_samples=20):

        if mc_samples < 2:
            raise ValueError("mc_samples must be at least 2.")

        array = self._prepare_input(mri)
        volume = torch.from_numpy(array)

        self.mc_model.eval()

        # Enable only Dropout3d during MC inference.
        for module in self.mc_model.modules():
            if isinstance(module, torch.nn.Dropout3d):
                module.train()

        samples = []

        try:
            for _ in range(mc_samples):

                probabilities = self._sliding_window(
                    self.mc_model,
                    volume,
                )

                samples.append(probabilities)

        finally:
            self.mc_model.eval()

        samples = torch.stack(samples, dim=0)

        mean_probability = samples.mean(dim=0)
        variance = samples.var(dim=0, unbiased=False)

        entropy = -(
            mean_probability.clamp_min(1e-8)
            * mean_probability.clamp_min(1e-8).log()
        ).sum(dim=0)

        predictive_entropy = entropy
        expected_entropy = -(
            samples.clamp_min(1e-8)
            * samples.clamp_min(1e-8).log()
        ).sum(dim=1).mean(dim=0)

        mutual_information = (
            predictive_entropy - expected_entropy
        ).clamp_min(0)

        segmentation = mean_probability.argmax(dim=0)

        return {
            "segmentation": segmentation.cpu().numpy(),
            "probabilities": mean_probability.cpu().numpy(),
            "variance": variance.mean(dim=0).cpu().numpy(),
            "entropy": predictive_entropy.cpu().numpy(),
            "mutual_information": mutual_information.cpu().numpy(),
        }
