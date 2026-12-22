
import numpy as np


MODALITIES = ["t1n", "t1c", "t2w", "t2f"]


def normalize_modality(volume):
    """
    Z-score normalization using nonzero voxels only.
    Background voxels remain zero.
    """

    volume = np.asarray(volume, dtype=np.float32)

    if not np.isfinite(volume).all():
        volume = np.nan_to_num(
            volume,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

    mask = volume != 0

    if not np.any(mask):
        return volume

    values = volume[mask]

    mean = values.mean()
    std = values.std()

    if std > 0:
        volume[mask] = (values - mean) / max(std, 1e-8)

    return volume


def get_foreground_bbox(volumes):
    """
    Calculate common foreground bounding box
    across all MRI modalities.
    """

    foreground = np.zeros(
        volumes[0].shape,
        dtype=bool,
    )

    for volume in volumes:
        foreground |= volume != 0

    if not foreground.any():
        raise ValueError("No foreground voxels found in MRI.")

    coordinates = np.where(foreground)

    bbox = []

    for axis in range(3):
        start = int(coordinates[axis].min())
        end = int(coordinates[axis].max()) + 1
        bbox.append(slice(start, end))

    return tuple(bbox)


def preprocess_arrays(modalities, segmentation=None):
    """
    Preprocess four BraTS MRI modalities.

    modalities:
        Dictionary containing t1n, t1c, t2w, t2f arrays.

    Returns:
        image: (4, D, H, W), float32
        segmentation: (D, H, W), uint8 (if provided)
    """

    volumes = []

    for modality in MODALITIES:

        if modality not in modalities:
            raise ValueError(
                f"Missing MRI modality: {modality}"
            )

        volume = np.asarray(
            modalities[modality],
            dtype=np.float32,
        )

        volumes.append(normalize_modality(volume))

    shapes = [volume.shape for volume in volumes]

    if len(set(shapes)) != 1:
        raise ValueError(
            f"MRI modality shapes do not match: {shapes}"
        )

    bbox = get_foreground_bbox(volumes)

    cropped_volumes = [
        volume[bbox]
        for volume in volumes
    ]

    image = np.stack(
        cropped_volumes,
        axis=0,
    ).astype(np.float32)

    if segmentation is None:
        return image

    segmentation = np.asarray(segmentation)

    if segmentation.shape != shapes[0]:
        raise ValueError(
            "Segmentation shape does not match MRI modalities."
        )

    cropped_segmentation = segmentation[bbox].astype(np.uint8)

    return image, cropped_segmentation
