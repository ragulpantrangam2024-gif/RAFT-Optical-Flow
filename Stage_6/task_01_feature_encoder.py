
from pathlib import Path
import random

import cv2
import numpy as np
import torch
import torch.nn as nn


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

KITTI_IMAGE_ROOT = (
    PROJECT_ROOT
    / "KITTI_Optical_Flow_2025"
    / "data_scene_flow"
    / "training"
    / "image_2"
)

SINTEL_IMAGE_ROOT = (
    PROJECT_ROOT
    / "MPI-Sintel-training_images"
    / "training"
    / "final"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "Stage_6"
    / "results"
    / "Task 1"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEED = 42
OUTPUT_CHANNELS = 256


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# RESIDUAL BLOCK
# ============================================================

class ResidualBlock(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):

        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )

        self.norm1 = nn.InstanceNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        self.norm2 = nn.InstanceNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:

            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.InstanceNorm2d(out_channels),
            )

        else:
            self.downsample = None

    def forward(self, x):

        identity = x

        out = self.conv1(x)
        out = self.norm1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.norm2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)

        return out


# ============================================================
# RAFT BASIC FEATURE ENCODER
# ============================================================

class BasicEncoder(nn.Module):

    def __init__(self, output_dim=256):

        super().__init__()

        # Initial convolution: 3 -> 64 channels, stride 2.
        self.conv1 = nn.Conv2d(
            3,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )

        self.norm1 = nn.InstanceNorm2d(64)

        self.relu = nn.ReLU(inplace=True)

        # Residual stage 1: 64 channels.
        self.layer1 = self._make_layer(
            64, 64, stride=1
        )

        # Residual stage 2: 96 channels, stride 2.
        self.layer2 = self._make_layer(
            64, 96, stride=2
        )

        # Residual stage 3: 128 channels, stride 2.
        self.layer3 = self._make_layer(
            96, 128, stride=2
        )

        # Final projection to 256 feature channels.
        self.conv2 = nn.Conv2d(
            128,
            output_dim,
            kernel_size=1,
            padding=0,
        )

    @staticmethod
    def _make_layer(in_channels, out_channels, stride):

        return ResidualBlock(
            in_channels,
            out_channels,
            stride=stride,
        )

    def forward(self, image1, image2):

        # Shared feature encoder:
        # Both images pass through exactly the same weights.
        batch_size = image1.shape[0]

        images = torch.cat(
            [image1, image2],
            dim=0,
        )

        x = self.conv1(images)
        x = self.norm1(x)
        x = self.relu(x)

        feature1 = self.layer1(x)
        feature2 = self.layer2(feature1)
        feature3 = self.layer3(feature2)

        features = self.conv2(feature3)

        # Separate the feature maps of the two images.
        fmap1, fmap2 = torch.split(
            features,
            [batch_size, batch_size],
            dim=0,
        )

        return fmap1, fmap2


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {image_path}"
        )

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

    tensor = torch.from_numpy(
        image_rgb.copy()
    ).float()

    tensor = tensor.permute(2, 0, 1)
    tensor = tensor.unsqueeze(0) / 255.0

    return image, tensor.to(DEVICE)


def load_image_pair(image1_path, image2_path):

    image1, tensor1 = load_image(image1_path)
    image2, tensor2 = load_image(image2_path)

    if image1.shape[:2] != image2.shape[:2]:
        raise ValueError(
            "Image dimensions must match."
        )

    return image1, image2, tensor1, tensor2


# ============================================================
# FEATURE MAP VISUALIZATION
# ============================================================

def normalize_feature_map(feature_map):

    feature_map = feature_map.astype(np.float32)

    feature_map = cv2.normalize(
        feature_map,
        None,
        0,
        255,
        cv2.NORM_MINMAX,
    )

    return feature_map.astype(np.uint8)


def save_feature_visualizations(
    fmap1,
    fmap2,
    dataset_name,
):

    output_directory = OUTPUT_ROOT / dataset_name
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Convert feature maps to NumPy.
    fmap1 = fmap1[0].detach().cpu().numpy()
    fmap2 = fmap2[0].detach().cpu().numpy()

    # Save complete feature tensors.
    np.savez_compressed(
        output_directory / "feature_maps.npz",
        feature_map_1=fmap1,
        feature_map_2=fmap2,
    )

    # Mean absolute activation across all channels.
    mean1 = np.mean(np.abs(fmap1), axis=0)
    mean2 = np.mean(np.abs(fmap2), axis=0)

    mean1 = normalize_feature_map(mean1)
    mean2 = normalize_feature_map(mean2)

    heatmap1 = cv2.applyColorMap(
        mean1,
        cv2.COLORMAP_TURBO,
    )

    heatmap2 = cv2.applyColorMap(
        mean2,
        cv2.COLORMAP_TURBO,
    )

    cv2.imwrite(
        str(output_directory / "feature_activation_image_1.png"),
        heatmap1,
    )

    cv2.imwrite(
        str(output_directory / "feature_activation_image_2.png"),
        heatmap2,
    )

    # Save selected individual channels.
    selected_channels = [0, 16, 64, 128, 192, 255]

    for channel in selected_channels:

        channel1 = normalize_feature_map(
            fmap1[channel]
        )

        channel2 = normalize_feature_map(
            fmap2[channel]
        )

        cv2.imwrite(
            str(
                output_directory
                / f"image_1_channel_{channel}.png"
            ),
            channel1,
        )

        cv2.imwrite(
            str(
                output_directory
                / f"image_2_channel_{channel}.png"
            ),
            channel2,
        )

    # Save feature statistics.
    summary = [
        f"Dataset: {dataset_name}",
        f"Feature map 1 shape: {fmap1.shape}",
        f"Feature map 2 shape: {fmap2.shape}",
        f"Number of feature channels: {fmap1.shape[0]}",
        f"Feature map 1 mean: {fmap1.mean():.8f}",
        f"Feature map 1 std: {fmap1.std():.8f}",
        f"Feature map 2 mean: {fmap2.mean():.8f}",
        f"Feature map 2 std: {fmap2.std():.8f}",
        f"Feature map 1 min: {fmap1.min():.8f}",
        f"Feature map 1 max: {fmap1.max():.8f}",
        f"Feature map 2 min: {fmap2.min():.8f}",
        f"Feature map 2 max: {fmap2.max():.8f}",
    ]

    with open(
        output_directory / "feature_encoder_summary.txt",
        "w",
        encoding="utf-8",
    ) as file:

        file.write("\n".join(summary))

    print(f"\n{dataset_name} feature extraction completed.")

    for line in summary:
        print(line)


# ============================================================
# MODEL VALIDATION
# ============================================================

def validate_encoder(model):

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\nMODEL ARCHITECTURE")
    print("-" * 55)

    print(model)

    print("\nMODEL PARAMETERS")
    print(f"Total parameters: {total_parameters:,}")
    print(f"Trainable parameters: {trainable_parameters:,}")

    return total_parameters


# ============================================================
# PROCESS DATASET
# ============================================================

def process_dataset(
    model,
    dataset_name,
    image1_path,
    image2_path,
):

    print("\n" + "=" * 60)
    print(f"PROCESSING {dataset_name}")
    print("=" * 60)

    image1, image2, tensor1, tensor2 = load_image_pair(
        image1_path,
        image2_path,
    )

    print(f"Input image 1: {image1.shape}")
    print(f"Input image 2: {image2.shape}")

    with torch.no_grad():

        fmap1, fmap2 = model(
            tensor1,
            tensor2,
        )

    print(f"Feature map 1: {tuple(fmap1.shape)}")
    print(f"Feature map 2: {tuple(fmap2.shape)}")

    expected_channels = OUTPUT_CHANNELS

    assert fmap1.shape[1] == expected_channels
    assert fmap2.shape[1] == expected_channels

    assert fmap1.shape == fmap2.shape

    # The encoder should reduce spatial dimensions by approximately 8.
    print(
        "Spatial downsampling factor:",
        image1.shape[1] / fmap1.shape[-1],
        "x",
        image1.shape[0] / fmap1.shape[-2],
    )

    save_feature_visualizations(
        fmap1,
        fmap2,
        dataset_name,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("STAGE 6 - TASK 1: RAFT FEATURE ENCODER")
    print("=" * 65)

    print(f"Device: {DEVICE}")

    # --------------------------------------------------------
    # Create encoder
    # --------------------------------------------------------

    model = BasicEncoder(
        output_dim=OUTPUT_CHANNELS
    ).to(DEVICE)

    model.eval()

    total_parameters = validate_encoder(model)

    # Save initial architecture checkpoint.
    checkpoint_directory = OUTPUT_ROOT / "checkpoints"
    checkpoint_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "output_channels": OUTPUT_CHANNELS,
            "architecture": "RAFT BasicEncoder",
            "randomly_initialized": True,
        },
        checkpoint_directory / "feature_encoder_initial.pth",
    )

    # --------------------------------------------------------
    # KITTI image pair
    # --------------------------------------------------------

    kitti_image1 = KITTI_IMAGE_ROOT / "000000_10.png"
    kitti_image2 = KITTI_IMAGE_ROOT / "000000_11.png"

    process_dataset(
        model,
        "KITTI",
        kitti_image1,
        kitti_image2,
    )

    # --------------------------------------------------------
    # Sintel image pair
    # --------------------------------------------------------

    sintel_image1 = (
        SINTEL_IMAGE_ROOT
        / "alley_1"
        / "frame_0001.png"
    )

    sintel_image2 = (
        SINTEL_IMAGE_ROOT
        / "alley_1"
        / "frame_0002.png"
    )

    process_dataset(
        model,
        "Sintel",
        sintel_image1,
        sintel_image2,
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    summary = [
        "STAGE 6 TASK 1 - RAFT FEATURE ENCODER",
        "",
        "Architecture: RAFT BasicEncoder-style implementation",
        f"Device: {DEVICE}",
        f"Output channels: {OUTPUT_CHANNELS}",
        f"Total parameters: {total_parameters:,}",
        "Normalization: InstanceNorm2d",
        "Residual stages: 64, 96, 128 channels",
        "Spatial downsampling: approximately 8x",
        "Shared weights: Yes",
        "Pretrained weights: No",
        "Initialization: Random",
        "",
        "Datasets tested: KITTI and MPI-Sintel",
        "Status: Feature extraction and shape validation completed",
    ]

    with open(
        OUTPUT_ROOT / "task_1_final_summary.txt",
        "w",
        encoding="utf-8",
    ) as file:

        file.write("\n".join(summary))

    print("\n" + "=" * 65)
    print("TASK 1 COMPLETED")
    print(f"Results saved to: {OUTPUT_ROOT}")
    print("=" * 65)


if __name__ == "__main__":
    main()
