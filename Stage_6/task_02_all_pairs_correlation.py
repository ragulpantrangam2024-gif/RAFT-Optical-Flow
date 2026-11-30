
from pathlib import Path
import sys
import gc

import cv2
import numpy as np
import torch
import torch.nn.functional as F


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGE_6_DIR = PROJECT_ROOT / "Stage_6"

TASK_1_SCRIPT_DIR = STAGE_6_DIR
CHECKPOINT_PATH = (
    STAGE_6_DIR
    / "results"
    / "Task 1"
    / "checkpoints"
    / "feature_encoder_initial.pth"
)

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
    STAGE_6_DIR
    / "results"
    / "Task 2"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

NUM_PYRAMID_LEVELS = 4
FEATURE_DIM = 256
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

sys.path.insert(0, str(TASK_1_SCRIPT_DIR))

from task_01_feature_encoder import BasicEncoder


# ============================================================
# MODEL LOADING
# ============================================================

def load_feature_encoder():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Task 1 checkpoint not found: {CHECKPOINT_PATH}"
        )

    model = BasicEncoder(
        output_dim=FEATURE_DIM
    ).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
    )

    if "model_state_dict" not in checkpoint:
        raise ValueError(
            "Expected model_state_dict in Task 1 checkpoint."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("\nFEATURE ENCODER LOADED")
    print(f"Device: {DEVICE}")
    print(f"Feature channels: {FEATURE_DIM}")
    print(f"Parameters: {total_parameters:,}")

    return model


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(path):

    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {path}"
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


def load_pair(image1_path, image2_path):

    image1, tensor1 = load_image(image1_path)
    image2, tensor2 = load_image(image2_path)

    if image1.shape[:2] != image2.shape[:2]:
        raise ValueError(
            "Input images must have matching dimensions."
        )

    return image1, image2, tensor1, tensor2


# ============================================================
# ALL-PAIRS CORRELATION
# ============================================================

def compute_all_pairs_correlation(
    fmap1,
    fmap2,
):

    batch_size, channels, height, width = fmap1.shape

    if fmap1.shape != fmap2.shape:
        raise ValueError(
            "Feature maps must have identical dimensions."
        )

    # Flatten spatial dimensions.
    # [B, C, H, W] -> [B, C, H*W]
    fmap1_flat = fmap1.reshape(
        batch_size,
        channels,
        height * width,
    )

    fmap2_flat = fmap2.reshape(
        batch_size,
        channels,
        height * width,
    )

    # Transpose first feature map:
    # [B, C, N] -> [B, N, C]
    fmap1_flat = fmap1_flat.transpose(1, 2)

    # All-pairs dot-product correlation.
    correlation = torch.matmul(
        fmap1_flat,
        fmap2_flat,
    )

    # RAFT correlation scaling.
    correlation = correlation / np.sqrt(channels)

    # [B, N, N] -> [B, H1, W1, H2, W2]
    correlation = correlation.reshape(
        batch_size,
        height,
        width,
        height,
        width,
    )

    return correlation


# ============================================================
# CORRELATION PYRAMID
# ============================================================

def build_correlation_pyramid(
    correlation,
    num_levels=4,
):

    batch_size, h1, w1, h2, w2 = correlation.shape

    # Each source location becomes an independent batch item.
    correlation = correlation.reshape(
        batch_size * h1 * w1,
        1,
        h2,
        w2,
    )

    pyramid = [correlation.reshape(
        batch_size, h1, w1, h2, w2
    )]

    for level in range(1, num_levels):

        if correlation.shape[-2] < 2 or correlation.shape[-1] < 2:
            raise ValueError(
                "Feature grid is too small for the requested "
                f"number of pyramid levels. Stopped at level {level}."
            )

        correlation = F.avg_pool2d(
            correlation,
            kernel_size=2,
            stride=2,
        )

        new_h, new_w = correlation.shape[-2:]

        pyramid.append(
            correlation.reshape(
                batch_size,
                h1,
                w1,
                new_h,
                new_w,
            )
        )

    return pyramid


# ============================================================
# VISUALIZATION
# ============================================================

def normalize_for_display(array):

    array = array.astype(np.float32)

    low = np.percentile(array, 1)
    high = np.percentile(array, 99)

    if high <= low:
        high = low + 1e-6

    array = np.clip(
        (array - low) / (high - low),
        0,
        1,
    )

    return (array * 255).astype(np.uint8)


def save_base_correlation_visualization(
    correlation,
    output_directory,
):

    # Average over batch, then flatten source and target positions.
    matrix = correlation[0].reshape(
        correlation.shape[1] * correlation.shape[2],
        correlation.shape[3] * correlation.shape[4],
    )

    # Downsample only for visualization.
    matrix_np = matrix.detach().cpu().numpy()

    preview = cv2.resize(
        matrix_np,
        (1200, 1200),
        interpolation=cv2.INTER_AREA,
    )

    preview = normalize_for_display(preview)

    heatmap = cv2.applyColorMap(
        preview,
        cv2.COLORMAP_TURBO,
    )

    cv2.imwrite(
        str(output_directory / "base_correlation_matrix.png"),
        heatmap,
    )

    del matrix_np, preview, heatmap


def save_selected_query_maps(
    pyramid,
    output_directory,
):

    batch_size, h1, w1 = pyramid[0].shape[:3]

    selected_positions = {
        "top_left": (h1 // 4, w1 // 4),
        "center": (h1 // 2, w1 // 2),
        "bottom_right": (3 * h1 // 4, 3 * w1 // 4),
    }

    selected_arrays = {}

    for name, (query_y, query_x) in selected_positions.items():

        for level, corr_level in enumerate(pyramid):

            # Correlation map for one source-image location.
            query_map = corr_level[
                0, query_y, query_x
            ].detach().cpu().numpy()

            selected_arrays[
                f"{name}_level_{level}"
            ] = query_map

            display = normalize_for_display(query_map)

            display = cv2.resize(
               display,
               (w1 * 4, h1 * 4),
               interpolation=cv2.INTER_CUBIC,
            ) 

            heatmap = cv2.applyColorMap(
                display,
                cv2.COLORMAP_TURBO,
            )

            cv2.imwrite(
                str(
                    output_directory
                    / f"{name}_correlation_level_{level}.png"
                ),
                heatmap,
            )

    np.savez_compressed(
        output_directory / "selected_correlation_maps.npz",
        **selected_arrays,
    )


# ============================================================
# STATISTICS
# ============================================================

def calculate_level_statistics(pyramid):

    statistics = []

    for level, corr in enumerate(pyramid):

        corr_min = corr.min().item()
        corr_max = corr.max().item()
        corr_mean = corr.mean().item()
        corr_std = corr.std().item()

        statistics.append({
            "level": level,
            "shape": tuple(corr.shape),
            "minimum": corr_min,
            "maximum": corr_max,
            "mean": corr_mean,
            "std": corr_std,
        })

    return statistics


def save_summary(
    dataset_name,
    image1,
    fmap1,
    fmap2,
    pyramid,
    statistics,
    output_directory,
):

    summary = [
        f"Dataset: {dataset_name}",
        f"Device: {DEVICE}",
        f"Input image 1: {image1.shape}",
        f"Feature map 1: {tuple(fmap1.shape)}",
        f"Feature map 2: {tuple(fmap2.shape)}",
        f"Feature channels: {fmap1.shape[1]}",
        "",
        "ALL-PAIRS CORRELATION",
        f"Base correlation shape: {tuple(pyramid[0].shape)}",
        f"Total correlation values: {pyramid[0].numel():,}",
        f"Correlation scaling: 1/sqrt({fmap1.shape[1]})",
        "",
        "CORRELATION PYRAMID",
    ]

    for item in statistics:

        summary.extend([
            f"Level: {item['level']}",
            f"Shape: {item['shape']}",
            f"Minimum: {item['minimum']:.8f}",
            f"Maximum: {item['maximum']:.8f}",
            f"Mean: {item['mean']:.8f}",
            f"Standard deviation: {item['std']:.8f}",
            "",
        ])

    summary.extend([
        "Pyramid levels: " + str(len(pyramid)),
        "Status: All-pairs correlation and pyramid generated successfully.",
        "Note: Full correlation tensors are not saved to avoid large files.",
    ])

    with open(
        output_directory / "correlation_summary.txt",
        "w",
        encoding="utf-8",
    ) as file:

        file.write("\n".join(summary))

    print("\nCORRELATION SUMMARY")

    for line in summary:
        print(line)


# ============================================================
# PROCESS DATASET
# ============================================================

def process_dataset(
    model,
    dataset_name,
    image1_path,
    image2_path,
):

    print("\n" + "=" * 65)
    print(f"PROCESSING {dataset_name}")
    print("=" * 65)

    output_directory = OUTPUT_ROOT / dataset_name

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    image1, image2, tensor1, tensor2 = load_pair(
        image1_path,
        image2_path,
    )

    print(f"Input image shape: {image1.shape}")

    with torch.no_grad():

        fmap1, fmap2 = model(
            tensor1,
            tensor2,
        )

        print(f"Feature map 1: {tuple(fmap1.shape)}")
        print(f"Feature map 2: {tuple(fmap2.shape)}")

        print("\nComputing all-pairs correlation...")

        correlation = compute_all_pairs_correlation(
            fmap1,
            fmap2,
        )

        print(
            "Base correlation shape:",
            tuple(correlation.shape),
        )

        print(
            "Total correlation values:",
            f"{correlation.numel():,}",
        )

        print("\nBuilding correlation pyramid...")

        pyramid = build_correlation_pyramid(
            correlation,
            NUM_PYRAMID_LEVELS,
        )

        statistics = calculate_level_statistics(
            pyramid
        )

        save_base_correlation_visualization(
            correlation,
            output_directory,
        )

        save_selected_query_maps(
            pyramid,
            output_directory,
        )

        save_summary(
            dataset_name,
            image1,
            fmap1,
            fmap2,
            pyramid,
            statistics,
            output_directory,
        )

    # Release memory before processing the next dataset.
    del correlation, pyramid, fmap1, fmap2
    del tensor1, tensor2

    gc.collect()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("STAGE 6 - TASK 2: ALL-PAIRS CORRELATION VOLUME")
    print("=" * 65)

    print(f"Device: {DEVICE}")
    print(f"Correlation pyramid levels: {NUM_PYRAMID_LEVELS}")

    model = load_feature_encoder()

    # KITTI sample pair.
    process_dataset(
        model,
        "KITTI",
        KITTI_IMAGE_ROOT / "000000_10.png",
        KITTI_IMAGE_ROOT / "000000_11.png",
    )

    # Sintel sample pair.
    process_dataset(
        model,
        "Sintel",
        SINTEL_IMAGE_ROOT / "alley_1" / "frame_0001.png",
        SINTEL_IMAGE_ROOT / "alley_1" / "frame_0002.png",
    )

    print("\n" + "=" * 65)
    print("TASK 2 COMPLETED")
    print(f"Results saved to: {OUTPUT_ROOT}")
    print("=" * 65)


if __name__ == "__main__":
    main()
