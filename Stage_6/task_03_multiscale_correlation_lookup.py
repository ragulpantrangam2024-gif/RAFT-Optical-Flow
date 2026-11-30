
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
    / "Task 3"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

FEATURE_DIM = 256
NUM_LEVELS = 4
RADIUS = 4
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

sys.path.insert(0, str(STAGE_6_DIR))
from task_01_feature_encoder import BasicEncoder


# ============================================================
# FEATURE ENCODER
# ============================================================

def load_feature_encoder():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    model = BasicEncoder(
        output_dim=FEATURE_DIM
    ).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("\nFeature encoder loaded.")
    print(f"Device: {DEVICE}")
    print(
        "Parameters:",
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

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

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

    tensor = torch.from_numpy(
        rgb.copy()
    ).float()

    tensor = tensor.permute(2, 0, 1)
    tensor = tensor.unsqueeze(0) / 255.0

    return image, tensor.to(DEVICE)


def load_image_pair(path1, path2):

    image1, tensor1 = load_image(path1)
    image2, tensor2 = load_image(path2)

    if image1.shape[:2] != image2.shape[:2]:
        raise ValueError(
            "Input image dimensions do not match."
        )

    return image1, image2, tensor1, tensor2


# ============================================================
# ALL-PAIRS CORRELATION
# ============================================================

def compute_all_pairs_correlation(fmap1, fmap2):

    batch, channels, height, width = fmap1.shape

    fmap1_flat = fmap1.reshape(
        batch,
        channels,
        height * width,
    ).transpose(1, 2)

    fmap2_flat = fmap2.reshape(
        batch,
        channels,
        height * width,
    )

    correlation = torch.matmul(
        fmap1_flat,
        fmap2_flat,
    )

    correlation = correlation / np.sqrt(channels)

    correlation = correlation.reshape(
        batch,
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
    num_levels=NUM_LEVELS,
):

    batch, h1, w1, h2, w2 = correlation.shape

    # Each source location becomes a separate batch item.
    correlation = correlation.reshape(
        batch * h1 * w1,
        1,
        h2,
        w2,
    )

    pyramid = [
        correlation.reshape(
            batch, h1, w1, h2, w2
        )
    ]

    for level in range(1, num_levels):

        if correlation.shape[-2] < 2 or correlation.shape[-1] < 2:
            raise ValueError(
                "Feature grid is too small for the requested pyramid."
            )

        correlation = F.avg_pool2d(
            correlation,
            kernel_size=2,
            stride=2,
        )

        new_h, new_w = correlation.shape[-2:]

        pyramid.append(
            correlation.reshape(
                batch,
                h1,
                w1,
                new_h,
                new_w,
            )
        )

    return pyramid


# ============================================================
# COORDINATE GRID
# ============================================================

def create_coordinate_grid(batch, height, width, device):

    y, x = torch.meshgrid(
        torch.arange(
            height,
            dtype=torch.float32,
            device=device,
        ),
        torch.arange(
            width,
            dtype=torch.float32,
            device=device,
        ),
        indexing="ij",
    )

    coords = torch.stack(
        [x, y],
        dim=0,
    )

    return coords.unsqueeze(0).repeat(
        batch, 1, 1, 1
    )


# ============================================================
# MULTI-SCALE CORRELATION LOOKUP
# ============================================================

def correlation_lookup(
    pyramid,
    target_coordinates,
    radius=RADIUS,
):

    batch, h1, w1 = target_coordinates.shape[0], \
                    target_coordinates.shape[2], \
                    target_coordinates.shape[3]

    # Number of samples in each local neighbourhood.
    neighborhood_size = 2 * radius + 1

    # Generate local offsets in (x, y) order.
    dy, dx = torch.meshgrid(
        torch.arange(
            -radius,
            radius + 1,
            dtype=torch.float32,
            device=target_coordinates.device,
        ),
        torch.arange(
            -radius,
            radius + 1,
            dtype=torch.float32,
            device=target_coordinates.device,
        ),
        indexing="ij",
    )

    offsets = torch.stack(
        [dx, dy],
        dim=-1,
    )

    offsets = offsets.reshape(
        1,
        neighborhood_size,
        neighborhood_size,
        2,
    )

    # Convert target coordinates from [B,2,H,W] to
    # [B*H*W,1,1,2].
    base_coords = target_coordinates.permute(
        0, 2, 3, 1
    ).reshape(
        batch * h1 * w1,
        1,
        1,
        2,
    )

    lookup_features = []

    for level, corr in enumerate(pyramid):

        # [B,H1,W1,H2,W2] -> [B*H1*W1,1,H2,W2]
        corr_height = corr.shape[-2]
        corr_width = corr.shape[-1]

        corr_map = corr.reshape(
            batch * h1 * w1,
            1,
            corr_height,
            corr_width,
        )

        # Target coordinates are divided by 2^level.
        coords_level = base_coords / (2 ** level)

        # Sample around each target coordinate.
        sample_coords = coords_level + offsets

        # Convert pixel coordinates to [-1,1] for grid_sample.
        grid_x = (
            2.0 * sample_coords[..., 0] / max(corr_width - 1, 1)
            - 1.0
        )

        grid_y = (
            2.0 * sample_coords[..., 1] / max(corr_height - 1, 1)
            - 1.0
        )

        normalized_grid = torch.stack(
            [grid_x, grid_y],
            dim=-1,
        )

        sampled = F.grid_sample(
            corr_map,
            normalized_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )

        # [B*H*W,1,K,K] -> [B,H,W,K*K]
        sampled = sampled.reshape(
            batch,
            h1,
            w1,
            neighborhood_size * neighborhood_size,
        )

        # [B,H,W,K*K] -> [B,K*K,H,W]
        sampled = sampled.permute(
            0, 3, 1, 2
        )

        lookup_features.append(sampled)

    # Concatenate all pyramid levels along channels.
    output = torch.cat(
        lookup_features,
        dim=1,
    )

    return output


# ============================================================
# VISUALIZATION HELPERS
# ============================================================

def normalize_for_display(array):

    array = array.astype(np.float32)

    low = np.percentile(array, 1)
    high = np.percentile(array, 99)

    if high <= low:
        high = low + 1e-6

    normalized = np.clip(
        (array - low) / (high - low),
        0,
        1,
    )

    return (normalized * 255).astype(np.uint8)


def save_lookup_visualizations(
    lookup,
    pyramid,
    output_directory,
):

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    lookup_np = lookup[0].detach().cpu().numpy()

    # Save complete lookup tensor.
    np.save(
        output_directory / "correlation_lookup_features.npy",
        lookup_np.astype(np.float32),
    )

    batch, channels, height, width = lookup.shape

    samples_per_level = (2 * RADIUS + 1) ** 2

    # Central offset in each 9x9 neighbourhood.
    center_index = samples_per_level // 2

    for level in range(NUM_LEVELS):

        channel_index = (
            level * samples_per_level + center_index
        )

        center_map = lookup_np[channel_index]

        native_map = normalize_for_display(center_map)

        cv2.imwrite(
            str(
                output_directory
                / f"center_lookup_level_{level}_native.png"
            ),
            native_map,
        )

        enlarged = cv2.resize(
            native_map,
            (width * 4, height * 4),
            interpolation=cv2.INTER_CUBIC,
        )

        heatmap = cv2.applyColorMap(
            enlarged,
            cv2.COLORMAP_TURBO,
        )

        cv2.imwrite(
            str(
                output_directory
                / f"center_lookup_level_{level}_enlarged.png"
            ),
            heatmap,
        )

    # Save local 9x9 neighbourhood maps for one central source point.
    query_y = height // 2
    query_x = width // 2

    local_maps = {}

    for level in range(NUM_LEVELS):

        start = level * samples_per_level
        end = start + samples_per_level

        local_values = lookup_np[
            start:end,
            query_y,
            query_x,
        ].reshape(
            2 * RADIUS + 1,
            2 * RADIUS + 1,
        )

        local_maps[f"level_{level}"] = local_values

        display = normalize_for_display(local_values)

        # Enlarge 9x9 map for easier inspection.
        enlarged = cv2.resize(
            display,
            (360, 360),
            interpolation=cv2.INTER_NEAREST,
        )

        heatmap = cv2.applyColorMap(
            enlarged,
            cv2.COLORMAP_TURBO,
        )

        cv2.imwrite(
            str(
                output_directory
                / f"local_neighborhood_level_{level}.png"
            ),
            heatmap,
        )

    np.savez_compressed(
        output_directory / "local_neighborhood_maps.npz",
        **local_maps,
    )

    del lookup_np


# ============================================================
# NUMERICAL VALIDATION
# ============================================================

def validate_lookup(
    lookup,
    pyramid,
    height,
    width,
):

    expected_channels = (
        NUM_LEVELS * (2 * RADIUS + 1) ** 2
    )

    expected_shape = (
        1,
        expected_channels,
        height,
        width,
    )

    if tuple(lookup.shape) != expected_shape:
        raise AssertionError(
            f"Unexpected lookup shape: {tuple(lookup.shape)}; "
            f"expected {expected_shape}"
        )

    if not torch.isfinite(lookup).all():
        raise AssertionError(
            "Lookup output contains NaN or infinite values."
        )

    # Verify that the central offset at level zero corresponds
    # to the source location's zero-displacement correlation.
    center_index = (2 * RADIUS + 1) ** 2 // 2

    center_lookup = lookup[
        0,
        center_index,
    ]

    base_correlation = pyramid[0][0]

    diagonal = torch.stack([
        base_correlation[y, x, y, x]
        for y in range(height)
        for x in range(width)
    ]).reshape(height, width)

    max_center_difference = (
        center_lookup - diagonal
    ).abs().max().item()

    return expected_channels, max_center_difference


# ============================================================
# SUMMARY
# ============================================================

def save_summary(
    dataset_name,
    image,
    fmap1,
    fmap2,
    pyramid,
    lookup,
    max_center_difference,
    output_directory,
):

    values_per_level = (
        2 * RADIUS + 1
    ) ** 2

    summary = [
        f"Dataset: {dataset_name}",
        f"Device: {DEVICE}",
        f"Input image shape: {image.shape}",
        f"Feature map 1 shape: {tuple(fmap1.shape)}",
        f"Feature map 2 shape: {tuple(fmap2.shape)}",
        "",
        "CORRELATION LOOKUP CONFIGURATION",
        f"Correlation pyramid levels: {NUM_LEVELS}",
        f"Neighborhood radius: {RADIUS}",
        f"Neighborhood size: {2 * RADIUS + 1} x {2 * RADIUS + 1}",
        f"Values per level: {values_per_level}",
        f"Total lookup channels: {NUM_LEVELS * values_per_level}",
        "",
        "LOOKUP OUTPUT",
        f"Output shape: {tuple(lookup.shape)}",
        f"Mean: {lookup.mean().item():.8f}",
        f"Standard deviation: {lookup.std().item():.8f}",
        f"Minimum: {lookup.min().item():.8f}",
        f"Maximum: {lookup.max().item():.8f}",
        f"Finite values: {torch.isfinite(lookup).all().item()}",
        "",
        "NUMERICAL VALIDATION",
        "Zero-displacement center lookup compared with correlation diagonal.",
        f"Maximum absolute difference: {max_center_difference:.10f}",
        "",
        "Status: Multi-scale correlation lookup completed.",
        "Note: Feature encoder is randomly initialized.",
    ]

    with open(
        output_directory / "lookup_summary.txt",
        "w",
        encoding="utf-8",
    ) as file:

        file.write("\n".join(summary))

    print("\n".join(summary))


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

    image1, image2, tensor1, tensor2 = load_image_pair(
        image1_path,
        image2_path,
    )

    with torch.no_grad():

        fmap1, fmap2 = model(
            tensor1,
            tensor2,
        )

        batch, channels, height, width = fmap1.shape

        print(f"Feature map shape: {tuple(fmap1.shape)}")

        print("\nComputing all-pairs correlation...")

        correlation = compute_all_pairs_correlation(
            fmap1,
            fmap2,
        )

        print(
            "Base correlation shape:",
            tuple(correlation.shape),
        )

        print("\nBuilding correlation pyramid...")

        pyramid = build_correlation_pyramid(
            correlation,
            NUM_LEVELS,
        )

        for level, corr in enumerate(pyramid):

            print(
                f"Level {level}: {tuple(corr.shape)}"
            )

        # Initial coordinates represent zero flow:
        # every source location starts at the same target location.
        target_coordinates = create_coordinate_grid(
            batch,
            height,
            width,
            DEVICE,
        )

        print("\nPerforming multi-scale correlation lookup...")

        lookup = correlation_lookup(
            pyramid,
            target_coordinates,
            RADIUS,
        )

        print(
            "Lookup output shape:",
            tuple(lookup.shape),
        )

        expected_channels, max_difference = validate_lookup(
            lookup,
            pyramid,
            height,
            width,
        )

        print(
            f"Expected channels: {expected_channels}"
        )

        print(
            "Maximum center lookup difference:",
            f"{max_difference:.10f}",
        )

        save_lookup_visualizations(
            lookup,
            pyramid,
            output_directory,
        )

        save_summary(
            dataset_name,
            image1,
            fmap1,
            fmap2,
            pyramid,
            lookup,
            max_difference,
            output_directory,
        )

    del correlation, pyramid, lookup
    del fmap1, fmap2, tensor1, tensor2

    gc.collect()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("STAGE 6 - TASK 3: MULTI-SCALE CORRELATION LOOKUP")
    print("=" * 65)

    print(f"Device: {DEVICE}")
    print(f"Pyramid levels: {NUM_LEVELS}")
    print(f"Neighborhood radius: {RADIUS}")
    print(
        "Values per level:",
        (2 * RADIUS + 1) ** 2,
    )
    print(
        "Total output channels:",
        NUM_LEVELS * (2 * RADIUS + 1) ** 2,
    )

    model = load_feature_encoder()

    process_dataset(
        model,
        "KITTI",
        KITTI_IMAGE_ROOT / "000000_10.png",
        KITTI_IMAGE_ROOT / "000000_11.png",
    )

    process_dataset(
        model,
        "Sintel",
        SINTEL_IMAGE_ROOT / "alley_1" / "frame_0001.png",
        SINTEL_IMAGE_ROOT / "alley_1" / "frame_0002.png",
    )

    print("\n" + "=" * 65)
    print("TASK 3 COMPLETED")
    print(f"Results saved to: {OUTPUT_ROOT}")
    print("=" * 65)


if __name__ == "__main__":
    main()
