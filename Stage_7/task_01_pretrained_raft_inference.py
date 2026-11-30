
from pathlib import Path
import time
import gc

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from torchvision.models.optical_flow import (
    raft_large,
    Raft_Large_Weights
)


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
    / "Stage_7"
    / "results"
    / "Task 1"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

WEIGHTS = Raft_Large_Weights.C_T_SKHT_V2

torch.manual_seed(42)
np.random.seed(42)


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(path):

    image_bgr = cv2.imread(str(path))

    if image_bgr is None:
        raise FileNotFoundError(
            f"Could not load image: {path}"
        )

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    image_tensor = torch.from_numpy(
        image_rgb.copy()
    )

    image_tensor = image_tensor.permute(2, 0, 1)
    image_tensor = image_tensor.unsqueeze(0)

    return image_bgr, image_tensor


# ============================================================
# INPUT PADDING
# ============================================================

def pad_to_multiple_of_8(image1, image2):

    height, width = image1.shape[-2:]

    pad_height = (8 - height % 8) % 8
    pad_width = (8 - width % 8) % 8

    padding = (
        0,
        pad_width,
        0,
        pad_height
    )

    image1 = F.pad(
        image1,
        padding,
        mode="replicate"
    )

    image2 = F.pad(
        image2,
        padding,
        mode="replicate"
    )

    return image1, image2, pad_height, pad_width


# ============================================================
# FLOW VISUALIZATION
# ============================================================

def flow_to_color(flow):

    magnitude, angle = cv2.cartToPolar(
        flow[..., 0],
        flow[..., 1],
        angleInDegrees=True
    )

    hsv = np.zeros(
        (flow.shape[0], flow.shape[1], 3),
        dtype=np.uint8
    )

    hsv[..., 0] = (
        angle / 2
    ).astype(np.uint8)

    hsv[..., 1] = 255

    max_magnitude = np.percentile(
        magnitude,
        99
    )

    if max_magnitude > 0:

        hsv[..., 2] = np.clip(
            magnitude / max_magnitude * 255,
            0,
            255
        ).astype(np.uint8)

    return cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2BGR
    )


def save_magnitude_map(flow, output_path):

    magnitude = np.linalg.norm(
        flow,
        axis=2
    )

    display_max = np.percentile(
        magnitude,
        99
    )

    if display_max <= 0:
        display_max = 1.0

    normalized = np.clip(
        magnitude / display_max * 255,
        0,
        255
    ).astype(np.uint8)

    color_map = cv2.applyColorMap(
        normalized,
        cv2.COLORMAP_TURBO
    )

    cv2.imwrite(
        str(output_path),
        color_map
    )

    return magnitude


# ============================================================
# MODEL LOADING
# ============================================================

def load_model():

    print("\nLoading pretrained RAFT Large...")
    print(f"Weights: {WEIGHTS}")
    print(f"Device: {DEVICE}")

    model = raft_large(
        weights=WEIGHTS,
        progress=True
    )

    model = model.to(DEVICE)
    model.eval()

    transforms = WEIGHTS.transforms()

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        f"Model parameters: {total_parameters:,}"
    )

    return model, transforms


# ============================================================
# DATASET PROCESSING
# ============================================================

def process_dataset(
    model,
    transforms,
    dataset_name,
    image1_path,
    image2_path
):

    print("\n" + "=" * 70)
    print(f"PROCESSING {dataset_name}")
    print("=" * 70)

    output_dir = OUTPUT_ROOT / dataset_name

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load original images.
    image1_bgr, image1 = load_image(image1_path)
    image2_bgr, image2 = load_image(image2_path)

    if image1.shape != image2.shape:
        raise ValueError(
            "Input image dimensions do not match."
        )

    original_height = image1.shape[-2]
    original_width = image1.shape[-1]

    print(
        f"Original resolution: "
        f"{original_width} x {original_height}"
    )

    # Pad dimensions to multiples of eight.
    image1, image2, pad_h, pad_w = pad_to_multiple_of_8(
        image1,
        image2
    )

    padded_height = image1.shape[-2]
    padded_width = image1.shape[-1]

    print(
        f"Padded resolution: "
        f"{padded_width} x {padded_height}"
    )

    print(
        f"Padding: right={pad_w}, bottom={pad_h}"
    )

    # Apply the official pretrained-weight transforms.
    image1, image2 = transforms(
        image1,
        image2
    )

    image1 = image1.to(DEVICE)
    image2 = image2.to(DEVICE)

    # ========================================================
    # RAFT INFERENCE
    # ========================================================

    print("\nRunning pretrained RAFT inference...")

    start_time = time.perf_counter()

    with torch.inference_mode():

        flow_predictions = model(
            image1,
            image2
        )

    inference_time = (
        time.perf_counter() - start_time
    )

    print(
        f"Number of flow predictions: "
        f"{len(flow_predictions)}"
    )

    # Torchvision RAFT returns a list of iterative predictions.
    # Save the final prediction.
    final_flow = flow_predictions[-1]

    # Remove padding.
    final_flow = final_flow[
        :,
        :,
        :original_height,
        :original_width
    ]

    final_flow_np = (
        final_flow[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )

    # ========================================================
    # VALIDATION
    # ========================================================

    expected_shape = (
        original_height,
        original_width,
        2
    )

    if final_flow_np.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected flow shape: {final_flow_np.shape}"
        )

    if not np.isfinite(final_flow_np).all():
        raise RuntimeError(
            "Flow contains NaN or infinite values."
        )

    magnitude = np.linalg.norm(
        final_flow_np,
        axis=2
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    flow_color = flow_to_color(
        final_flow_np
    )

    np.save(
        output_dir / "final_flow.npy",
        final_flow_np
    )

    np.save(
        output_dir / "final_magnitude.npy",
        magnitude
    )

    cv2.imwrite(
        str(output_dir / "final_flow_color.png"),
        flow_color
    )

    save_magnitude_map(
        final_flow_np,
        output_dir / "final_magnitude.png"
    )

    overlay = cv2.addWeighted(
        image1_bgr,
        0.55,
        flow_color,
        0.45,
        0
    )

    cv2.imwrite(
        str(output_dir / "final_flow_overlay.png"),
        overlay
    )

    # Save input image pair for reference.
    cv2.imwrite(
        str(output_dir / "input_frame_1.png"),
        image1_bgr
    )

    cv2.imwrite(
        str(output_dir / "input_frame_2.png"),
        image2_bgr
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    summary = [
        "STAGE 7 - TASK 1: PRETRAINED RAFT INFERENCE",
        "=" * 55,
        f"Dataset: {dataset_name}",
        f"Model: RAFT Large",
        f"Weights: {WEIGHTS}",
        f"Device: {DEVICE}",
        f"Original resolution: {original_width} x {original_height}",
        f"Padded resolution: {padded_width} x {padded_height}",
        f"Padding right: {pad_w}",
        f"Padding bottom: {pad_h}",
        f"Flow prediction count: {len(flow_predictions)}",
        f"Inference time: {inference_time:.6f} seconds",
        "",
        "FINAL FLOW RESULTS",
        f"Flow shape: {final_flow_np.shape}",
        f"Mean magnitude: {magnitude.mean():.8f}",
        f"Median magnitude: {np.median(magnitude):.8f}",
        f"Maximum magnitude: {magnitude.max():.8f}",
        f"Mean horizontal flow: {final_flow_np[..., 0].mean():.8f}",
        f"Mean vertical flow: {final_flow_np[..., 1].mean():.8f}",
        "",
        "VALIDATION",
        f"Expected shape: {expected_shape}",
        f"Actual shape: {final_flow_np.shape}",
        f"All values finite: {np.isfinite(final_flow_np).all()}",
        f"Positive inference time: {inference_time > 0}",
        "",
        "STATUS: PRETRAINED RAFT INFERENCE COMPLETED"
    ]

    with open(
        output_dir / "raft_inference_summary.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(summary))

    print("\n" + "\n".join(summary))

    # Release memory.
    del flow_predictions
    del final_flow
    del image1
    del image2

    gc.collect()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("STAGE 7 - TASK 1: PRETRAINED RAFT INFERENCE")
    print("=" * 70)

    print(f"PyTorch version: {torch.__version__}")
    print(f"Torchvision version: ")

    import torchvision
    print(torchvision.__version__)

    print(f"Execution device: {DEVICE}")

    model, transforms = load_model()

    # KITTI image pair.
    process_dataset(
        model,
        transforms,
        "KITTI",
        KITTI_IMAGE_ROOT / "000000_10.png",
        KITTI_IMAGE_ROOT / "000000_11.png"
    )

    # Sintel image pair.
    process_dataset(
        model,
        transforms,
        "Sintel",
        SINTEL_IMAGE_ROOT / "alley_1" / "frame_0001.png",
        SINTEL_IMAGE_ROOT / "alley_1" / "frame_0002.png"
    )

    print("\n" + "=" * 70)
    print("STAGE 7 - TASK 1 COMPLETED")
    print(f"Results saved to: {OUTPUT_ROOT}")
    print("=" * 70)


if __name__ == "__main__":
    main()
