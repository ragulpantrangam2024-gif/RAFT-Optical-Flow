
from pathlib import Path
import sys
import gc

import cv2
import numpy as np
import torch

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGE_6_DIR = PROJECT_ROOT / "Stage_6"

OUTPUT_ROOT = STAGE_6_DIR / "results" / "Task 6"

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

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

NUM_ITERATIONS = 5
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

sys.path.insert(0, str(STAGE_6_DIR))

# Reuse the exact model and helper functions from Task 5.
import task_05_recurrent_update_block as task5


# ============================================================
# VISUALIZATION HELPERS
# ============================================================

def save_magnitude_map(flow, output_path):

    magnitude = np.linalg.norm(flow, axis=2)

    display_max = np.percentile(magnitude, 99)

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

    cv2.imwrite(str(output_path), color_map)

    return magnitude


def save_overlay(image, flow_color, output_path):

    overlay = cv2.addWeighted(
        image,
        0.55,
        flow_color,
        0.45,
        0
    )

    cv2.imwrite(str(output_path), overlay)


# ============================================================
# VALIDATION
# ============================================================

def validate_flow(flow, expected_height, expected_width):

    expected_shape = (
        expected_height,
        expected_width,
        2
    )

    if flow.shape != expected_shape:
        raise ValueError(
            f"Unexpected flow shape: {flow.shape}; "
            f"expected {expected_shape}"
        )

    if not np.isfinite(flow).all():
        raise ValueError(
            "Flow contains NaN or infinite values."
        )

    magnitude = np.linalg.norm(flow, axis=2)

    if not np.isfinite(magnitude).all():
        raise ValueError(
            "Flow magnitude contains invalid values."
        )

    return magnitude


# ============================================================
# DATASET PROCESSING
# ============================================================

def process_dataset(
    model,
    dataset_name,
    image1_path,
    image2_path
):

    print("\n" + "=" * 70)
    print(f"STAGE 6 - TASK 6: {dataset_name}")
    print("=" * 70)

    output_dir = OUTPUT_ROOT / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load images using the Task 5 loader.
    image1, tensor1 = task5.load_image(image1_path)
    image2, tensor2 = task5.load_image(image2_path)

    height, width = image1.shape[:2]

    if image1.shape != image2.shape:
        raise ValueError(
            "The two input images have different dimensions."
        )

    print(f"Input resolution: {width} x {height}")
    print(f"Device: {DEVICE}")

    iteration_records = []

    # ========================================================
    # COMPLETE RAFT-STYLE INFERENCE
    # ========================================================

    with torch.no_grad():

        predictions = model(tensor1, tensor2)

        if len(predictions) != NUM_ITERATIONS:
            raise RuntimeError(
                f"Expected {NUM_ITERATIONS} iterations, "
                f"received {len(predictions)}."
            )

        for index, prediction in enumerate(
            predictions,
            start=1
        ):

            print(f"\nSaving iteration {index}...")

            flow = prediction["flow"]
            delta_flow = prediction["delta_flow"]
            hidden = prediction["hidden"]

            # Feature-grid flow.
            flow_np = (
                flow[0]
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )

            delta_np = (
                delta_flow[0]
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )

            # Upsample to original image resolution.
            full_flow_tensor = task5.upsample_flow(
                flow,
                width,
                height
            )

            full_flow = (
                full_flow_tensor[0]
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )

            magnitude = validate_flow(
                full_flow,
                height,
                width
            )

            flow_color = task5.flow_to_color(full_flow)

            # Save numerical results.
            np.save(
                output_dir / f"iteration_{index}_flow_feature.npy",
                flow_np
            )

            np.save(
                output_dir / f"iteration_{index}_delta_flow.npy",
                delta_np
            )

            np.save(
                output_dir / f"iteration_{index}_flow_full.npy",
                full_flow
            )

            # Save visualizations.
            cv2.imwrite(
                str(output_dir / f"iteration_{index}_flow_color.png"),
                flow_color
            )

            save_magnitude_map(
                full_flow,
                output_dir / f"iteration_{index}_magnitude.png"
            )

            save_overlay(
                image1,
                flow_color,
                output_dir / f"iteration_{index}_overlay.png"
            )

            # Record numerical statistics.
            feature_magnitude = torch.linalg.vector_norm(
                flow,
                dim=1
            )

            update_magnitude = torch.linalg.vector_norm(
                delta_flow,
                dim=1
            )

            record = {
                "iteration": index,
                "feature_mean": feature_magnitude.mean().item(),
                "feature_max": feature_magnitude.max().item(),
                "update_mean": update_magnitude.mean().item(),
                "full_mean": float(magnitude.mean()),
                "full_max": float(magnitude.max()),
                "hidden_shape": tuple(hidden.shape),
                "finite": bool(np.isfinite(full_flow).all())
            }

            iteration_records.append(record)

            print(
                f"Mean flow: {record['feature_mean']:.6f} | "
                f"Mean update: {record['update_mean']:.6f} | "
                f"Full-resolution mean: {record['full_mean']:.6f}"
            )

    # ========================================================
    # FINAL FLOW OUTPUT
    # ========================================================

    final_flow = (
        predictions[-1]["flow"]
    )

    final_flow_tensor = task5.upsample_flow(
        final_flow,
        width,
        height
    )

    final_flow_np = (
        final_flow_tensor[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )

    final_magnitude = validate_flow(
        final_flow_np,
        height,
        width
    )

    final_color = task5.flow_to_color(final_flow_np)

    # Save final outputs.
    np.save(
        output_dir / "final_flow.npy",
        final_flow_np
    )

    np.save(
        output_dir / "final_magnitude.npy",
        final_magnitude
    )

    np.save(
        output_dir / "final_hidden_state.npy",
        predictions[-1]["hidden"][0]
        .cpu()
        .numpy()
    )

    cv2.imwrite(
        str(output_dir / "final_flow_color.png"),
        final_color
    )

    save_magnitude_map(
        final_flow_np,
        output_dir / "final_magnitude.png"
    )

    save_overlay(
        image1,
        final_color,
        output_dir / "final_flow_overlay.png"
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    summary = [
        "STAGE 6 - TASK 6: COMPLETE RAFT PIPELINE",
        "=" * 55,
        f"Dataset: {dataset_name}",
        f"Device: {DEVICE}",
        f"Input resolution: {width} x {height}",
        f"Number of recurrent iterations: {NUM_ITERATIONS}",
        f"Model parameters: {sum(p.numel() for p in model.parameters()):,}",
        "",
        "ARCHITECTURE",
        "Feature Encoder: 256 channels",
        "Context Encoder: 128 hidden + 128 context channels",
        "All-Pairs Correlation: 4-level pyramid",
        "Correlation Lookup: 324 channels",
        "Motion Encoder: correlation and flow features",
        "Recurrent Unit: ConvGRU",
        "Flow Head: 2-channel flow update",
        "",
        "ITERATION STATISTICS"
    ]

    for record in iteration_records:

        summary.append(
            f"Iteration {record['iteration']}: "
            f"Feature mean={record['feature_mean']:.8f}, "
            f"Feature max={record['feature_max']:.8f}, "
            f"Update mean={record['update_mean']:.8f}, "
            f"Full mean={record['full_mean']:.8f}, "
            f"Full max={record['full_max']:.8f}"
        )

    summary.extend([
        "",
        "FINAL OUTPUT",
        f"Flow shape: {final_flow_np.shape}",
        f"Mean magnitude: {final_magnitude.mean():.8f}",
        f"Maximum magnitude: {final_magnitude.max():.8f}",
        f"All values finite: {np.isfinite(final_flow_np).all()}",
        "",
        "VALIDATION",
        f"Expected image dimensions: {(height, width, 2)}",
        f"Actual flow dimensions: {final_flow_np.shape}",
        f"Iteration count correct: {len(predictions) == NUM_ITERATIONS}",
        "",
        "STATUS: PIPELINE EXECUTED SUCCESSFULLY",
        "",
        "IMPORTANT NOTES:",
        "The feature encoder uses the Task 1 checkpoint.",
        "The context encoder and update block are randomly initialized.",
        "The predictions are architectural demonstrations.",
        "They are not trained or benchmark-quality optical flow results."
    ])

    with open(
        output_dir / "task_6_pipeline_summary.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(summary))

    print("\n" + "=" * 70)
    print("\n".join(summary))
    print("=" * 70)

    # Release dataset-specific memory.
    del predictions
    del tensor1
    del tensor2
    gc.collect()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("STAGE 6 - TASK 6: COMPLETE RAFT PIPELINE INTEGRATION")
    print("=" * 70)

    print(f"Device: {DEVICE}")
    print(f"Recurrent iterations: {NUM_ITERATIONS}")

    # Load the same model and encoder checkpoint used in Task 5.
    model = task5.load_model()

    model.eval()

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Total model parameters: {total_parameters:,}")

    # KITTI.
    process_dataset(
        model,
        "KITTI",
        KITTI_IMAGE_ROOT / "000000_10.png",
        KITTI_IMAGE_ROOT / "000000_11.png"
    )

    # Sintel.
    process_dataset(
        model,
        "Sintel",
        SINTEL_IMAGE_ROOT / "alley_1" / "frame_0001.png",
        SINTEL_IMAGE_ROOT / "alley_1" / "frame_0002.png"
    )

    print("\n" + "=" * 70)
    print("STAGE 6 - TASK 6 COMPLETED")
    print(f"Results saved to: {OUTPUT_ROOT}")
    print("=" * 70)


if __name__ == "__main__":
    main()
