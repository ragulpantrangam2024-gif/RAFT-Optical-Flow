
"""
====================================================================
STAGE 8 – TASK 5
OPTICAL FLOW PREDICTION STABILITY AND TEMPORAL CONSISTENCY
====================================================================

Research objectives:
1. Evaluate RAFT accuracy over consecutive video-frame transitions.
2. Measure changes in EPE between consecutive transitions.
3. Measure temporal flow-change consistency against ground truth.
4. Compare temporal behaviour across multiple Sintel sequences.

Model:
    torchvision RAFT Large
    Weights: C_T_SKHT_V2
    Recurrent updates: 12

Dataset:
    MPI-Sintel Training – Final Pass

Sequences:
    alley_1, ambush_2, ambush_4, bamboo_1, market_2

Five consecutive transitions per sequence.

Temporal consistency method:
    The next-frame flow is warped into the current-frame
    coordinate system using the current ground-truth flow.

    Predicted temporal flow change:
        warped(predicted_flow_next) - predicted_flow_current

    Ground-truth temporal flow change:
        warped(gt_flow_next) - gt_flow_current

    Temporal change error:
        EPE between these two temporal-change vectors.

This is a temporal motion-change diagnostic. It is not a
full occlusion-aware temporal consistency benchmark.
====================================================================
"""

import csv
import struct
import time
import platform
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
import matplotlib.pyplot as plt

from PIL import Image
from torchvision.models.optical_flow import (
    raft_large,
    Raft_Large_Weights
)


# ================================================================
# 1. CONFIGURATION
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_ROOT = (
    PROJECT_ROOT
    / "MPI-Sintel-training_images"
    / "training"
    / "final"
)

FLOW_ROOT = (
    PROJECT_ROOT
    / "training"
    / "flow"
)

INVALID_ROOT = (
    PROJECT_ROOT
    / "training"
    / "invalid"
)

SEQUENCES = [
    "alley_1",
    "ambush_2",
    "ambush_4",
    "bamboo_1",
    "market_2"
]

PAIRS_PER_SEQUENCE = 5

NUM_FLOW_UPDATES = 12
CPU_THREADS = 4

RESULTS_DIR = (
    PROJECT_ROOT
    / "Stage_8"
    / "results"
    / "Task 5"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

pair_results = []
temporal_results = []


# ================================================================
# 2. HARDWARE INFORMATION
# ================================================================

def save_hardware_information():

    lines = [
        "STAGE 8 – TASK 5",
        "Optical Flow Prediction Stability and Temporal Consistency",
        "=" * 70,
        f"Operating system: {platform.platform()}",
        f"Processor: {platform.processor()}",
        f"Logical CPU count: {torch.get_num_threads()} configured threads",
        f"PyTorch version: {torch.__version__}",
        f"Torchvision version: {torchvision.__version__}",
        f"OpenCV version: {cv2.__version__}",
        f"CUDA available: {torch.cuda.is_available()}",
        f"Device: {DEVICE}",
        f"CPU threads: {CPU_THREADS}",
        f"Sequences: {SEQUENCES}",
        f"Pairs per sequence: {PAIRS_PER_SEQUENCE}",
        f"Recurrent updates: {NUM_FLOW_UPDATES}",
        "Resolution: 100%",
        "Inference mode: torch.inference_mode()"
    ]

    with open(
        RESULTS_DIR / "hardware_info.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(lines))

    print("\n".join(lines))


# ================================================================
# 3. LOAD SINTEL FLOW
# ================================================================

def load_flo_file(path):

    if not path.exists():
        raise FileNotFoundError(f"Flow file not found: {path}")

    with open(path, "rb") as file:

        magic = struct.unpack("f", file.read(4))[0]

        if magic != 202021.25:
            raise ValueError(f"Invalid .flo file: {path}")

        width = struct.unpack("i", file.read(4))[0]
        height = struct.unpack("i", file.read(4))[0]

        data = np.fromfile(
            file,
            dtype=np.float32,
            count=height * width * 2
        )

    return data.reshape(height, width, 2)


# ================================================================
# 4. LOAD INVALID MASK
# ================================================================

def load_valid_mask(sequence, frame_stem, height, width):

    mask_path = (
        INVALID_ROOT
        / sequence
        / f"{frame_stem}.png"
    )

    if mask_path.exists():

        invalid = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        if invalid is None:
            raise ValueError(
                f"Could not read invalid mask: {mask_path}"
            )

        if invalid.shape != (height, width):
            raise ValueError(
                f"Invalid mask size mismatch: {mask_path}"
            )

        return invalid == 0

    # Sintel's invalid mask should normally be available.
    # Fail explicitly instead of silently evaluating invalid pixels.
    raise FileNotFoundError(
        f"Invalid mask not found: {mask_path}"
    )


# ================================================================
# 5. LOAD IMAGE
# ================================================================

def load_image(path):

    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    image = Image.open(path).convert("RGB")

    array = np.asarray(image).copy()

    tensor = torch.from_numpy(array)

    tensor = tensor.permute(2, 0, 1).float() / 255.0

    return tensor.unsqueeze(0)


# ================================================================
# 6. LOAD PRETRAINED RAFT
# ================================================================

def load_model():

    print("\nLoading pretrained RAFT Large...")

    weights = Raft_Large_Weights.C_T_SKHT_V2

    model = raft_large(
        weights=weights,
        progress=True
    )

    model = model.to(DEVICE)
    model.eval()

    preprocessing = weights.transforms()

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print("RAFT Large loaded successfully.")
    print(f"Parameters: {parameters:,}")

    return model, preprocessing


# ================================================================
# 7. RAFT FLOW PREDICTION
# ================================================================

def predict_flow(
    model,
    preprocessing,
    image1,
    image2
):

    original_height = image1.shape[-2]
    original_width = image1.shape[-1]

    image1 = image1.squeeze(0)
    image2 = image2.squeeze(0)

    image1, image2 = preprocessing(
        image1,
        image2
    )

    image1 = image1.unsqueeze(0)
    image2 = image2.unsqueeze(0)

    height = image1.shape[-2]
    width = image1.shape[-1]

    pad_height = (8 - height % 8) % 8
    pad_width = (8 - width % 8) % 8

    image1 = torch.nn.functional.pad(
        image1,
        (0, pad_width, 0, pad_height)
    )

    image2 = torch.nn.functional.pad(
        image2,
        (0, pad_width, 0, pad_height)
    )

    start = time.perf_counter()

    with torch.inference_mode():

        predictions = model(
            image1,
            image2,
            num_flow_updates=NUM_FLOW_UPDATES
        )

    runtime = time.perf_counter() - start

    flow = predictions[-1]

    flow = flow[
        :,
        :,
        :original_height,
        :original_width
    ]

    flow = (
        flow.squeeze(0)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )

    del predictions

    return flow, runtime


# ================================================================
# 8. EPE METRICS
# ================================================================

def calculate_epe(predicted, ground_truth, valid):

    error = np.sqrt(
        np.sum(
            (predicted - ground_truth) ** 2,
            axis=2
        )
    )

    valid = (
        valid
        & np.isfinite(error)
        & np.all(np.isfinite(predicted), axis=2)
        & np.all(np.isfinite(ground_truth), axis=2)
    )

    values = error[valid]

    if values.size == 0:
        raise ValueError("No valid pixels available for EPE.")

    return {
        "mean_epe": float(np.mean(values)),
        "median_epe": float(np.median(values)),
        "std_epe": float(np.std(values)),
        "valid_pixels": int(values.size)
    }


# ================================================================
# 9. DISCOVER CONSECUTIVE FRAME PAIRS
# ================================================================

def discover_pairs(sequence):

    flow_folder = FLOW_ROOT / sequence
    image_folder = IMAGE_ROOT / sequence

    if not flow_folder.exists():
        raise FileNotFoundError(flow_folder)

    if not image_folder.exists():
        raise FileNotFoundError(image_folder)

    flow_files = sorted(
        flow_folder.glob("frame_*.flo")
    )

    pairs = []

    for flow_path in flow_files:

        current_stem = flow_path.stem

        frame_number = int(
            current_stem.split("_")[1]
        )

        next_stem = f"frame_{frame_number + 1:04d}"

        image1_path = (
            image_folder / f"{current_stem}.png"
        )

        image2_path = (
            image_folder / f"{next_stem}.png"
        )

        if image1_path.exists() and image2_path.exists():

            pairs.append({
                "sequence": sequence,
                "frame_number": frame_number,
                "frame1": current_stem,
                "frame2": next_stem,
                "image1_path": image1_path,
                "image2_path": image2_path,
                "flow_path": flow_path
            })

        if len(pairs) == PAIRS_PER_SEQUENCE:
            break

    if len(pairs) < PAIRS_PER_SEQUENCE:

        raise RuntimeError(
            f"{sequence}: found only {len(pairs)} valid "
            f"consecutive pairs; expected {PAIRS_PER_SEQUENCE}."
        )

    return pairs


# ================================================================
# 10. PROCESS ONE SEQUENCE
# ================================================================

def process_sequence(
    sequence,
    model,
    preprocessing
):

    print("\n" + "=" * 70)
    print(f"PROCESSING SEQUENCE: {sequence}")
    print("=" * 70)

    pairs = discover_pairs(sequence)

    sequence_records = []

    for index, pair in enumerate(pairs):

        print(
            f"\n{sequence}: "
            f"{pair['frame1']} -> {pair['frame2']}"
        )

        image1 = load_image(pair["image1_path"])
        image2 = load_image(pair["image2_path"])

        ground_truth = load_flo_file(
            pair["flow_path"]
        )

        height, width = ground_truth.shape[:2]

        valid = load_valid_mask(
            sequence,
            pair["frame1"],
            height,
            width
        )

        if image1.shape[-2:] != (height, width):
            raise ValueError(
                f"Image and flow dimensions differ: {sequence}"
            )

        predicted, runtime = predict_flow(
            model,
            preprocessing,
            image1,
            image2
        )

        metrics = calculate_epe(
            predicted,
            ground_truth,
            valid
        )

        record = {
            "sequence": sequence,
            "transition_index": index + 1,
            "frame1": pair["frame1"],
            "frame2": pair["frame2"],
            "runtime_seconds": float(runtime),
            **metrics
        }

        pair_results.append(record)
        sequence_records.append({
            **record,
            "predicted_flow": predicted,
            "ground_truth_flow": ground_truth,
            "valid_mask": valid
        })

        print(
            f"Runtime: {runtime:.3f} seconds | "
            f"Mean EPE: {metrics['mean_epe']:.6f} | "
            f"Median EPE: {metrics['median_epe']:.6f}"
        )

    return sequence_records


# ================================================================
# 11. WARP NEXT FLOW INTO CURRENT FRAME COORDINATES
# ================================================================

def warp_next_field_to_current(
    next_field,
    current_ground_truth
):

    height, width = current_ground_truth.shape[:2]

    x, y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32)
    )

    map_x = x + current_ground_truth[:, :, 0]
    map_y = y + current_ground_truth[:, :, 1]

    warped = cv2.remap(
        next_field.astype(np.float32),
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    inside = (
        (map_x >= 0)
        & (map_x <= width - 1)
        & (map_y >= 0)
        & (map_y <= height - 1)
    )

    return warped, inside, map_x, map_y


# ================================================================
# 12. TEMPORAL FLOW-CHANGE CONSISTENCY
# ================================================================

def calculate_temporal_consistency(
    current_record,
    next_record
):

    pred_current = current_record["predicted_flow"]
    pred_next = next_record["predicted_flow"]

    gt_current = current_record["ground_truth_flow"]
    gt_next = next_record["ground_truth_flow"]

    valid_current = current_record["valid_mask"]
    valid_next = next_record["valid_mask"]

    warped_pred_next, inside, map_x, map_y = (
        warp_next_field_to_current(
            pred_next,
            gt_current
        )
    )

    warped_gt_next, _, _, _ = (
        warp_next_field_to_current(
            gt_next,
            gt_current
        )
    )

    # Warp the next transition's valid mask using nearest-neighbour
    # interpolation so invalid pixels do not enter the evaluation.
    warped_valid_next = cv2.remap(
        valid_next.astype(np.uint8),
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    ) > 0

    valid = (
        valid_current
        & warped_valid_next
        & inside
    )

    predicted_temporal_change = (
        warped_pred_next - pred_current
    )

    gt_temporal_change = (
        warped_gt_next - gt_current
    )

    temporal_error = np.sqrt(
        np.sum(
            (
                predicted_temporal_change
                - gt_temporal_change
            ) ** 2,
            axis=2
        )
    )

    valid &= np.isfinite(temporal_error)

    errors = temporal_error[valid]

    if errors.size == 0:
        raise ValueError(
            "No valid pixels for temporal consistency."
        )

    predicted_change_magnitude = np.sqrt(
        np.sum(
            predicted_temporal_change ** 2,
            axis=2
        )
    )

    gt_change_magnitude = np.sqrt(
        np.sum(
            gt_temporal_change ** 2,
            axis=2
        )
    )

    return {
        "sequence": current_record["sequence"],
        "transition_from": current_record["frame1"],
        "transition_to": next_record["frame1"],
        "temporal_change_epe": float(np.mean(errors)),
        "temporal_change_median": float(np.median(errors)),
        "mean_predicted_flow_change": float(
            np.mean(predicted_change_magnitude[valid])
        ),
        "mean_ground_truth_flow_change": float(
            np.mean(gt_change_magnitude[valid])
        ),
        "valid_temporal_pixels": int(errors.size)
    }


# ================================================================
# 13. PROCESS TEMPORAL TRANSITIONS
# ================================================================

def analyse_temporal_sequences(sequence_records):

    for sequence, records in sequence_records.items():

        print(
            f"\nTemporal analysis: {sequence}"
        )

        for index in range(len(records) - 1):

            result = calculate_temporal_consistency(
                records[index],
                records[index + 1]
            )

            temporal_results.append(result)

            print(
                f"{result['transition_from']} -> "
                f"{result['transition_to']} | "
                f"Temporal change EPE: "
                f"{result['temporal_change_epe']:.6f}"
            )


# ================================================================
# 14. SAVE CSV FILES
# ================================================================

def save_csv(filename, rows):

    if not rows:
        return

    output_path = RESULTS_DIR / filename

    fieldnames = list(rows[0].keys())

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {output_path}")


# ================================================================
# 15. SEQUENCE-LEVEL SUMMARY
# ================================================================

def create_sequence_summary(sequence_records):

    summary = []

    for sequence, records in sequence_records.items():

        epe_values = [
            record["mean_epe"]
            for record in records
        ]

        runtime_values = [
            record["runtime_seconds"]
            for record in records
        ]

        temporal_values = [
            result["temporal_change_epe"]
            for result in temporal_results
            if result["sequence"] == sequence
        ]

        # Standard deviation and range describe how per-pair
        # mean EPE changes through this selected short sequence.
        summary.append({
            "sequence": sequence,
            "number_of_pairs": len(records),
            "mean_pair_epe": float(np.mean(epe_values)),
            "std_pair_epe": float(np.std(epe_values)),
            "min_pair_epe": float(np.min(epe_values)),
            "max_pair_epe": float(np.max(epe_values)),
            "mean_runtime_seconds": float(
                np.mean(runtime_values)
            ),
            "mean_temporal_change_epe": float(
                np.mean(temporal_values)
            ) if temporal_values else float("nan"),
            "temporal_transition_count": len(temporal_values)
        })

    return summary


# ================================================================
# 16. VISUALIZATION – PER-PAIR EPE
# ================================================================

def plot_pair_epe():

    plt.figure(figsize=(13, 6))

    for sequence in SEQUENCES:

        rows = [
            row for row in pair_results
            if row["sequence"] == sequence
        ]

        x = [
            row["transition_index"]
            for row in rows
        ]

        y = [
            row["mean_epe"]
            for row in rows
        ]

        plt.plot(
            x,
            y,
            marker="o",
            label=sequence
        )

    plt.title("RAFT EPE Across Consecutive Sintel Frame Transitions")
    plt.xlabel("Transition Index")
    plt.ylabel("Mean Endpoint Error (pixels)")
    plt.xticks(range(1, PAIRS_PER_SEQUENCE + 1))
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "epe_temporal_stability.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 17. VISUALIZATION – TEMPORAL CHANGE EPE
# ================================================================

def plot_temporal_change():

    plt.figure(figsize=(13, 6))

    for sequence in SEQUENCES:

        rows = [
            row for row in temporal_results
            if row["sequence"] == sequence
        ]

        x = list(range(1, len(rows) + 1))

        y = [
            row["temporal_change_epe"]
            for row in rows
        ]

        plt.plot(
            x,
            y,
            marker="o",
            label=sequence
        )

    plt.title("Temporal Flow-Change Consistency")
    plt.xlabel("Consecutive Transition Pair")
    plt.ylabel("Temporal Change Error (pixels)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "temporal_flow_change_error.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 18. VISUALIZATION – SEQUENCE COMPARISON
# ================================================================

def plot_sequence_comparison(summary):

    labels = [
        row["sequence"]
        for row in summary
    ]

    epe = [
        row["mean_pair_epe"]
        for row in summary
    ]

    temporal = [
        row["mean_temporal_change_epe"]
        for row in summary
    ]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(11, 6))

    plt.bar(
        x - width / 2,
        epe,
        width,
        label="Mean pair EPE"
    )

    plt.bar(
        x + width / 2,
        temporal,
        width,
        label="Mean temporal change EPE"
    )

    plt.xticks(x, labels)
    plt.ylabel("Error (pixels)")
    plt.title("RAFT Temporal Behaviour Across Sintel Sequences")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "sequence_temporal_comparison.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 19. SAVE RESEARCH SUMMARY
# ================================================================

def save_research_summary(summary):

    all_epe = [
        row["mean_epe"]
        for row in pair_results
    ]

    all_temporal = [
        row["temporal_change_epe"]
        for row in temporal_results
    ]

    lines = [
        "STAGE 8 – TASK 5",
        "Optical Flow Prediction Stability and Temporal Consistency",
        "=" * 70,
        "",
        "EXPERIMENT CONFIGURATION",
        "-" * 70,
        f"Sequences: {', '.join(SEQUENCES)}",
        f"Pairs per sequence: {PAIRS_PER_SEQUENCE}",
        f"Total image pairs: {len(pair_results)}",
        f"Temporal comparisons: {len(temporal_results)}",
        f"RAFT recurrent updates: {NUM_FLOW_UPDATES}",
        "",
        "OVERALL RESULTS",
        "-" * 70,
        f"Mean per-pair EPE: {np.mean(all_epe):.6f} pixels",
        f"Median per-pair EPE: {np.median(all_epe):.6f} pixels",
        f"Standard deviation of pair EPE: {np.std(all_epe):.6f}",
        f"Mean temporal change EPE: "
        f"{np.mean(all_temporal):.6f} pixels",
        f"Median temporal change EPE: "
        f"{np.median(all_temporal):.6f} pixels",
        "",
        "SEQUENCE-LEVEL RESULTS",
        "-" * 70
    ]

    for row in summary:

        lines.append(
            f"{row['sequence']:12s} | "
            f"Mean EPE: {row['mean_pair_epe']:.6f} | "
            f"Pair EPE std: {row['std_pair_epe']:.6f} | "
            f"Temporal change EPE: "
            f"{row['mean_temporal_change_epe']:.6f}"
        )

    lines.extend([
        "",
        "INTERPRETATION",
        "-" * 70,
        "Pair EPE measures the accuracy of individual frame transitions.",
        "Pair EPE standard deviation describes variation between the",
        "selected transition-level mean errors.",
        "",
        "Temporal change EPE compares the predicted change in flow",
        "against the ground-truth change in flow, after warping the",
        "next flow field into the current frame coordinates.",
        "",
        "A lower temporal change EPE indicates better agreement with",
        "the ground-truth motion changes between consecutive transitions.",
        "",
        "This metric is not a pure smoothness score. Real objects can",
        "accelerate, decelerate, or change direction between frames.",
        "",
        "Only five selected transitions per sequence were evaluated.",
        "Results should not be generalized to the complete Sintel dataset."
    ])

    output_path = RESULTS_DIR / "research_summary.txt"

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(lines))

    print("\n" + "\n".join(lines))


# ================================================================
# 20. MAIN
# ================================================================

def main():

    print("\n" + "=" * 70)
    print("STAGE 8 – TASK 5")
    print("OPTICAL FLOW PREDICTION STABILITY AND TEMPORAL CONSISTENCY")
    print("=" * 70)

    torch.set_num_threads(CPU_THREADS)

    save_hardware_information()

    model, preprocessing = load_model()

    sequence_records = {}

    for sequence in SEQUENCES:

        records = process_sequence(
            sequence,
            model,
            preprocessing
        )

        sequence_records[sequence] = records

    print("\n" + "=" * 70)
    print("TEMPORAL CONSISTENCY ANALYSIS")
    print("=" * 70)

    analyse_temporal_sequences(sequence_records)

    # Save pair-level and temporal measurements.
    save_csv(
        "per_pair_temporal_results.csv",
        pair_results
    )

    save_csv(
        "temporal_flow_change_results.csv",
        temporal_results
    )

    summary = create_sequence_summary(
        sequence_records
    )

    save_csv(
        "sequence_temporal_summary.csv",
        summary
    )

    # Generate visualizations.
    plot_pair_epe()
    plot_temporal_change()
    plot_sequence_comparison(summary)

    # Generate research summary.
    save_research_summary(summary)

    print("\n" + "=" * 70)
    print("STAGE 8 – TASK 5 COMPLETED")
    print("=" * 70)

    print(f"Total image pairs: {len(pair_results)}")
    print(f"Temporal comparisons: {len(temporal_results)}")
    print(f"Results directory:\n{RESULTS_DIR}")


if __name__ == "__main__":
    main()
