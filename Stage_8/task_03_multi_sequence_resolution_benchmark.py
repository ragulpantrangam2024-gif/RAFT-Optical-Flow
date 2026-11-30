
"""
====================================================================
STAGE 8 – TASK 3
MULTI-SEQUENCE RESOLUTION BENCHMARKING OF PRETRAINED RAFT
====================================================================

Research objectives:
1. Evaluate RAFT at different input image resolutions.
2. Measure inference runtime across multiple Sintel sequences.
3. Evaluate optical-flow accuracy using ground-truth flow.
4. Compare performance across different scene types.
5. Identify a practical speed-accuracy trade-off.

Model:
    torchvision RAFT Large
    Weights: C_T_SKHT_V2

Dataset:
    MPI-Sintel Training – Final Pass

Sequences:
    alley_1, ambush_2, ambush_4, bamboo_1, market_2

Configurations:
    Resolution: 100%, 75%, 50%
    Recurrent updates: 12
    CPU threads: 4
    Warm-up runs: 1
    Timed repetitions: 2

All experiments run on CPU.
====================================================================
"""

import csv
import struct
import time
import platform
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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

FLOW_ROOT = PROJECT_ROOT / "training" / "flow"

INVALID_ROOT = PROJECT_ROOT / "training" / "invalid"

RESULTS_DIR = (
    PROJECT_ROOT
    / "Stage_8"
    / "results"
    / "Task 3"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

CPU_THREADS = 4

NUM_FLOW_UPDATES = 12

SEQUENCES = [
    "alley_1",
    "ambush_2",
    "ambush_4",
    "bamboo_1",
    "market_2"
]

RESOLUTIONS = {
    "100_percent": 1.0,
    "75_percent": 0.75,
    "50_percent": 0.50
}

PAIRS_PER_SEQUENCE = 2

WARMUP_RUNS = 1
REPEATS = 2


# ================================================================
# 2. SYSTEM INFORMATION
# ================================================================

def save_hardware_information():

    lines = [
        "STAGE 8 – TASK 3",
        "Multi-Sequence Resolution Benchmarking",
        "=" * 65,
        f"Operating system: {platform.platform()}",
        f"Processor: {platform.processor()}",
        f"Logical CPU count: {os.cpu_count()}",
        f"PyTorch version: {torch.__version__}",
        f"Torchvision version: {torchvision.__version__}",
        f"CUDA available: {torch.cuda.is_available()}",
        f"Execution device: {DEVICE}",
        f"CPU threads: {CPU_THREADS}",
        f"RAFT recurrent updates: {NUM_FLOW_UPDATES}",
        f"Sequences: {SEQUENCES}",
        f"Resolution settings: {RESOLUTIONS}",
        f"Pairs per sequence: {PAIRS_PER_SEQUENCE}",
        f"Warm-up runs: {WARMUP_RUNS}",
        f"Timed repetitions: {REPEATS}"
    ]

    with open(
        RESULTS_DIR / "hardware_info.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(lines))

    print("\n".join(lines))


# ================================================================
# 3. LOAD PRETRAINED RAFT
# ================================================================

def load_model():

    print("\nLoading pretrained RAFT Large...")

    weights = Raft_Large_Weights.C_T_SKHT_V2

    model = raft_large(weights=weights, progress=True)

    model = model.to(DEVICE)
    model.eval()

    preprocessing = weights.transforms()

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Model: RAFT Large")
    print(f"Parameters: {total_parameters:,}")
    print(f"Execution device: {DEVICE}")

    return model, preprocessing


# ================================================================
# 4. LOAD IMAGE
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
# 5. LOAD SINTEL GROUND-TRUTH FLOW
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
# 6. LOAD VALID PIXEL MASK
# ================================================================

def load_valid_mask(sequence, flow_filename, ground_truth):

    invalid_path = (
        INVALID_ROOT
        / sequence
        / flow_filename.replace(".flo", ".png")
    )

    height, width = ground_truth.shape[:2]

    valid = np.all(
        np.isfinite(ground_truth),
        axis=2
    )

    if invalid_path.exists():

        invalid_image = Image.open(invalid_path).convert("L")

        invalid_array = np.asarray(invalid_image)

        if invalid_array.shape != (height, width):

            raise ValueError(
                f"Invalid mask dimensions do not match flow: "
                f"{invalid_path}"
            )

        valid &= invalid_array == 0

    return valid


# ================================================================
# 7. DISCOVER IMAGE PAIRS
# ================================================================

def discover_image_pairs():

    discovered = []

    print("\nDiscovering Sintel image pairs...")

    for sequence in SEQUENCES:

        sequence_image_dir = IMAGE_ROOT / sequence
        sequence_flow_dir = FLOW_ROOT / sequence

        if not sequence_image_dir.exists():
            print(f"Skipping {sequence}: image folder missing.")
            continue

        if not sequence_flow_dir.exists():
            print(f"Skipping {sequence}: flow folder missing.")
            continue

        flow_files = sorted(
            sequence_flow_dir.glob("frame_*.flo")
        )

        added = 0

        for flow_path in flow_files:

            if added >= PAIRS_PER_SEQUENCE:
                break

            frame_number = flow_path.stem.replace(
                "frame_", ""
            )

            next_number = int(frame_number) + 1

            image1_path = (
                sequence_image_dir
                / f"frame_{frame_number}.png"
            )

            image2_path = (
                sequence_image_dir
                / f"frame_{next_number:04d}.png"
            )

            if not image1_path.exists():
                continue

            if not image2_path.exists():
                continue

            discovered.append({
                "sequence": sequence,
                "pair": flow_path.stem,
                "image1": image1_path,
                "image2": image2_path,
                "flow": flow_path
            })

            added += 1

        print(
            f"{sequence}: {added} pair(s) selected."
        )

    if not discovered:

        raise RuntimeError(
            "No valid Sintel image pairs were discovered. "
            "Check the image and flow directory paths."
        )

    print(
        f"\nTotal selected image pairs: {len(discovered)}"
    )

    return discovered


# ================================================================
# 8. PREPARE IMAGES AT SELECTED RESOLUTION
# ================================================================

def prepare_images(
    image1,
    image2,
    preprocessing,
    scale
):

    original_height = image1.shape[-2]
    original_width = image1.shape[-1]

    if scale != 1.0:

        new_height = int(round(original_height * scale))
        new_width = int(round(original_width * scale))

        image1 = F.interpolate(
            image1,
            size=(new_height, new_width),
            mode="bilinear",
            align_corners=False
        )

        image2 = F.interpolate(
            image2,
            size=(new_height, new_width),
            mode="bilinear",
            align_corners=False
        )

    image1 = image1.squeeze(0)
    image2 = image2.squeeze(0)

    image1, image2 = preprocessing(
        image1,
        image2
    )

    image1 = image1.unsqueeze(0)
    image2 = image2.unsqueeze(0)

    resized_height, resized_width = image1.shape[-2:]

    pad_height = (8 - resized_height % 8) % 8
    pad_width = (8 - resized_width % 8) % 8

    image1 = F.pad(
        image1,
        (0, pad_width, 0, pad_height)
    )

    image2 = F.pad(
        image2,
        (0, pad_width, 0, pad_height)
    )

    return (
        image1.to(DEVICE),
        image2.to(DEVICE),
        original_height,
        original_width,
        resized_height,
        resized_width
    )


# ================================================================
# 9. RUN RAFT INFERENCE
# ================================================================

def run_raft(
    model,
    image1,
    image2,
    preprocessing,
    scale
):

    (
        input1,
        input2,
        original_height,
        original_width,
        resized_height,
        resized_width
    ) = prepare_images(
        image1,
        image2,
        preprocessing,
        scale
    )

    start = time.perf_counter()

    with torch.inference_mode():

        predictions = model(
            input1,
            input2,
            num_flow_updates=NUM_FLOW_UPDATES
        )

    elapsed = time.perf_counter() - start

    flow = predictions[-1]

    # Remove padding.
    flow = flow[
        :,
        :,
        :resized_height,
        :resized_width
    ]

    # Resize the predicted flow to original dimensions.
    if scale != 1.0:

        flow = F.interpolate(
            flow,
            size=(original_height, original_width),
            mode="bilinear",
            align_corners=False
        )

        # Scale the flow vector components to original pixel units.
        flow[:, 0] *= original_width / resized_width
        flow[:, 1] *= original_height / resized_height

    flow = flow.squeeze(0).permute(1, 2, 0)

    return flow.cpu().numpy(), elapsed


# ================================================================
# 10. CALCULATE ENDPOINT ERROR
# ================================================================

def calculate_epe(predicted_flow, ground_truth, valid_mask):

    difference = predicted_flow - ground_truth

    endpoint_error = np.sqrt(
        np.sum(difference ** 2, axis=2)
    )

    valid_errors = endpoint_error[valid_mask]

    if valid_errors.size == 0:

        raise ValueError(
            "No valid ground-truth pixels available."
        )

    metrics = {
        "valid_pixels": int(valid_errors.size),
        "mean_epe": float(np.mean(valid_errors)),
        "median_epe": float(np.median(valid_errors)),
        "std_epe": float(np.std(valid_errors)),
        "epe_below_1_percent": float(
            np.mean(valid_errors < 1.0) * 100
        ),
        "epe_below_3_percent": float(
            np.mean(valid_errors < 3.0) * 100
        ),
        "epe_below_5_percent": float(
            np.mean(valid_errors < 5.0) * 100
        )
    }

    return metrics, valid_errors


# ================================================================
# 11. BENCHMARK ONE IMAGE PAIR
# ================================================================

def benchmark_pair(
    model,
    preprocessing,
    pair,
    scale
):

    image1 = load_image(pair["image1"])
    image2 = load_image(pair["image2"])

    ground_truth = load_flo_file(pair["flow"])

    valid_mask = load_valid_mask(
        pair["sequence"],
        pair["flow"].name,
        ground_truth
    )

    expected_shape = (
        image1.shape[-2],
        image1.shape[-1]
    )

    if ground_truth.shape[:2] != expected_shape:

        raise ValueError(
            f"Ground truth and image dimensions differ for "
            f"{pair['sequence']}/{pair['pair']}"
        )

    # One warm-up inference.
    for _ in range(WARMUP_RUNS):

        run_raft(
            model,
            image1,
            image2,
            preprocessing,
            scale
        )

    runtimes = []
    final_flow = None

    for repetition in range(REPEATS):

        print(
            f"      Timed run {repetition + 1}/{REPEATS}"
        )

        flow, elapsed = run_raft(
            model,
            image1,
            image2,
            preprocessing,
            scale
        )

        runtimes.append(elapsed)
        final_flow = flow

    metrics, valid_errors = calculate_epe(
        final_flow,
        ground_truth,
        valid_mask
    )

    return {
        "mean_runtime": float(np.mean(runtimes)),
        "std_runtime": float(np.std(runtimes)),
        "flow": final_flow,
        "metrics": metrics,
        "valid_errors": valid_errors
    }


# ================================================================
# 12. RUN ALL EXPERIMENTS
# ================================================================

def run_experiments(model, preprocessing, image_pairs):

    per_pair_results = []

    # Store error values for pixel-weighted aggregate statistics.
    errors_by_resolution = {
        name: []
        for name in RESOLUTIONS
    }

    for pair_index, pair in enumerate(image_pairs, start=1):

        print("\n" + "=" * 65)

        print(
            f"PAIR {pair_index}/{len(image_pairs)}: "
            f"{pair['sequence']} / {pair['pair']}"
        )

        print("=" * 65)

        for resolution_name, scale in RESOLUTIONS.items():

            print(
                f"\n  Resolution: {resolution_name}"
            )

            result = benchmark_pair(
                model,
                preprocessing,
                pair,
                scale
            )

            metrics = result["metrics"]

            row = {
                "sequence": pair["sequence"],
                "pair": pair["pair"],
                "resolution": resolution_name,
                "scale": scale,
                "mean_runtime_seconds": result["mean_runtime"],
                "std_runtime_seconds": result["std_runtime"],
                **metrics
            }

            per_pair_results.append(row)

            errors_by_resolution[resolution_name].append(
                result["valid_errors"]
            )

            print(
                f"      Runtime: "
                f"{result['mean_runtime']:.3f} seconds"
            )

            print(
                f"      Mean EPE: "
                f"{metrics['mean_epe']:.6f} pixels"
            )

            print(
                f"      Median EPE: "
                f"{metrics['median_epe']:.6f} pixels"
            )

    return per_pair_results, errors_by_resolution


# ================================================================
# 13. AGGREGATE RESULTS
# ================================================================

def calculate_aggregate_results(
    per_pair_results,
    errors_by_resolution
):

    aggregate_results = []

    sequence_results = []

    for resolution_name in RESOLUTIONS:

        rows = [
            row for row in per_pair_results
            if row["resolution"] == resolution_name
        ]

        all_errors = np.concatenate(
            errors_by_resolution[resolution_name]
        )

        runtimes = np.array([
            row["mean_runtime_seconds"]
            for row in rows
        ])

        aggregate_results.append({
            "resolution": resolution_name,
            "image_pairs": len(rows),
            "total_valid_pixels": int(all_errors.size),
            "mean_runtime_seconds": float(np.mean(runtimes)),
            "std_pair_runtime_seconds": float(np.std(runtimes)),
            "weighted_mean_epe": float(np.mean(all_errors)),
            "weighted_median_epe": float(np.median(all_errors)),
            "epe_below_1_percent": float(
                np.mean(all_errors < 1.0) * 100
            ),
            "epe_below_3_percent": float(
                np.mean(all_errors < 3.0) * 100
            ),
            "epe_below_5_percent": float(
                np.mean(all_errors < 5.0) * 100
            )
        })

        for sequence in SEQUENCES:

            sequence_rows = [
                row for row in rows
                if row["sequence"] == sequence
            ]

            if not sequence_rows:
                continue

            sequence_errors = []

            for row, errors in zip(
                rows,
                errors_by_resolution[resolution_name]
            ):

                if row["sequence"] == sequence:
                    sequence_errors.append(errors)

            if not sequence_errors:
                continue

            combined_errors = np.concatenate(
                sequence_errors
            )

            sequence_results.append({
                "sequence": sequence,
                "resolution": resolution_name,
                "image_pairs": len(sequence_rows),
                "mean_runtime_seconds": float(
                    np.mean([
                        row["mean_runtime_seconds"]
                        for row in sequence_rows
                    ])
                ),
                "weighted_mean_epe": float(
                    np.mean(combined_errors)
                ),
                "weighted_median_epe": float(
                    np.median(combined_errors)
                ),
                "valid_pixels": int(combined_errors.size)
            })

    return aggregate_results, sequence_results


# ================================================================
# 14. SAVE CSV FILES
# ================================================================

def save_csv(data, filename):

    if not data:
        return

    output_path = RESULTS_DIR / filename

    fieldnames = list(data[0].keys())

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
        writer.writerows(data)

    print(f"Saved: {output_path}")


# ================================================================
# 15. VISUALIZATION – RUNTIME
# ================================================================

def plot_runtime(aggregate_results):

    labels = [
        row["resolution"]
        for row in aggregate_results
    ]

    runtimes = [
        row["mean_runtime_seconds"]
        for row in aggregate_results
    ]

    plt.figure(figsize=(9, 5))

    plt.bar(labels, runtimes)

    plt.title("RAFT Runtime Across Multiple Sintel Sequences")
    plt.xlabel("Input Resolution")
    plt.ylabel("Mean Runtime per Image Pair (seconds)")

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "multi_sequence_runtime.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 16. VISUALIZATION – ACCURACY
# ================================================================

def plot_accuracy(aggregate_results):

    labels = [
        row["resolution"]
        for row in aggregate_results
    ]

    epe = [
        row["weighted_mean_epe"]
        for row in aggregate_results
    ]

    plt.figure(figsize=(9, 5))

    plt.bar(labels, epe)

    plt.title("RAFT Accuracy Across Multiple Sintel Sequences")
    plt.xlabel("Input Resolution")
    plt.ylabel("Weighted Mean Endpoint Error (pixels)")

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "multi_sequence_accuracy.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 17. VISUALIZATION – SPEED AND ACCURACY
# ================================================================

def plot_speed_accuracy(aggregate_results):

    runtimes = [
        row["mean_runtime_seconds"]
        for row in aggregate_results
    ]

    epe = [
        row["weighted_mean_epe"]
        for row in aggregate_results
    ]

    labels = [
        row["resolution"]
        for row in aggregate_results
    ]

    plt.figure(figsize=(9, 6))

    plt.plot(
        runtimes,
        epe,
        marker="o",
        linewidth=2
    )

    for x, y, label in zip(runtimes, epe, labels):

        plt.annotate(
            label,
            (x, y),
            xytext=(5, 6),
            textcoords="offset points"
        )

    plt.title("Multi-Sequence RAFT Speed–Accuracy Trade-off")
    plt.xlabel("Mean Runtime per Pair (seconds)")
    plt.ylabel("Weighted Mean EPE (pixels)")

    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "multi_sequence_speed_accuracy.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 18. VISUALIZATION – SEQUENCE COMPARISON
# ================================================================

def plot_sequence_comparison(sequence_results):

    if not sequence_results:
        return

    sequences = sorted(set(
        row["sequence"]
        for row in sequence_results
    ))

    resolutions = list(RESOLUTIONS.keys())

    x = np.arange(len(sequences))
    width = 0.24

    plt.figure(figsize=(12, 6))

    for index, resolution in enumerate(resolutions):

        values = []

        for sequence in sequences:

            matching = [
                row for row in sequence_results
                if row["sequence"] == sequence
                and row["resolution"] == resolution
            ]

            values.append(
                matching[0]["weighted_mean_epe"]
                if matching else np.nan
            )

        plt.bar(
            x + (index - 1) * width,
            values,
            width,
            label=resolution
        )

    plt.title("RAFT Resolution Accuracy by Sintel Sequence")
    plt.xlabel("Sintel Sequence")
    plt.ylabel("Weighted Mean EPE (pixels)")

    plt.xticks(x, sequences, rotation=25)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "sequence_accuracy_comparison.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 19. SAVE RESEARCH SUMMARY
# ================================================================

def save_research_summary(
    aggregate_results,
    sequence_results
):

    fastest = min(
        aggregate_results,
        key=lambda row: row["mean_runtime_seconds"]
    )

    most_accurate = min(
        aggregate_results,
        key=lambda row: row["weighted_mean_epe"]
    )

    lines = [
        "STAGE 8 – TASK 3",
        "Multi-Sequence Resolution Benchmarking of Pretrained RAFT",
        "=" * 70,
        "",
        f"Sequences selected: {SEQUENCES}",
        f"Number of evaluated image pairs: "
        f"{aggregate_results[0]['image_pairs']}",
        f"CPU threads: {CPU_THREADS}",
        f"RAFT recurrent updates: {NUM_FLOW_UPDATES}",
        "",
        "AGGREGATE RESULTS",
        "-" * 70
    ]

    for row in aggregate_results:

        lines.append(
            f"{row['resolution']:15s} | "
            f"Runtime: {row['mean_runtime_seconds']:.4f} s | "
            f"Weighted EPE: {row['weighted_mean_epe']:.6f} px | "
            f"Median EPE: {row['weighted_median_epe']:.6f} px"
        )

    lines.extend([
        "",
        "FASTEST CONFIGURATION",
        f"{fastest['resolution']}",
        f"Runtime: {fastest['mean_runtime_seconds']:.4f} seconds",
        "",
        "MOST ACCURATE CONFIGURATION",
        f"{most_accurate['resolution']}",
        f"Weighted EPE: {most_accurate['weighted_mean_epe']:.6f}",
        "",
        "SEQUENCE-LEVEL RESULTS",
        "-" * 70
    ])

    for row in sequence_results:

        lines.append(
            f"{row['sequence']:12s} | "
            f"{row['resolution']:15s} | "
            f"EPE: {row['weighted_mean_epe']:.6f} px | "
            f"Runtime: {row['mean_runtime_seconds']:.4f} s"
        )

    lines.extend([
        "",
        "RESEARCH NOTE",
        "-" * 70,
        "Results are based on the selected Sintel training sequences",
        "and evaluated image transitions. They should not be treated",
        "as official Sintel benchmark test results.",
        "",
        "The weighted EPE is calculated across valid ground-truth",
        "pixels from all evaluated image pairs."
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
# 20. MAIN EXECUTION
# ================================================================

def main():

    print("\n" + "=" * 70)
    print("STAGE 8 – TASK 3")
    print("MULTI-SEQUENCE RESOLUTION BENCHMARKING")
    print("=" * 70)

    torch.set_num_threads(CPU_THREADS)

    save_hardware_information()

    # Discover available image pairs.
    image_pairs = discover_image_pairs()

    # Load pretrained RAFT once.
    model, preprocessing = load_model()

    # Run all resolution experiments.
    per_pair_results, errors_by_resolution = run_experiments(
        model,
        preprocessing,
        image_pairs
    )

    # Calculate aggregate and sequence-level results.
    aggregate_results, sequence_results = (
        calculate_aggregate_results(
            per_pair_results,
            errors_by_resolution
        )
    )

    # Export result tables.
    save_csv(
        per_pair_results,
        "resolution_per_pair_results.csv"
    )

    save_csv(
        aggregate_results,
        "resolution_aggregate_results.csv"
    )

    save_csv(
        sequence_results,
        "resolution_sequence_results.csv"
    )

    # Generate visualizations.
    plot_runtime(aggregate_results)
    plot_accuracy(aggregate_results)
    plot_speed_accuracy(aggregate_results)
    plot_sequence_comparison(sequence_results)

    # Generate research summary.
    save_research_summary(
        aggregate_results,
        sequence_results
    )

    print("\n" + "=" * 70)
    print("STAGE 8 – TASK 3 COMPLETED")
    print("=" * 70)

    print(f"Evaluated image pairs: {len(image_pairs)}")
    print(f"Results directory:\n{RESULTS_DIR}")


if __name__ == "__main__":
    main()
