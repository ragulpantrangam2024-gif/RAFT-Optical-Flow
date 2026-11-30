
"""
====================================================================
STAGE 8 – TASK 2
RAFT ITERATION ANALYSIS AND SPEED–ACCURACY TRADE-OFF
====================================================================

Research objectives:
1. Investigate the effect of recurrent update count on RAFT accuracy.
2. Measure inference runtime for different update counts.
3. Evaluate endpoint error against Sintel ground truth.
4. Identify the trade-off between computational cost and accuracy.
5. Visualize optical-flow predictions at different refinement stages.

Model:
    torchvision RAFT Large
    Weights: C_T_SKHT_V2

Dataset:
    MPI-Sintel Training – Final Pass
    Sequence: alley_1
    Pair: frame_0001.png -> frame_0002.png

Execution:
    CPU, 4 PyTorch threads, inference_mode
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
    / "alley_1"
)

FLOW_ROOT = (
    PROJECT_ROOT
    / "training"
    / "flow"
    / "alley_1"
)

IMAGE1_PATH = IMAGE_ROOT / "frame_0001.png"
IMAGE2_PATH = IMAGE_ROOT / "frame_0002.png"
GT_FLOW_PATH = FLOW_ROOT / "frame_0001.flo"

RESULTS_DIR = (
    PROJECT_ROOT
    / "Stage_8"
    / "results"
    / "Task 2"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

CPU_THREADS = 4

# Recurrent update counts to evaluate.
ITERATION_COUNTS = [1, 2, 4, 6, 8, 12]

WARMUP_RUNS = 1
REPEATS = 2


# ================================================================
# 2. SYSTEM INFORMATION
# ================================================================

def save_system_information():

    lines = [
        "STAGE 8 – TASK 2",
        "RAFT Iteration Analysis and Speed–Accuracy Trade-off",
        "=" * 65,
        f"Operating system: {platform.platform()}",
        f"Processor: {platform.processor()}",
        f"Logical CPU count: {os.cpu_count()}",
        f"PyTorch version: {torch.__version__}",
        f"Torchvision version: {torchvision.__version__}",
        f"CUDA available: {torch.cuda.is_available()}",
        f"Execution device: {DEVICE}",
        f"CPU threads: {CPU_THREADS}",
        f"Inter-op threads: {torch.get_num_interop_threads()}",
        f"Iteration counts: {ITERATION_COUNTS}",
        f"Warm-up runs: {WARMUP_RUNS}",
        f"Timed repetitions: {REPEATS}",
    ]

    with open(
        RESULTS_DIR / "hardware_info.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(lines))

    print("\n".join(lines))


# ================================================================
# 3. LOAD DATASET
# ================================================================

def load_image(path):

    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    image = Image.open(path).convert("RGB")

    array = np.asarray(image).copy()

    tensor = torch.from_numpy(array)
    tensor = tensor.permute(2, 0, 1).float() / 255.0

    return tensor.unsqueeze(0)


def load_flo_file(path):

    if not path.exists():
        raise FileNotFoundError(f"Flow file not found: {path}")

    with open(path, "rb") as file:

        magic = struct.unpack("f", file.read(4))[0]

        if magic != 202021.25:
            raise ValueError("Invalid Sintel .flo file")

        width = struct.unpack("i", file.read(4))[0]
        height = struct.unpack("i", file.read(4))[0]

        data = np.fromfile(
            file,
            dtype=np.float32,
            count=height * width * 2
        )

    return data.reshape(height, width, 2)


# ================================================================
# 4. LOAD PRETRAINED RAFT
# ================================================================

def load_model():

    print("\nLoading pretrained RAFT Large...")

    weights = Raft_Large_Weights.C_T_SKHT_V2

    model = raft_large(weights=weights, progress=True)

    model = model.to(DEVICE)
    model.eval()

    preprocessing = weights.transforms()

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print(f"Model parameters: {parameters:,}")
    print(f"Execution device: {DEVICE}")

    return model, preprocessing


# ================================================================
# 5. PREPARE IMAGES
# ================================================================

def prepare_images(image1, image2, preprocessing):

    image1 = image1.squeeze(0)
    image2 = image2.squeeze(0)

    image1, image2 = preprocessing(image1, image2)

    image1 = image1.unsqueeze(0)
    image2 = image2.unsqueeze(0)

    height, width = image1.shape[-2:]

    pad_height = (8 - height % 8) % 8
    pad_width = (8 - width % 8) % 8

    image1 = F.pad(
        image1,
        (0, pad_width, 0, pad_height)
    )

    image2 = F.pad(
        image2,
        (0, pad_width, 0, pad_height)
    )

    return image1.to(DEVICE), image2.to(DEVICE), height, width


# ================================================================
# 6. EVALUATION METRICS
# ================================================================

def calculate_metrics(predicted_flow, ground_truth):

    difference = predicted_flow - ground_truth

    endpoint_error = np.sqrt(
        np.sum(difference ** 2, axis=2)
    )

    return {
        "mean_epe": float(np.mean(endpoint_error)),
        "median_epe": float(np.median(endpoint_error)),
        "std_epe": float(np.std(endpoint_error)),
        "epe_below_1_percent": float(
            np.mean(endpoint_error < 1.0) * 100
        ),
        "epe_below_3_percent": float(
            np.mean(endpoint_error < 3.0) * 100
        ),
        "epe_below_5_percent": float(
            np.mean(endpoint_error < 5.0) * 100
        )
    }


# ================================================================
# 7. FLOW VISUALIZATION
# ================================================================

def flow_to_rgb(flow):

    horizontal = flow[:, :, 0]
    vertical = flow[:, :, 1]

    magnitude = np.sqrt(
        horizontal ** 2 + vertical ** 2
    )

    angle = np.arctan2(vertical, horizontal)

    hue = (angle + np.pi) / (2 * np.pi)

    saturation = np.ones_like(hue)

    max_magnitude = np.percentile(magnitude, 99)

    if max_magnitude > 0:
        value = np.clip(
            magnitude / max_magnitude,
            0,
            1
        )
    else:
        value = np.zeros_like(magnitude)

    hsv = np.stack(
        [hue, saturation, value],
        axis=2
    )

    import matplotlib.colors as colors

    return colors.hsv_to_rgb(hsv)


# ================================================================
# 8. RUN RAFT WITH SELECTED UPDATE COUNT
# ================================================================

def run_raft(
    model,
    image1,
    image2,
    num_updates,
    repeats=REPEATS,
    warmups=WARMUP_RUNS
):

    # Warm-up runs are not included in timing.
    for _ in range(warmups):

        with torch.inference_mode():

            model(
                image1,
                image2,
                num_flow_updates=num_updates
            )

    runtimes = []
    final_flow = None

    for run in range(repeats):

        start = time.perf_counter()

        with torch.inference_mode():

            predictions = model(
                image1,
                image2,
                num_flow_updates=num_updates
            )

        elapsed = time.perf_counter() - start

        runtimes.append(elapsed)

        final_flow = predictions[-1]

        print(
            f"    Run {run + 1}/{repeats}: "
            f"{elapsed:.3f} seconds"
        )

    return {
        "flow": final_flow,
        "mean_runtime": float(np.mean(runtimes)),
        "std_runtime": float(np.std(runtimes))
    }


# ================================================================
# 9. EXPERIMENT – RECURRENT UPDATE ANALYSIS
# ================================================================

def run_iteration_experiment(
    model,
    image1,
    image2,
    ground_truth,
    original_height,
    original_width
):

    results = []

    flow_predictions = {}

    for iteration_count in ITERATION_COUNTS:

        print("\n" + "-" * 60)
        print(f"Testing {iteration_count} recurrent update(s)")
        print("-" * 60)

        benchmark = run_raft(
            model,
            image1,
            image2,
            iteration_count
        )

        flow = benchmark["flow"]

        # Remove padding.
        flow = flow[
            :,
            :,
            :original_height,
            :original_width
        ]

        flow = flow.squeeze(0).permute(1, 2, 0)

        flow = flow.cpu().numpy()

        metrics = calculate_metrics(
            flow,
            ground_truth
        )

        row = {
            "recurrent_updates": iteration_count,
            "mean_runtime_seconds": benchmark["mean_runtime"],
            "std_runtime_seconds": benchmark["std_runtime"],
            **metrics
        }

        results.append(row)

        flow_predictions[iteration_count] = flow

        print(
            f"Mean runtime: "
            f"{benchmark['mean_runtime']:.3f} seconds"
        )

        print(
            f"Mean EPE: {metrics['mean_epe']:.6f} pixels"
        )

        print(
            f"Median EPE: {metrics['median_epe']:.6f} pixels"
        )

    return results, flow_predictions


# ================================================================
# 10. SAVE CSV
# ================================================================

def save_results_csv(results):

    output_path = RESULTS_DIR / "iteration_benchmark_results.csv"

    fieldnames = list(results[0].keys())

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
        writer.writerows(results)

    print(f"\nCSV saved: {output_path}")


# ================================================================
# 11. PLOT RUNTIME
# ================================================================

def plot_runtime(results):

    iterations = [
        row["recurrent_updates"]
        for row in results
    ]

    runtimes = [
        row["mean_runtime_seconds"]
        for row in results
    ]

    plt.figure(figsize=(9, 5))

    plt.plot(
        iterations,
        runtimes,
        marker="o",
        linewidth=2
    )

    plt.title("RAFT Runtime vs Recurrent Updates")
    plt.xlabel("Number of Recurrent Updates")
    plt.ylabel("Mean Runtime (seconds)")

    plt.xticks(ITERATION_COUNTS)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "runtime_vs_iterations.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 12. PLOT ACCURACY
# ================================================================

def plot_accuracy(results):

    iterations = [
        row["recurrent_updates"]
        for row in results
    ]

    epe = [
        row["mean_epe"]
        for row in results
    ]

    plt.figure(figsize=(9, 5))

    plt.plot(
        iterations,
        epe,
        marker="o",
        linewidth=2
    )

    plt.title("RAFT Accuracy vs Recurrent Updates")
    plt.xlabel("Number of Recurrent Updates")
    plt.ylabel("Mean Endpoint Error (pixels)")

    plt.xticks(ITERATION_COUNTS)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "epe_vs_iterations.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 13. PLOT SPEED–ACCURACY TRADE-OFF
# ================================================================

def plot_speed_accuracy(results):

    runtimes = [
        row["mean_runtime_seconds"]
        for row in results
    ]

    epe = [
        row["mean_epe"]
        for row in results
    ]

    iterations = [
        row["recurrent_updates"]
        for row in results
    ]

    plt.figure(figsize=(9, 6))

    plt.plot(
        runtimes,
        epe,
        marker="o",
        linewidth=2
    )

    for x, y, label in zip(runtimes, epe, iterations):

        plt.annotate(
            f"{label} updates",
            (x, y),
            xytext=(5, 6),
            textcoords="offset points"
        )

    plt.title("RAFT Speed–Accuracy Trade-off")
    plt.xlabel("Mean Runtime (seconds)")
    plt.ylabel("Mean Endpoint Error (pixels)")

    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "speed_accuracy_tradeoff.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 14. VISUALIZE FLOW AT DIFFERENT UPDATE COUNTS
# ================================================================

def plot_flow_predictions(flow_predictions):

    counts = list(flow_predictions.keys())

    figure, axes = plt.subplots(
        2,
        3,
        figsize=(16, 8)
    )

    axes = axes.flatten()

    for index, count in enumerate(counts):

        flow = flow_predictions[count]

        rgb = flow_to_rgb(flow)

        axes[index].imshow(rgb)

        axes[index].set_title(
            f"{count} recurrent update(s)"
        )

        axes[index].axis("off")

    figure.suptitle(
        "RAFT Optical Flow at Different Recurrent Updates"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "flow_predictions_comparison.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 15. SAVE RESEARCH SUMMARY
# ================================================================

def save_research_summary(results):

    fastest = min(
        results,
        key=lambda row: row["mean_runtime_seconds"]
    )

    most_accurate = min(
        results,
        key=lambda row: row["mean_epe"]
    )

    lines = [
        "STAGE 8 – TASK 2",
        "RAFT Iteration Analysis and Speed–Accuracy Trade-off",
        "=" * 65,
        "",
        "Dataset: MPI-Sintel alley_1",
        "Image pair: frame_0001.png -> frame_0002.png",
        "Model: Pretrained RAFT Large C_T_SKHT_V2",
        f"CPU threads: {CPU_THREADS}",
        "",
        "EXPERIMENT RESULTS",
        "-" * 65,
    ]

    for row in results:

        lines.append(
            f"Updates: {row['recurrent_updates']:2d} | "
            f"Runtime: {row['mean_runtime_seconds']:.4f} s | "
            f"Mean EPE: {row['mean_epe']:.6f} px | "
            f"Median EPE: {row['median_epe']:.6f} px"
        )

    lines.extend([
        "",
        "FASTEST CONFIGURATION",
        f"{fastest['recurrent_updates']} updates",
        f"Runtime: {fastest['mean_runtime_seconds']:.4f} seconds",
        "",
        "MOST ACCURATE CONFIGURATION",
        f"{most_accurate['recurrent_updates']} updates",
        f"Mean EPE: {most_accurate['mean_epe']:.6f} pixels",
        "",
        "Interpretation:",
        "The experiment evaluates how recurrent refinement affects",
        "runtime and endpoint error on one Sintel image transition.",
        "The results should not be generalized to all sequences",
        "without additional multi-sequence evaluation.",
    ])

    output_path = RESULTS_DIR / "research_summary.txt"

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(lines))

    print("\n".join(lines))


# ================================================================
# 16. MAIN
# ================================================================

def main():

    print("\n" + "=" * 70)
    print("STAGE 8 – TASK 2")
    print("RAFT ITERATION ANALYSIS")
    print("=" * 70)

    torch.set_num_threads(CPU_THREADS)

    save_system_information()

    # Load dataset.
    image1 = load_image(IMAGE1_PATH)
    image2 = load_image(IMAGE2_PATH)

    ground_truth = load_flo_file(GT_FLOW_PATH)

    original_height = image1.shape[-2]
    original_width = image1.shape[-1]

    print("\nDataset loaded successfully.")
    print(f"Image dimensions: {original_width} x {original_height}")
    print(f"Ground-truth shape: {ground_truth.shape}")

    # Load pretrained model.
    model, preprocessing = load_model()

    # Prepare the images once to ensure identical inputs.
    input1, input2, height, width = prepare_images(
        image1,
        image2,
        preprocessing
    )

    # Run the recurrent update experiment.
    results, flow_predictions = run_iteration_experiment(
        model,
        input1,
        input2,
        ground_truth,
        original_height,
        original_width
    )

    # Save all results.
    save_results_csv(results)

    plot_runtime(results)
    plot_accuracy(results)
    plot_speed_accuracy(results)
    plot_flow_predictions(flow_predictions)

    save_research_summary(results)

    print("\n" + "=" * 70)
    print("STAGE 8 – TASK 2 COMPLETED")
    print("=" * 70)

    print(f"Results directory:\n{RESULTS_DIR}")


if __name__ == "__main__":
    main()
