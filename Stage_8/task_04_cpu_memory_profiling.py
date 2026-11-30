
"""
====================================================================
STAGE 8 – TASK 4
CPU MEMORY PROFILING AND INFERENCE RESOURCE OPTIMIZATION
====================================================================

Research objectives:
1. Measure memory consumption before and after RAFT model loading.
2. Measure process memory during pretrained RAFT inference.
3. Compare peak memory at different input resolutions.
4. Compare peak memory at different recurrent update counts.
5. Analyse the relationship between memory usage and runtime.

Model:
    torchvision RAFT Large
    Weights: C_T_SKHT_V2

Dataset:
    MPI-Sintel Training – Final Pass
    Sequence: alley_1
    Pair: frame_0001.png -> frame_0002.png

Execution:
    CPU, 4 PyTorch threads, inference_mode

Memory measurement:
    psutil process RSS, sampled during inference.
====================================================================
"""

import csv
import os
import time
import struct
import platform
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import matplotlib.pyplot as plt
import psutil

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
    / "Task 4"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

CPU_THREADS = 4

WARMUP_RUNS = 1
REPEATS = 2

RESOLUTION_CONFIGS = {
    "100_percent": 1.0,
    "75_percent": 0.75,
    "50_percent": 0.50
}

UPDATE_CONFIGS = [4, 8, 12]

# Memory sampling interval.
MEMORY_SAMPLE_INTERVAL = 0.01

PROCESS = psutil.Process(os.getpid())

benchmark_results = []


# ================================================================
# 2. HARDWARE INFORMATION
# ================================================================

def save_hardware_information():

    lines = [
        "STAGE 8 – TASK 4",
        "CPU Memory Profiling and Inference Resource Optimization",
        "=" * 70,
        f"Operating system: {platform.platform()}",
        f"Processor: {platform.processor()}",
        f"Logical CPU count: {os.cpu_count()}",
        f"PyTorch version: {torch.__version__}",
        f"Torchvision version: {torchvision.__version__}",
        f"psutil version: {psutil.__version__}",
        f"CUDA available: {torch.cuda.is_available()}",
        f"Execution device: {DEVICE}",
        f"CPU threads: {CPU_THREADS}",
        f"Resolution configurations: {RESOLUTION_CONFIGS}",
        f"Recurrent updates: {UPDATE_CONFIGS}",
        f"Warm-up runs: {WARMUP_RUNS}",
        f"Timed repetitions: {REPEATS}",
        f"Memory sampling interval: {MEMORY_SAMPLE_INTERVAL} seconds"
    ]

    with open(
        RESULTS_DIR / "hardware_info.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(lines))

    print("\n".join(lines))


# ================================================================
# 3. MEMORY UTILITIES
# ================================================================

def get_memory_mb():

    return PROCESS.memory_info().rss / (1024 ** 2)


class MemoryMonitor:
    """
    Samples the Python process RSS while inference is running.

    The recorded peak is the maximum sampled process RSS.
    It is not a measurement of every individual tensor allocation.
    """

    def __init__(self, interval=MEMORY_SAMPLE_INTERVAL):

        self.interval = interval
        self.stop_event = threading.Event()
        self.thread = None

        self.baseline_mb = 0.0
        self.peak_mb = 0.0
        self.samples = []

    def _sample(self):

        while not self.stop_event.is_set():

            try:

                current = get_memory_mb()

                self.samples.append(current)

                self.peak_mb = max(
                    self.peak_mb,
                    current
                )

            except psutil.Error:
                pass

            self.stop_event.wait(self.interval)

    def start(self):

        self.baseline_mb = get_memory_mb()
        self.peak_mb = self.baseline_mb
        self.samples = [self.baseline_mb]

        self.stop_event.clear()

        self.thread = threading.Thread(
            target=self._sample,
            daemon=True
        )

        self.thread.start()

    def stop(self):

        # Take one final sample before stopping.
        self.peak_mb = max(
            self.peak_mb,
            get_memory_mb()
        )

        self.stop_event.set()

        if self.thread is not None:
            self.thread.join()

        return {
            "baseline_rss_mb": self.baseline_mb,
            "peak_rss_mb": self.peak_mb,
            "additional_peak_memory_mb": max(
                0.0,
                self.peak_mb - self.baseline_mb
            ),
            "sample_count": len(self.samples)
        }


# ================================================================
# 4. LOAD DATASET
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
# 5. LOAD PRETRAINED RAFT
# ================================================================

def load_model():

    print("\nMeasuring model loading memory...")

    memory_before_loading = get_memory_mb()

    print(
        f"Memory before model loading: "
        f"{memory_before_loading:.2f} MB"
    )

    weights = Raft_Large_Weights.C_T_SKHT_V2

    model = raft_large(
        weights=weights,
        progress=True
    )

    model = model.to(DEVICE)
    model.eval()

    preprocessing = weights.transforms()

    memory_after_loading = get_memory_mb()

    model_loading_memory = (
        memory_after_loading - memory_before_loading
    )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Model: RAFT Large")
    print(f"Parameters: {total_parameters:,}")

    print(
        f"Memory after model loading: "
        f"{memory_after_loading:.2f} MB"
    )

    print(
        f"RSS change during loading: "
        f"{model_loading_memory:.2f} MB"
    )

    loading_information = {
        "memory_before_loading_mb": memory_before_loading,
        "memory_after_loading_mb": memory_after_loading,
        "rss_change_during_loading_mb": model_loading_memory,
        "total_parameters": total_parameters
    }

    return model, preprocessing, loading_information


# ================================================================
# 6. PREPARE INPUT IMAGES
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

    resized_height = image1.shape[-2]
    resized_width = image1.shape[-1]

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
# 7. RUN ONE RAFT INFERENCE
# ================================================================

def run_inference(
    model,
    image1,
    image2,
    preprocessing,
    scale,
    num_updates,
    monitor_memory=True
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

    monitor = MemoryMonitor()

    if monitor_memory:
        monitor.start()

    start_time = time.perf_counter()

    with torch.inference_mode():

        predictions = model(
            input1,
            input2,
            num_flow_updates=num_updates
        )

    elapsed = time.perf_counter() - start_time

    memory_metrics = (
        monitor.stop()
        if monitor_memory
        else {}
    )

    flow = predictions[-1]

    flow = flow[
        :,
        :,
        :resized_height,
        :resized_width
    ]

    if scale != 1.0:

        flow = F.interpolate(
            flow,
            size=(original_height, original_width),
            mode="bilinear",
            align_corners=False
        )

        flow[:, 0] *= original_width / resized_width
        flow[:, 1] *= original_height / resized_height

    flow = flow.squeeze(0).permute(1, 2, 0)

    flow = flow.cpu().numpy()

    # Release the prediction list and temporary input references.
    del predictions
    del input1
    del input2

    return {
        "flow": flow,
        "runtime_seconds": elapsed,
        **memory_metrics
    }


# ================================================================
# 8. EVALUATION METRICS
# ================================================================

def calculate_epe(predicted_flow, ground_truth):

    difference = predicted_flow - ground_truth

    endpoint_error = np.sqrt(
        np.sum(difference ** 2, axis=2)
    )

    valid = np.all(
        np.isfinite(ground_truth),
        axis=2
    )

    errors = endpoint_error[valid]

    return {
        "mean_epe": float(np.mean(errors)),
        "median_epe": float(np.median(errors)),
        "valid_pixels": int(errors.size)
    }


# ================================================================
# 9. BENCHMARK ONE CONFIGURATION
# ================================================================

def benchmark_configuration(
    model,
    image1,
    image2,
    preprocessing,
    ground_truth,
    resolution_name,
    scale,
    num_updates
):

    print("\n" + "-" * 65)

    print(
        f"Resolution: {resolution_name} | "
        f"Updates: {num_updates}"
    )

    # Warm-up run. Not included in timed results.
    warmup = run_inference(
        model,
        image1,
        image2,
        preprocessing,
        scale,
        num_updates,
        monitor_memory=False
    )

    del warmup

    runtimes = []
    peak_memory_values = []
    additional_memory_values = []
    final_flow = None
    final_memory_metrics = None

    for repetition in range(REPEATS):

        print(
            f"  Timed run {repetition + 1}/{REPEATS}"
        )

        result = run_inference(
            model,
            image1,
            image2,
            preprocessing,
            scale,
            num_updates,
            monitor_memory=True
        )

        runtimes.append(result["runtime_seconds"])

        peak_memory_values.append(
            result["peak_rss_mb"]
        )

        additional_memory_values.append(
            result["additional_peak_memory_mb"]
        )

        final_flow = result["flow"]
        final_memory_metrics = result

        print(
            f"    Runtime: "
            f"{result['runtime_seconds']:.3f} seconds"
        )

        print(
            f"    Peak RSS: "
            f"{result['peak_rss_mb']:.2f} MB"
        )

        print(
            f"    Additional peak memory: "
            f"{result['additional_peak_memory_mb']:.2f} MB"
        )

        del result

    accuracy = calculate_epe(
        final_flow,
        ground_truth
    )

    row = {
        "resolution": resolution_name,
        "resolution_scale": scale,
        "recurrent_updates": num_updates,
        "mean_runtime_seconds": float(np.mean(runtimes)),
        "std_runtime_seconds": float(np.std(runtimes)),
        "mean_baseline_rss_mb": float(
            np.mean([
                final_memory_metrics["baseline_rss_mb"]
            ])
        ),
        "mean_peak_rss_mb": float(
            np.mean(peak_memory_values)
        ),
        "mean_additional_peak_memory_mb": float(
            np.mean(additional_memory_values)
        ),
        "memory_samples_last_run": int(
            final_memory_metrics["sample_count"]
        ),
        **accuracy
    }

    print(
        f"  Mean runtime: "
        f"{row['mean_runtime_seconds']:.3f} seconds"
    )

    print(
        f"  Mean EPE: "
        f"{row['mean_epe']:.6f} pixels"
    )

    return row


# ================================================================
# 10. SAVE MODEL LOADING MEMORY
# ================================================================

def save_model_memory(loading_information):

    output_path = RESULTS_DIR / "model_loading_memory.csv"

    fieldnames = list(loading_information.keys())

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
        writer.writerow(loading_information)

    print(f"\nSaved: {output_path}")


# ================================================================
# 11. SAVE BENCHMARK CSV
# ================================================================

def save_benchmark_csv():

    if not benchmark_results:
        return

    output_path = RESULTS_DIR / "memory_benchmark_results.csv"

    fieldnames = list(benchmark_results[0].keys())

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
        writer.writerows(benchmark_results)

    print(f"Saved: {output_path}")


# ================================================================
# 12. PLOT MEMORY BY RESOLUTION
# ================================================================

def plot_memory_by_resolution():

    rows = [
        row for row in benchmark_results
        if row["recurrent_updates"] == 12
    ]

    labels = [
        row["resolution"]
        for row in rows
    ]

    peak = [
        row["mean_peak_rss_mb"]
        for row in rows
    ]

    additional = [
        row["mean_additional_peak_memory_mb"]
        for row in rows
    ]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(10, 6))

    plt.bar(
        x - width / 2,
        peak,
        width,
        label="Peak process RSS"
    )

    plt.bar(
        x + width / 2,
        additional,
        width,
        label="Additional peak RSS"
    )

    plt.xticks(x, labels)

    plt.title("RAFT Memory Usage at Different Input Resolutions")
    plt.xlabel("Input Resolution")
    plt.ylabel("Memory (MB)")

    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "peak_memory_by_resolution.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 13. PLOT MEMORY BY UPDATE COUNT
# ================================================================

def plot_memory_by_updates():

    rows = [
        row for row in benchmark_results
        if row["resolution"] == "100_percent"
    ]

    labels = [
        str(row["recurrent_updates"])
        for row in rows
    ]

    peak = [
        row["mean_peak_rss_mb"]
        for row in rows
    ]

    additional = [
        row["mean_additional_peak_memory_mb"]
        for row in rows
    ]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(10, 6))

    plt.bar(
        x - width / 2,
        peak,
        width,
        label="Peak process RSS"
    )

    plt.bar(
        x + width / 2,
        additional,
        width,
        label="Additional peak RSS"
    )

    plt.xticks(x, labels)

    plt.title("RAFT Memory Usage at Different Recurrent Updates")
    plt.xlabel("Number of Recurrent Updates")
    plt.ylabel("Memory (MB)")

    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "peak_memory_by_updates.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 14. PLOT RUNTIME AND MEMORY TRADE-OFF
# ================================================================

def plot_runtime_memory_tradeoff():

    runtimes = [
        row["mean_runtime_seconds"]
        for row in benchmark_results
    ]

    memory = [
        row["mean_additional_peak_memory_mb"]
        for row in benchmark_results
    ]

    labels = [
        f"{row['resolution']}, "
        f"{row['recurrent_updates']} updates"
        for row in benchmark_results
    ]

    plt.figure(figsize=(11, 7))

    plt.scatter(
        runtimes,
        memory,
        s=65
    )

    for x, y, label in zip(runtimes, memory, labels):

        plt.annotate(
            label,
            (x, y),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8
        )

    plt.title("RAFT Runtime vs Additional Peak Memory")
    plt.xlabel("Mean Runtime (seconds)")
    plt.ylabel("Additional Peak Process RSS (MB)")

    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "runtime_memory_tradeoff.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 15. SAVE RESEARCH SUMMARY
# ================================================================

def save_research_summary(loading_information):

    fastest = min(
        benchmark_results,
        key=lambda row: row["mean_runtime_seconds"]
    )

    lowest_memory = min(
        benchmark_results,
        key=lambda row: row["mean_additional_peak_memory_mb"]
    )

    highest_memory = max(
        benchmark_results,
        key=lambda row: row["mean_additional_peak_memory_mb"]
    )

    lines = [
        "STAGE 8 – TASK 4",
        "CPU Memory Profiling and Inference Resource Optimization",
        "=" * 70,
        "",
        "MODEL LOADING",
        "-" * 70,
        f"RSS before loading: "
        f"{loading_information['memory_before_loading_mb']:.2f} MB",
        f"RSS after loading: "
        f"{loading_information['memory_after_loading_mb']:.2f} MB",
        f"RSS change during loading: "
        f"{loading_information['rss_change_during_loading_mb']:.2f} MB",
        f"Model parameters: "
        f"{loading_information['total_parameters']:,}",
        "",
        "INFERENCE BENCHMARKS",
        "-" * 70
    ]

    for row in benchmark_results:

        lines.append(
            f"{row['resolution']:15s} | "
            f"Updates: {row['recurrent_updates']:2d} | "
            f"Runtime: {row['mean_runtime_seconds']:.3f} s | "
            f"Peak RSS: {row['mean_peak_rss_mb']:.2f} MB | "
            f"Additional RSS: "
            f"{row['mean_additional_peak_memory_mb']:.2f} MB | "
            f"Mean EPE: {row['mean_epe']:.6f} px"
        )

    lines.extend([
        "",
        "FASTEST CONFIGURATION",
        f"{fastest['resolution']}, "
        f"{fastest['recurrent_updates']} updates",
        f"Runtime: {fastest['mean_runtime_seconds']:.3f} seconds",
        "",
        "LOWEST ADDITIONAL PEAK MEMORY",
        f"{lowest_memory['resolution']}, "
        f"{lowest_memory['recurrent_updates']} updates",
        f"Additional peak RSS: "
        f"{lowest_memory['mean_additional_peak_memory_mb']:.2f} MB",
        "",
        "HIGHEST ADDITIONAL PEAK MEMORY",
        f"{highest_memory['resolution']}, "
        f"{highest_memory['recurrent_updates']} updates",
        f"Additional peak RSS: "
        f"{highest_memory['mean_additional_peak_memory_mb']:.2f} MB",
        "",
        "METHODOLOGICAL NOTE",
        "-" * 70,
        "Memory values represent sampled process resident set size",
        "(RSS), not exact tensor allocation or total system memory.",
        "The additional peak RSS is the difference between the",
        "measured peak and the RSS immediately before inference.",
        "Sampling may miss very brief memory peaks.",
        "",
        "Results are based on one Sintel image pair and should not",
        "be generalized to all sequences without further evaluation."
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
# 16. MAIN EXECUTION
# ================================================================

def main():

    print("\n" + "=" * 70)
    print("STAGE 8 – TASK 4")
    print("CPU MEMORY PROFILING AND INFERENCE RESOURCE OPTIMIZATION")
    print("=" * 70)

    torch.set_num_threads(CPU_THREADS)

    save_hardware_information()

    # Verify required files.
    for path in [
        IMAGE1_PATH,
        IMAGE2_PATH,
        GT_FLOW_PATH
    ]:

        if not path.exists():
            raise FileNotFoundError(
                f"Required dataset file not found: {path}"
            )

    # Load dataset.
    image1 = load_image(IMAGE1_PATH)
    image2 = load_image(IMAGE2_PATH)
    ground_truth = load_flo_file(GT_FLOW_PATH)

    print("\nDataset loaded successfully.")
    print(f"Image shape: {image1.shape}")
    print(f"Ground-truth shape: {ground_truth.shape}")

    # Load model and measure its memory footprint.
    model, preprocessing, loading_information = load_model()

    save_model_memory(loading_information)

    # Experiment A: input resolution.
    print("\n" + "=" * 70)
    print("EXPERIMENT A – MEMORY VS INPUT RESOLUTION")
    print("=" * 70)

    for resolution_name, scale in RESOLUTION_CONFIGS.items():

        row = benchmark_configuration(
            model,
            image1,
            image2,
            preprocessing,
            ground_truth,
            resolution_name,
            scale,
            num_updates=12
        )

        benchmark_results.append(row)

    # Experiment B: recurrent updates at full resolution.
    print("\n" + "=" * 70)
    print("EXPERIMENT B – MEMORY VS RECURRENT UPDATES")
    print("=" * 70)

    for num_updates in UPDATE_CONFIGS:

        row = benchmark_configuration(
            model,
            image1,
            image2,
            preprocessing,
            ground_truth,
            "100_percent",
            1.0,
            num_updates=num_updates
        )

        benchmark_results.append(row)

    # Save measurements.
    save_benchmark_csv()

    # Generate visualizations.
    plot_memory_by_resolution()
    plot_memory_by_updates()
    plot_runtime_memory_tradeoff()

    # Save research findings.
    save_research_summary(loading_information)

    print("\n" + "=" * 70)
    print("STAGE 8 – TASK 4 COMPLETED")
    print("=" * 70)

    print(f"Results directory:\n{RESULTS_DIR}")


if __name__ == "__main__":
    main()
