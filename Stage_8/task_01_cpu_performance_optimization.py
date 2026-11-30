
"""
====================================================================
STAGE 8 – TASK 1
CPU Performance Optimization and Benchmarking of Pretrained RAFT
====================================================================

Research objectives:
1. Establish a CPU inference baseline for pretrained RAFT Large.
2. Benchmark different PyTorch CPU thread configurations.
3. Compare torch.no_grad() with torch.inference_mode().
4. Measure the effect of input resolution on inference runtime.
5. Evaluate prediction consistency and Sintel ground-truth accuracy.
6. Save benchmark results, hardware information and visualizations.

Model:
    torchvision RAFT Large
    Weights: C_T_SKHT_V2

Dataset:
    MPI-Sintel Training – Final Pass
    Sequence: alley_1
    Pair: frame_0001.png -> frame_0002.png

All experiments run on CPU.
====================================================================
"""

import csv
import os
import time
import struct
import platform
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
# 1. PROJECT CONFIGURATION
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

RESULTS_DIR = PROJECT_ROOT / "Stage_8" / "results" / "Task 1"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

# Keep the experiment manageable on this laptop.
THREAD_COUNTS = [1, 2, 4]
REPEATS = 2
WARMUP_RUNS = 1

RESOLUTIONS = {
    "100_percent": 1.0,
    "75_percent": 0.75,
    "50_percent": 0.50,
}


# ================================================================
# 2. SYSTEM INFORMATION
# ================================================================

def save_hardware_information():

    information = []

    information.append("STAGE 8 – TASK 1")
    information.append("CPU Performance Optimization and Benchmarking")
    information.append("=" * 65)

    information.append(f"Operating system: {platform.platform()}")
    information.append(f"Processor: {platform.processor()}")
    information.append(f"Logical CPU count: {os.cpu_count()}")
    information.append(f"PyTorch version: {torch.__version__}")
    information.append(f"Torchvision version: {torchvision.__version__}")
    information.append(f"CUDA available: {torch.cuda.is_available()}")
    information.append(f"Execution device: {DEVICE}")
    information.append(f"Initial CPU threads: {torch.get_num_threads()}")
    information.append(
        f"Initial inter-op threads: {torch.get_num_interop_threads()}"
    )

    information.append("")
    information.append("Experiment configuration")
    information.append(f"Thread counts: {THREAD_COUNTS}")
    information.append(f"Timed repetitions: {REPEATS}")
    information.append(f"Warm-up runs: {WARMUP_RUNS}")
    information.append(f"Resolution settings: {RESOLUTIONS}")

    output = "\n".join(information)

    with open(
        RESULTS_DIR / "hardware_info.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(output)

    print(output)


# ================================================================
# 3. LOAD PRETRAINED RAFT MODEL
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
    print(f"Device: {DEVICE}")

    return model, preprocessing


# ================================================================
# 4. LOAD SINTEL IMAGES AND GROUND TRUTH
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
        raise FileNotFoundError(f"Ground-truth flow not found: {path}")

    with open(path, "rb") as file:

        magic = struct.unpack("f", file.read(4))[0]

        if magic != 202021.25:
            raise ValueError("Invalid .flo file format")

        width = struct.unpack("i", file.read(4))[0]
        height = struct.unpack("i", file.read(4))[0]

        data = np.fromfile(
            file,
            dtype=np.float32,
            count=height * width * 2
        )

    return data.reshape(height, width, 2)


# ================================================================
# 5. PREPARE INPUTS
# ================================================================

def prepare_inputs(
    image1,
    image2,
    preprocessing,
    scale=1.0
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

    image1, image2 = preprocessing(image1, image2)

    image1 = image1.unsqueeze(0).to(DEVICE)
    image2 = image2.unsqueeze(0).to(DEVICE)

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

    return (
        image1,
        image2,
        original_height,
        original_width,
        height,
        width
    )


# ================================================================
# 6. RAFT INFERENCE
# ================================================================

def run_inference(
    model,
    image1,
    image2,
    preprocessing,
    scale=1.0,
    inference_mode=True
):

    (
        input1,
        input2,
        original_height,
        original_width,
        resized_height,
        resized_width
    ) = prepare_inputs(
        image1,
        image2,
        preprocessing,
        scale
    )

    start_time = time.perf_counter()

    if inference_mode:

        with torch.inference_mode():
            predictions = model(input1, input2)

    else:

        with torch.no_grad():
            predictions = model(input1, input2)

    elapsed_time = time.perf_counter() - start_time

    flow = predictions[-1]

    flow = flow[
        :,
        :,
        :resized_height,
        :resized_width
    ]

    # Return the flow to the original image resolution.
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

    return flow.cpu().numpy(), elapsed_time


# ================================================================
# 7. MEMORY MONITORING
# ================================================================

def get_process_memory_mb():

    try:
        import psutil

        process = psutil.Process(os.getpid())

        return process.memory_info().rss / (1024 ** 2)

    except ImportError:

        return float("nan")


# ================================================================
# 8. ERROR AND CONSISTENCY METRICS
# ================================================================

def calculate_metrics(predicted_flow, ground_truth):

    difference = predicted_flow - ground_truth

    endpoint_error = np.sqrt(
        np.sum(difference ** 2, axis=2)
    )

    return {
        "mean_epe": float(np.mean(endpoint_error)),
        "median_epe": float(np.median(endpoint_error)),
        "epe_below_1": float(
            np.mean(endpoint_error < 1.0) * 100
        ),
        "epe_below_3": float(
            np.mean(endpoint_error < 3.0) * 100
        ),
        "epe_below_5": float(
            np.mean(endpoint_error < 5.0) * 100
        )
    }


def calculate_flow_consistency(flow, reference_flow):

    difference = np.linalg.norm(
        flow - reference_flow,
        axis=2
    )

    return {
        "mean_difference": float(np.mean(difference)),
        "median_difference": float(np.median(difference)),
        "max_difference": float(np.max(difference))
    }


# ================================================================
# 9. BENCHMARK HELPER
# ================================================================

def benchmark_configuration(
    model,
    image1,
    image2,
    preprocessing,
    scale,
    inference_mode,
    repeats=REPEATS,
    warmups=WARMUP_RUNS
):

    for _ in range(warmups):

        run_inference(
            model,
            image1,
            image2,
            preprocessing,
            scale,
            inference_mode
        )

    times = []
    memory_values = []
    final_flow = None

    for repetition in range(repeats):

        memory_before = get_process_memory_mb()

        flow, elapsed = run_inference(
            model,
            image1,
            image2,
            preprocessing,
            scale,
            inference_mode
        )

        memory_after = get_process_memory_mb()

        times.append(elapsed)

        if not np.isnan(memory_after):
            memory_values.append(memory_after)

        final_flow = flow

        print(
            f"    Run {repetition + 1}/{repeats}: "
            f"{elapsed:.3f} seconds"
        )

    return {
        "mean_runtime": float(np.mean(times)),
        "std_runtime": float(np.std(times)),
        "mean_memory_mb": (
            float(np.mean(memory_values))
            if memory_values else float("nan")
        ),
        "flow": final_flow
    }


# ================================================================
# 10. SAVE CSV RESULTS
# ================================================================

benchmark_rows = []


def add_result(
    experiment,
    threads,
    inference_mode,
    resolution,
    result,
    metrics=None,
    consistency=None
):

    row = {
        "experiment": experiment,
        "cpu_threads": threads,
        "inference_mode": inference_mode,
        "resolution": resolution,
        "mean_runtime_seconds": result["mean_runtime"],
        "std_runtime_seconds": result["std_runtime"],
        "mean_process_rss_mb": result["mean_memory_mb"]
    }

    if metrics:

        row.update(metrics)

    if consistency:

        row.update(consistency)

    benchmark_rows.append(row)



def save_csv():

    if not benchmark_rows:
        return

    output_path = RESULTS_DIR / "benchmark_results.csv"

    # Collect every column used by every experiment.
    fieldnames = list(dict.fromkeys(
        key
        for row in benchmark_rows
        for key in row.keys()
    ))

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(benchmark_rows)

    print(f"\nCSV saved: {output_path}")

# ================================================================
# 11. EXPERIMENT A – CPU THREAD OPTIMIZATION
# ================================================================

def experiment_thread_optimization(
    model,
    image1,
    image2,
    preprocessing,
    ground_truth
):

    print("\n" + "=" * 65)
    print("EXPERIMENT A – CPU THREAD OPTIMIZATION")
    print("=" * 65)

    thread_results = {}

    for thread_count in THREAD_COUNTS:

        print(f"\nTesting {thread_count} CPU thread(s)...")

        torch.set_num_threads(thread_count)

        result = benchmark_configuration(
            model,
            image1,
            image2,
            preprocessing,
            scale=1.0,
            inference_mode=True
        )

        metrics = calculate_metrics(
            result["flow"],
            ground_truth
        )

        thread_results[thread_count] = result

        add_result(
            experiment="CPU_thread_optimization",
            threads=thread_count,
            inference_mode="inference_mode",
            resolution="100_percent",
            result=result,
            metrics=metrics
        )

        print(
            f"Mean runtime: {result['mean_runtime']:.3f} seconds"
        )

        print(
            f"Mean EPE: {metrics['mean_epe']:.4f} pixels"
        )

    best_threads = min(
        thread_results,
        key=lambda count: thread_results[count]["mean_runtime"]
    )

    print(f"\nFastest tested configuration: {best_threads} threads")

    return best_threads, thread_results


# ================================================================
# 12. EXPERIMENT B – INFERENCE EXECUTION MODE
# ================================================================

def experiment_inference_modes(
    model,
    image1,
    image2,
    preprocessing,
    ground_truth,
    best_threads
):

    print("\n" + "=" * 65)
    print("EXPERIMENT B – INFERENCE EXECUTION MODE")
    print("=" * 65)

    torch.set_num_threads(best_threads)

    results = {}

    modes = [
        ("no_grad", False),
        ("inference_mode", True)
    ]

    for mode_name, use_inference_mode in modes:

        print(f"\nTesting {mode_name}...")

        result = benchmark_configuration(
            model,
            image1,
            image2,
            preprocessing,
            scale=1.0,
            inference_mode=use_inference_mode
        )

        metrics = calculate_metrics(
            result["flow"],
            ground_truth
        )

        results[mode_name] = result

        add_result(
            experiment="inference_execution_mode",
            threads=best_threads,
            inference_mode=mode_name,
            resolution="100_percent",
            result=result,
            metrics=metrics
        )

        print(
            f"Mean runtime: {result['mean_runtime']:.3f} seconds"
        )

    return results


# ================================================================
# 13. EXPERIMENT C – INPUT RESOLUTION
# ================================================================

def experiment_resolution(
    model,
    image1,
    image2,
    preprocessing,
    ground_truth,
    best_threads
):

    print("\n" + "=" * 65)
    print("EXPERIMENT C – INPUT RESOLUTION")
    print("=" * 65)

    torch.set_num_threads(best_threads)

    resolution_results = {}

    for resolution_name, scale in RESOLUTIONS.items():

        print(f"\nTesting resolution: {resolution_name}")

        result = benchmark_configuration(
            model,
            image1,
            image2,
            preprocessing,
            scale=scale,
            inference_mode=True
        )

        metrics = calculate_metrics(
            result["flow"],
            ground_truth
        )

        resolution_results[resolution_name] = result

        add_result(
            experiment="input_resolution",
            threads=best_threads,
            inference_mode="inference_mode",
            resolution=resolution_name,
            result=result,
            metrics=metrics
        )

        print(
            f"Mean runtime: {result['mean_runtime']:.3f} seconds"
        )

        print(
            f"Mean EPE: {metrics['mean_epe']:.4f} pixels"
        )

    return resolution_results


# ================================================================
# 14. VISUALIZATION
# ================================================================

def save_runtime_chart(thread_results, mode_results, resolution_results):

    labels = []
    runtimes = []

    for count, result in thread_results.items():

        labels.append(f"{count} threads")
        runtimes.append(result["mean_runtime"])

    for name, result in mode_results.items():

        labels.append(name)
        runtimes.append(result["mean_runtime"])

    for name, result in resolution_results.items():

        labels.append(name)
        runtimes.append(result["mean_runtime"])

    plt.figure(figsize=(12, 6))

    plt.bar(labels, runtimes)

    plt.title("RAFT CPU Inference Runtime Comparison")
    plt.xlabel("Experiment Configuration")
    plt.ylabel("Mean Runtime (seconds)")

    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "runtime_comparison.png",
        dpi=300
    )

    plt.close()


def save_memory_chart(
    thread_results,
    mode_results,
    resolution_results
):

    labels = []
    memory = []

    all_results = [
        ("Thread", thread_results),
        ("Mode", mode_results),
        ("Resolution", resolution_results)
    ]

    for category, results in all_results:

        for name, result in results.items():

            value = result["mean_memory_mb"]

            if not np.isnan(value):

                labels.append(f"{category}: {name}")
                memory.append(value)

    if not memory:
        print("Memory chart skipped: psutil is not installed.")
        return

    plt.figure(figsize=(12, 6))

    plt.bar(labels, memory)

    plt.title("RAFT Process Memory Usage")
    plt.xlabel("Experiment Configuration")
    plt.ylabel("Process RSS (MB)")

    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "memory_comparison.png",
        dpi=300
    )

    plt.close()


def save_flow_consistency_chart(resolution_results, reference_flow):

    labels = []
    mean_differences = []

    for name, result in resolution_results.items():

        consistency = calculate_flow_consistency(
            result["flow"],
            reference_flow
        )

        labels.append(name)
        mean_differences.append(
            consistency["mean_difference"]
        )

        add_result(
            experiment="flow_consistency",
            threads="best",
            inference_mode="inference_mode",
            resolution=name,
            result=result,
            consistency=consistency
        )

    plt.figure(figsize=(9, 5))

    plt.bar(labels, mean_differences)

    plt.title("Flow Prediction Difference from Full-Resolution RAFT")
    plt.xlabel("Input Resolution")
    plt.ylabel("Mean Flow Difference (pixels)")

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "flow_consistency.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 15. MAIN EXECUTION
# ================================================================

def main():

    print("\n" + "=" * 70)
    print("STAGE 8 – TASK 1")
    print("CPU PERFORMANCE OPTIMIZATION AND BENCHMARKING OF RAFT")
    print("=" * 70)

    save_hardware_information()

    if not IMAGE1_PATH.exists():
        raise FileNotFoundError(
            f"Sintel image not found: {IMAGE1_PATH}"
        )

    if not IMAGE2_PATH.exists():
        raise FileNotFoundError(
            f"Sintel image not found: {IMAGE2_PATH}"
        )

    if not GT_FLOW_PATH.exists():
        raise FileNotFoundError(
            f"Sintel ground truth not found: {GT_FLOW_PATH}"
        )

    image1 = load_image(IMAGE1_PATH)
    image2 = load_image(IMAGE2_PATH)
    ground_truth = load_flo_file(GT_FLOW_PATH)

    print("\nDataset loaded successfully.")
    print(f"Image shape: {image1.shape}")
    print(f"Ground-truth shape: {ground_truth.shape}")

    model, preprocessing = load_model()

    initial_threads = torch.get_num_threads()

    try:

        # Experiment A: CPU thread optimization.
        best_threads, thread_results = (
            experiment_thread_optimization(
                model,
                image1,
                image2,
                preprocessing,
                ground_truth
            )
        )

        # Experiment B: inference execution mode.
        mode_results = experiment_inference_modes(
            model,
            image1,
            image2,
            preprocessing,
            ground_truth,
            best_threads
        )

        # Experiment C: input resolution.
        resolution_results = experiment_resolution(
            model,
            image1,
            image2,
            preprocessing,
            ground_truth,
            best_threads
        )

        # Full-resolution reference flow.
        reference_flow = resolution_results["100_percent"]["flow"]

        # Save visualizations.
        save_runtime_chart(
            thread_results,
            mode_results,
            resolution_results
        )

        save_memory_chart(
            thread_results,
            mode_results,
            resolution_results
        )

        save_flow_consistency_chart(
            resolution_results,
            reference_flow
        )

        save_csv()

        print("\n" + "=" * 70)
        print("TASK 1 COMPLETED")
        print("=" * 70)

        print(f"Best tested CPU thread count: {best_threads}")

        print(
            "Full-resolution mean EPE:",
            calculate_metrics(
                reference_flow,
                ground_truth
            )["mean_epe"]
        )

        print(f"\nResults saved in:\n{RESULTS_DIR}")

    finally:

        torch.set_num_threads(initial_threads)


if __name__ == "__main__":
    main()
