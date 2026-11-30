
"""
====================================================================
STAGE 8 – TASK 6
FINAL PERFORMANCE ANALYSIS AND OPTIMIZATION RECOMMENDATIONS
====================================================================

Purpose:
    Consolidate the measured results from Stage 8 Tasks 1–5.

No new RAFT inference is performed.

Hardware:
    Intel Core i5-7200U
    2 cores / 4 logical processors
    CPU-only PyTorch

Model:
    Torchvision RAFT Large
    C_T_SKHT_V2
    5,257,536 parameters

Dataset:
    MPI-Sintel Training
    Selected Sintel sequences

Experiments consolidated:
    Task 1: CPU performance optimization
    Task 2: Recurrent update analysis
    Task 3: Multi-sequence resolution benchmarking
    Task 4: CPU memory profiling
    Task 5: Temporal consistency analysis

NOTE:
    Measurements from different tasks use different experiment
    scopes and must not be treated as directly interchangeable.
====================================================================
"""

import csv
import platform
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ================================================================
# 1. PROJECT CONFIGURATION
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

STAGE_8_ROOT = PROJECT_ROOT / "Stage_8"

RESULTS_ROOT = STAGE_8_ROOT / "results"

RESULTS_DIR = RESULTS_ROOT / "Task 6"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CPU_MODEL = "Intel Core i5-7200U"

MODEL_NAME = "Torchvision RAFT Large"

WEIGHTS_NAME = "C_T_SKHT_V2"


# ================================================================
# 2. TASK 1 – CPU PERFORMANCE RESULTS
# ================================================================

task1_resolution_results = [
    {
        "resolution": "100%",
        "scale": 1.0,
        "runtime_seconds": 9.510,
        "mean_epe": 0.121856
    },
    {
        "resolution": "75%",
        "scale": 0.75,
        "runtime_seconds": 5.216,
        "mean_epe": 0.157600
    },
    {
        "resolution": "50%",
        "scale": 0.50,
        "runtime_seconds": 2.419,
        "mean_epe": 0.230900
    }
]

task1_thread_results = [
    {
        "threads": 1,
        "runtime_seconds": 14.253,
        "mean_epe": 0.1219
    },
    {
        "threads": 2,
        "runtime_seconds": 10.437,
        "mean_epe": 0.1219
    },
    {
        "threads": 4,
        "runtime_seconds": 9.670,
        "mean_epe": 0.1219
    }
]

task1_inference_mode_results = [
    {
        "mode": "torch.no_grad",
        "runtime_seconds": 9.665
    },
    {
        "mode": "torch.inference_mode",
        "runtime_seconds": 9.289
    }
]


# ================================================================
# 3. TASK 2 – RECURRENT UPDATE RESULTS
# ================================================================

task2_update_results = [
    {
        "updates": 1,
        "runtime_seconds": 4.449,
        "mean_epe": 0.254335,
        "median_epe": 0.149103
    },
    {
        "updates": 2,
        "runtime_seconds": 3.8255,
        "mean_epe": 0.174072,
        "median_epe": 0.080515
    },
    {
        "updates": 4,
        "runtime_seconds": 4.8666,
        "mean_epe": 0.137201,
        "median_epe": 0.054226
    },
    {
        "updates": 6,
        "runtime_seconds": 6.4183,
        "mean_epe": 0.126054,
        "median_epe": 0.045549
    },
    {
        "updates": 8,
        "runtime_seconds": 7.3780,
        "mean_epe": 0.123341,
        "median_epe": 0.042928
    },
    {
        "updates": 12,
        "runtime_seconds": 9.2697,
        "mean_epe": 0.121856,
        "median_epe": 0.039741
    }
]


# ================================================================
# 4. TASK 3 – MULTI-SEQUENCE RESOLUTION RESULTS
# ================================================================

task3_resolution_results = [
    {
        "resolution": "100%",
        "scale": 1.0,
        "runtime_seconds": 9.9928,
        "weighted_epe": 1.077502,
        "weighted_median_epe": 0.116139
    },
    {
        "resolution": "75%",
        "scale": 0.75,
        "runtime_seconds": 5.4508,
        "weighted_epe": 1.263436,
        "weighted_median_epe": 0.160128
    },
    {
        "resolution": "50%",
        "scale": 0.50,
        "runtime_seconds": 2.6440,
        "weighted_epe": 2.297614,
        "weighted_median_epe": 0.266095
    }
]

task3_sequence_results = [
    {
        "sequence": "alley_1",
        "epe_100": 0.123256,
        "epe_75": 0.157888,
        "epe_50": 0.252489
    },
    {
        "sequence": "ambush_2",
        "epe_100": 2.559725,
        "epe_75": 3.270271,
        "epe_50": 5.928062
    },
    {
        "sequence": "ambush_4",
        "epe_100": 2.057235,
        "epe_75": 2.083138,
        "epe_50": 4.164881
    },
    {
        "sequence": "bamboo_1",
        "epe_100": 0.186797,
        "epe_75": 0.246755,
        "epe_50": 0.390068
    },
    {
        "sequence": "market_2",
        "epe_100": 0.460372,
        "epe_75": 0.559156,
        "epe_50": 0.752330
    }
]


# ================================================================
# 5. TASK 4 – MEMORY RESULTS
# ================================================================

task4_resolution_memory = [
    {
        "resolution": "100%",
        "updates": 12,
        "runtime_seconds": 9.325,
        "mean_epe": 0.121856,
        "peak_rss_mb": 1028.19,
        "additional_peak_rss_mb": 298.78
    },
    {
        "resolution": "75%",
        "updates": 12,
        "runtime_seconds": 5.090,
        "mean_epe": 0.157596,
        "peak_rss_mb": 646.12,
        "additional_peak_rss_mb": 117.15
    },
    {
        "resolution": "50%",
        "updates": 12,
        "runtime_seconds": 2.306,
        "mean_epe": 0.230871,
        "peak_rss_mb": 497.00,
        "additional_peak_rss_mb": 34.42
    }
]

task4_update_memory = [
    {
        "resolution": "100%",
        "updates": 4,
        "runtime_seconds": 4.808,
        "mean_epe": 0.137201,
        "additional_peak_rss_mb": 337.97
    },
    {
        "resolution": "100%",
        "updates": 8,
        "runtime_seconds": 7.151,
        "mean_epe": 0.123341,
        "additional_peak_rss_mb": 347.54
    },
    {
        "resolution": "100%",
        "updates": 12,
        "runtime_seconds": 9.134,
        "mean_epe": 0.121856,
        "additional_peak_rss_mb": 323.02
    }
]

task4_model_loading = {
    "rss_before_loading_mb": 324.96,
    "rss_after_loading_mb": 363.46,
    "rss_change_mb": 38.50,
    "parameters": 5257536
}


# ================================================================
# 6. TASK 5 – TEMPORAL CONSISTENCY RESULTS
# ================================================================

task5_sequence_results = [
    {
        "sequence": "alley_1",
        "mean_epe": 0.133774,
        "epe_std": 0.009973,
        "temporal_change_epe": 0.133067
    },
    {
        "sequence": "ambush_2",
        "mean_epe": 3.064964,
        "epe_std": 0.758124,
        "temporal_change_epe": 4.185097
    },
    {
        "sequence": "ambush_4",
        "mean_epe": 12.113063,
        "epe_std": 12.361086,
        "temporal_change_epe": 17.236700
    },
    {
        "sequence": "bamboo_1",
        "mean_epe": 0.191344,
        "epe_std": 0.010395,
        "temporal_change_epe": 0.195000
    },
    {
        "sequence": "market_2",
        "mean_epe": 0.700091,
        "epe_std": 0.205233,
        "temporal_change_epe": 1.037471
    }
]

task5_overall = {
    "total_pairs": 25,
    "temporal_comparisons": 20,
    "mean_pair_epe": 3.240647,
    "median_pair_epe": 0.809835,
    "std_pair_epe": 7.177318,
    "mean_temporal_change_epe": 4.557467,
    "median_temporal_change_epe": 0.883995
}


# ================================================================
# 7. VERIFY ORIGINAL RESULT FILES
# ================================================================

expected_files = [
    "Task 1/benchmark_results.csv",
    "Task 2/iteration_benchmark_results.csv",
    "Task 3/resolution_aggregate_results.csv",
    "Task 4/model_loading_memory.csv",
    "Task 4/memory_benchmark_results.csv",
    "Task 5/per_pair_temporal_results.csv",
    "Task 5/temporal_flow_change_results.csv",
    "Task 5/sequence_temporal_summary.csv"
]


def verify_source_files():

    rows = []

    for relative_path in expected_files:

        full_path = RESULTS_ROOT / relative_path

        rows.append({
            "source_file": relative_path,
            "exists": full_path.exists(),
            "status": (
                "Found"
                if full_path.exists()
                else "Not found – consolidated figures use recorded results"
            )
        })

    output_path = RESULTS_DIR / "source_file_inventory.csv"

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["source_file", "exists", "status"]
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nSOURCE FILE VERIFICATION")

    for row in rows:
        print(
            f"{row['status']}: {row['source_file']}"
        )

    return rows


# ================================================================
# 8. CSV EXPORT UTILITY
# ================================================================

def save_csv(filename, rows):

    if not rows:
        return

    output_path = RESULTS_DIR / filename

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {output_path}")


# ================================================================
# 9. CALCULATE OPTIMIZATION PERCENTAGES
# ================================================================

def calculate_optimization_metrics():

    full = task3_resolution_results[0]
    reduced = task3_resolution_results[1]
    half = task3_resolution_results[2]

    full_memory = task4_resolution_memory[0]
    reduced_memory = task4_resolution_memory[1]
    half_memory = task4_resolution_memory[2]

    resolution_metrics = []

    for base, memory in zip(
        task3_resolution_results,
        task4_resolution_memory
    ):

        runtime_saving = (
            1.0
            - base["runtime_seconds"] / full["runtime_seconds"]
        ) * 100

        epe_increase = (
            base["weighted_epe"] / full["weighted_epe"] - 1.0
        ) * 100

        memory_saving = (
            1.0
            - memory["additional_peak_rss_mb"]
            / full_memory["additional_peak_rss_mb"]
        ) * 100

        resolution_metrics.append({
            "resolution": base["resolution"],
            "runtime_seconds": base["runtime_seconds"],
            "weighted_epe": base["weighted_epe"],
            "runtime_saving_vs_full_percent": runtime_saving,
            "epe_increase_vs_full_percent": epe_increase,
            "additional_peak_rss_mb": memory[
                "additional_peak_rss_mb"
            ],
            "memory_saving_vs_full_percent": memory_saving
        })

    return resolution_metrics


# ================================================================
# 10. CHART 1 – UPDATE RUNTIME VS ACCURACY
# ================================================================

def plot_update_tradeoff():

    updates = [
        row["updates"]
        for row in task2_update_results
    ]

    runtime = [
        row["runtime_seconds"]
        for row in task2_update_results
    ]

    epe = [
        row["mean_epe"]
        for row in task2_update_results
    ]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.plot(
        updates,
        runtime,
        marker="o",
        label="Runtime"
    )

    ax1.set_xlabel("Recurrent updates")
    ax1.set_ylabel("Runtime (seconds)")
    ax1.set_xticks(updates)
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()

    ax2.plot(
        updates,
        epe,
        marker="s",
        label="Mean EPE"
    )

    ax2.set_ylabel("Mean EPE (pixels)")

    plt.title("RAFT Recurrent Updates: Runtime vs Accuracy")

    fig.tight_layout()

    plt.savefig(
        RESULTS_DIR / "final_update_tradeoff.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 11. CHART 2 – RESOLUTION TRADE-OFF
# ================================================================

def plot_resolution_tradeoff():

    labels = [
        row["resolution"]
        for row in task3_resolution_results
    ]

    runtime = [
        row["runtime_seconds"]
        for row in task3_resolution_results
    ]

    epe = [
        row["weighted_epe"]
        for row in task3_resolution_results
    ]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.plot(
        labels,
        runtime,
        marker="o",
        label="Runtime"
    )

    ax1.set_ylabel("Runtime (seconds)")
    ax1.set_xlabel("Input resolution")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()

    ax2.plot(
        labels,
        epe,
        marker="s",
        label="Weighted EPE"
    )

    ax2.set_ylabel("Weighted EPE (pixels)")

    plt.title("Multi-Sequence Resolution Speed–Accuracy Trade-off")

    fig.tight_layout()

    plt.savefig(
        RESULTS_DIR / "final_resolution_tradeoff.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 12. CHART 3 – MEMORY VS RESOLUTION
# ================================================================

def plot_memory_comparison():

    labels = [
        row["resolution"]
        for row in task4_resolution_memory
    ]

    memory = [
        row["additional_peak_rss_mb"]
        for row in task4_resolution_memory
    ]

    plt.figure(figsize=(9, 6))

    plt.bar(
        labels,
        memory
    )

    plt.title("RAFT Additional Peak Memory by Resolution")
    plt.xlabel("Input resolution")
    plt.ylabel("Additional peak RSS (MB)")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "final_memory_comparison.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 13. CHART 4 – TEMPORAL STABILITY
# ================================================================

def plot_temporal_stability():

    labels = [
        row["sequence"]
        for row in task5_sequence_results
    ]

    pair_epe = [
        row["mean_epe"]
        for row in task5_sequence_results
    ]

    temporal_epe = [
        row["temporal_change_epe"]
        for row in task5_sequence_results
    ]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(11, 6))

    plt.bar(
        x - width / 2,
        pair_epe,
        width,
        label="Mean pair EPE"
    )

    plt.bar(
        x + width / 2,
        temporal_epe,
        width,
        label="Temporal change EPE"
    )

    plt.xticks(x, labels)
    plt.ylabel("Error (pixels)")
    plt.title("RAFT Temporal Behaviour Across Sintel Sequences")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "final_temporal_stability.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 14. CHART 5 – SEQUENCE ACCURACY AT DIFFERENT RESOLUTIONS
# ================================================================

def plot_sequence_resolution():

    labels = [
        row["sequence"]
        for row in task3_sequence_results
    ]

    x = np.arange(len(labels))
    width = 0.25

    plt.figure(figsize=(12, 6))

    for index, key, label in [
        (0, "epe_100", "100%"),
        (1, "epe_75", "75%"),
        (2, "epe_50", "50%")
    ]:

        values = [
            row[key]
            for row in task3_sequence_results
        ]

        plt.bar(
            x + (index - 1) * width,
            values,
            width,
            label=label
        )

    plt.xticks(x, labels)
    plt.ylabel("Weighted EPE (pixels)")
    plt.title("Resolution Accuracy Across Sintel Sequences")
    plt.legend(title="Resolution")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "final_sequence_resolution.png",
        dpi=300
    )

    plt.close()


# ================================================================
# 15. FINAL RESEARCH REPORT
# ================================================================

def save_final_report(resolution_metrics, inventory):

    full = task3_resolution_results[0]
    reduced = task3_resolution_results[1]
    half = task3_resolution_results[2]

    fastest_update = min(
        task2_update_results,
        key=lambda row: row["runtime_seconds"]
    )

    most_accurate_update = min(
        task2_update_results,
        key=lambda row: row["mean_epe"]
    )

    most_challenging = max(
        task5_sequence_results,
        key=lambda row: row["mean_epe"]
    )

    most_stable = min(
        task5_sequence_results,
        key=lambda row: row["epe_std"]
    )

    lines = [
        "STAGE 8 – FINAL RESEARCH REPORT",
        "RAFT CPU PERFORMANCE, MEMORY AND TEMPORAL ANALYSIS",
        "=" * 76,
        "",
        "1. RESEARCH OBJECTIVE",
        "-" * 76,
        "Evaluate pretrained RAFT Large on CPU and investigate",
        "runtime, recurrent updates, resolution, memory consumption",
        "and temporal consistency.",
        "",
        "2. EXPERIMENTAL PLATFORM",
        "-" * 76,
        f"Processor: {CPU_MODEL}",
        "CPU: 2 cores / 4 logical processors",
        "Execution: CPU-only PyTorch",
        "PyTorch: 2.15.0+cpu",
        "Torchvision: 0.29.2+cpu",
        f"Model: {MODEL_NAME}",
        f"Weights: {WEIGHTS_NAME}",
        f"Parameters: {task4_model_loading['parameters']:,}",
        "Dataset: MPI-Sintel Training",
        "",
        "3. TASK 1 – CPU OPTIMIZATION",
        "-" * 76,
        "Thread experiment:",
        "1 thread: 14.253 seconds",
        "2 threads: 10.437 seconds",
        "4 threads: 9.670 seconds",
        "",
        "Four threads were the fastest tested configuration.",
        "",
        "Inference mode:",
        "torch.no_grad(): 9.665 seconds",
        "torch.inference_mode(): 9.289 seconds",
        "",
        "inference_mode provided a modest runtime improvement.",
        "",
        "4. TASK 2 – RECURRENT UPDATE ANALYSIS",
        "-" * 76
    ]

    for row in task2_update_results:

        lines.append(
            f"{row['updates']:2d} updates | "
            f"Runtime: {row['runtime_seconds']:.4f} s | "
            f"Mean EPE: {row['mean_epe']:.6f} px"
        )

    lines.extend([
        "",
        f"Fastest tested update count: "
        f"{fastest_update['updates']} updates",
        f"Lowest EPE: {most_accurate_update['updates']} updates",
        "Eight updates provided a useful compromise in this experiment.",
        "",
        "5. TASK 3 – MULTI-SEQUENCE RESOLUTION BENCHMARK",
        "-" * 76
    ])

    for row in task3_resolution_results:

        lines.append(
            f"{row['resolution']:5s} | "
            f"Runtime: {row['runtime_seconds']:.4f} s | "
            f"Weighted EPE: {row['weighted_epe']:.6f} px"
        )

    lines.extend([
        "",
        "75% resolution reduced runtime by approximately "
        f"{(1 - reduced['runtime_seconds'] / full['runtime_seconds']) * 100:.1f}%",
        "relative to full resolution, with a weighted EPE increase of "
        f"{(reduced['weighted_epe'] / full['weighted_epe'] - 1) * 100:.1f}%.",
        "",
        "50% resolution reduced runtime by approximately "
        f"{(1 - half['runtime_seconds'] / full['runtime_seconds']) * 100:.1f}%",
        "but increased weighted EPE by approximately "
        f"{(half['weighted_epe'] / full['weighted_epe'] - 1) * 100:.1f}%.",
        "",
        "6. TASK 4 – MEMORY PROFILING",
        "-" * 76,
        f"RSS before model loading: "
        f"{task4_model_loading['rss_before_loading_mb']:.2f} MB",
        f"RSS after model loading: "
        f"{task4_model_loading['rss_after_loading_mb']:.2f} MB",
        f"RSS increase during loading: "
        f"{task4_model_loading['rss_change_mb']:.2f} MB",
        ""
    ])

    for row in task4_resolution_memory:

        lines.append(
            f"{row['resolution']:5s} | "
            f"Additional peak RSS: "
            f"{row['additional_peak_rss_mb']:.2f} MB | "
            f"Runtime: {row['runtime_seconds']:.3f} s"
        )

    lines.extend([
        "",
        "Reducing resolution substantially reduced the measured",
        "additional peak process RSS.",
        "Memory values are sampled process RSS, not exact tensor memory.",
        "",
        "7. TASK 5 – TEMPORAL CONSISTENCY",
        "-" * 76,
        f"Image pairs: {task5_overall['total_pairs']}",
        f"Temporal comparisons: {task5_overall['temporal_comparisons']}",
        f"Mean pair EPE: {task5_overall['mean_pair_epe']:.6f} px",
        f"Median pair EPE: {task5_overall['median_pair_epe']:.6f} px",
        f"Mean temporal change EPE: "
        f"{task5_overall['mean_temporal_change_epe']:.6f} px",
        "",
        "Sequence-level results:"
    ])

    for row in task5_sequence_results:

        lines.append(
            f"{row['sequence']:12s} | "
            f"Mean EPE: {row['mean_epe']:.6f} | "
            f"Temporal change EPE: "
            f"{row['temporal_change_epe']:.6f}"
        )

    lines.extend([
        "",
        f"Most challenging selected sequence: "
        f"{most_challenging['sequence']}",
        f"Most stable by pair-EPE standard deviation: "
        f"{most_stable['sequence']}",
        "",
        "8. FINAL OPTIMIZATION RECOMMENDATIONS",
        "-" * 76,
        "",
        "ACCURACY-ORIENTED CONFIGURATION",
        "- Full input resolution",
        "- 12 recurrent updates",
        "- Four CPU threads",
        "- torch.inference_mode()",
        "",
        "BALANCED CPU CONFIGURATION",
        "- 75% input resolution",
        "- 8 recurrent updates",
        "- Four CPU threads",
        "- torch.inference_mode()",
        "",
        "SPEED-ORIENTED CONFIGURATION",
        "- 50% input resolution",
        "- 2 or 4 recurrent updates, depending on accuracy needs",
        "- Four CPU threads",
        "- torch.inference_mode()",
        "",
        "These configurations are recommendations based on separate",
        "experiments. The combined configurations were not jointly",
        "benchmarked, so their exact runtime and accuracy are unknown.",
        "",
        "9. LIMITATIONS",
        "-" * 76,
        "- Experiments use selected Sintel training sequences.",
        "- Some tasks use different image pairs and evaluation scopes.",
        "- Runtime can vary with CPU load and system conditions.",
        "- Memory RSS sampling can miss short-lived peaks.",
        "- Temporal metrics are not a complete occlusion-aware benchmark.",
        "- Results are not official Sintel or KITTI test-server scores.",
        "",
        "10. FINAL CONCLUSION",
        "-" * 76,
        "Pretrained RAFT Large can produce highly accurate optical flow",
        "on CPU, but full-resolution inference has substantial runtime",
        "and memory requirements on this laptop.",
        "",
        "Input resolution is the strongest tested practical lever for",
        "reducing runtime and memory. Recurrent update count provides",
        "a further accuracy-runtime trade-off.",
        "",
        "The selected Sintel sequences show that performance varies",
        "substantially with scene content and motion difficulty.",
        "",
        "A balanced deployment should consider resolution, update count,",
        "available memory and the accuracy required by the application.",
        "",
        "11. SOURCE FILE VERIFICATION",
        "-" * 76
    ])

    for row in inventory:

        lines.append(
            f"{row['status']}: {row['source_file']}"
        )

    output_path = RESULTS_DIR / "final_research_report.txt"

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

    print("\n" + "=" * 76)
    print("STAGE 8 – TASK 6")
    print("FINAL PERFORMANCE ANALYSIS AND OPTIMIZATION RECOMMENDATIONS")
    print("=" * 76)

    print(f"Operating system: {platform.platform()}")
    print(f"Processor: {platform.processor()}")

    inventory = verify_source_files()

    # Export all consolidated data.
    save_csv(
        "task1_cpu_resolution_results.csv",
        task1_resolution_results
    )

    save_csv(
        "task1_cpu_thread_results.csv",
        task1_thread_results
    )

    save_csv(
        "task2_update_results.csv",
        task2_update_results
    )

    save_csv(
        "task3_resolution_results.csv",
        task3_resolution_results
    )

    save_csv(
        "task3_sequence_results.csv",
        task3_sequence_results
    )

    save_csv(
        "task4_memory_resolution_results.csv",
        task4_resolution_memory
    )

    save_csv(
        "task4_memory_update_results.csv",
        task4_update_memory
    )

    save_csv(
        "task5_temporal_sequence_results.csv",
        task5_sequence_results
    )

    resolution_metrics = calculate_optimization_metrics()

    save_csv(
        "final_resolution_optimization_metrics.csv",
        resolution_metrics
    )

    # Generate charts.
    plot_update_tradeoff()
    plot_resolution_tradeoff()
    plot_memory_comparison()
    plot_temporal_stability()
    plot_sequence_resolution()

    # Generate final report.
    save_final_report(
        resolution_metrics,
        inventory
    )

    print("\n" + "=" * 76)
    print("STAGE 8 – TASK 6 COMPLETED")
    print("=" * 76)

    print(f"Output directory:\n{RESULTS_DIR}")

    print("\nGenerated final analysis:")
    print("- Consolidated CSV files")
    print("- Five research comparison charts")
    print("- Source file inventory")
    print("- Final research report")


if __name__ == "__main__":
    main()
