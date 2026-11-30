
"""
STAGE 7 - TASK 6
CROSS-DATASET BENCHMARKING AND FINAL RAFT ANALYSIS

Uses completed results from:
- Task 2: Matched classical vs RAFT benchmark on one KITTI
  and one Sintel pair.
- Task 4: Ten-pair KITTI quantitative evaluation.
- Task 5: Fifty-pair, ten-sequence Sintel RAFT evaluation.

No model inference is performed in this script.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TASK5_DIR = ROOT / "Stage_7" / "results" / "Task 5"

OUTPUT_DIR = ROOT / "Stage_7" / "results" / "Task 6"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# COMPLETED TASK 4: KITTI 10-PAIR AGGREGATE RESULTS
# ============================================================

kitti_results = [
    {
        "algorithm": "Farneback",
        "mean_epe": 32.812877,
        "fl_all_percent": 64.0789,
        "runtime_seconds": 0.274,
    },
    {
        "algorithm": "Horn-Schunck",
        "mean_epe": 45.335139,
        "fl_all_percent": 96.8770,
        "runtime_seconds": 2.139,
    },
    {
        "algorithm": "TV-L1",
        "mean_epe": 40.408578,
        "fl_all_percent": 81.5291,
        "runtime_seconds": 34.376,
    },
    {
        "algorithm": "DIS Medium",
        "mean_epe": 21.499346,
        "fl_all_percent": 43.1070,
        "runtime_seconds": 0.092,
    },
    {
        "algorithm": "RAFT Large",
        "mean_epe": 1.868378,
        "fl_all_percent": 6.7752,
        "runtime_seconds": 11.264,
    },
]

kitti_df = pd.DataFrame(kitti_results)
kitti_df["dataset"] = "KITTI"
kitti_df["evaluation"] = "10 selected pairs"


# ============================================================
# COMPLETED TASK 2: MATCHED SINTEL PAIR
# ============================================================

sintel_matched_results = [
    {
        "algorithm": "Farneback",
        "mean_epe": 1.044189,
        "runtime_seconds": 0.139904,
    },
    {
        "algorithm": "Horn-Schunck",
        "mean_epe": 2.747978,
        "runtime_seconds": 1.428085,
    },
    {
        "algorithm": "TV-L1",
        "mean_epe": 0.320577,
        "runtime_seconds": 3.318036,
    },
    {
        "algorithm": "DIS Medium",
        "mean_epe": 0.292943,
        "runtime_seconds": 0.066710,
    },
    {
        "algorithm": "RAFT Large",
        "mean_epe": 0.117667,
        "runtime_seconds": 11.569758,
    },
]

sintel_matched_df = pd.DataFrame(
    sintel_matched_results
)

sintel_matched_df["dataset"] = "MPI-Sintel"
sintel_matched_df["evaluation"] = (
    "One matched alley_1 pair"
)

sintel_matched_df["fl_all_percent"] = np.nan


# ============================================================
# LOAD TASK 5: MULTI-SEQUENCE SINTEL RESULTS
# ============================================================

pair_csv = TASK5_DIR / "per_pair_results.csv"
sequence_csv = TASK5_DIR / "sequence_results.csv"
aggregate_csv = TASK5_DIR / "aggregate_results.csv"

for path in [pair_csv, sequence_csv, aggregate_csv]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required Task 5 result not found: {path}"
        )

pair_df = pd.read_csv(pair_csv)
sequence_df = pd.read_csv(sequence_csv)
aggregate_df = pd.read_csv(aggregate_csv)

required_pair_columns = {
    "sequence",
    "frame",
    "mean_epe",
    "median_epe",
    "runtime_seconds",
    "valid_pixels",
}

missing = required_pair_columns - set(pair_df.columns)

if missing:
    raise ValueError(
        f"Task 5 per-pair CSV is missing columns: {missing}"
    )

required_sequence_columns = {
    "sequence",
    "weighted_mean_epe",
    "image_pairs",
}

missing = required_sequence_columns - set(sequence_df.columns)

if missing:
    raise ValueError(
        f"Task 5 sequence CSV is missing columns: {missing}"
    )

if len(aggregate_df) != 1:
    raise ValueError(
        "Task 5 aggregate CSV should contain one summary row."
    )

raft_sintel = aggregate_df.iloc[0]

print("=" * 70)
print("TASK 5 SINTEL RESULTS LOADED")
print("=" * 70)

print("Sequences:", int(raft_sintel["sequences"]))
print("Image pairs:", int(raft_sintel["image_pairs"]))
print(
    "Weighted mean EPE:",
    f"{raft_sintel['weighted_mean_epe']:.6f}"
)
print(
    "Mean runtime:",
    f"{raft_sintel['mean_runtime_seconds']:.3f}s"
)


# ============================================================
# COMPARATIVE DATA EXPORT
# ============================================================

comparison_df = pd.concat(
    [kitti_df, sintel_matched_df],
    ignore_index=True
)

comparison_df.to_csv(
    OUTPUT_DIR / "matched_algorithm_comparison.csv",
    index=False
)

sequence_df.to_csv(
    OUTPUT_DIR / "sintel_sequence_summary.csv",
    index=False
)

pair_df.to_csv(
    OUTPUT_DIR / "sintel_50_pair_summary.csv",
    index=False
)


# ============================================================
# CHART 1: KITTI ACCURACY
# ============================================================

plt.figure(figsize=(10, 6))

plt.bar(
    kitti_df["algorithm"],
    kitti_df["mean_epe"]
)

plt.ylabel("Weighted Mean EPE (pixels)")
plt.xlabel("Optical Flow Algorithm")
plt.title(
    "KITTI: Classical Optical Flow vs Pretrained RAFT"
)

plt.xticks(rotation=20, ha="right")

for index, value in enumerate(kitti_df["mean_epe"]):
    plt.text(
        index,
        value,
        f"{value:.2f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "kitti_accuracy_comparison.png",
    dpi=180
)

plt.close()


# ============================================================
# CHART 2: SINTEL MATCHED PAIR ACCURACY
# ============================================================

plt.figure(figsize=(10, 6))

plt.bar(
    sintel_matched_df["algorithm"],
    sintel_matched_df["mean_epe"]
)

plt.ylabel("Mean EPE (pixels)")
plt.xlabel("Optical Flow Algorithm")
plt.title(
    "MPI-Sintel: Matched Single-Pair Accuracy Comparison"
)

plt.xticks(rotation=20, ha="right")

for index, value in enumerate(
    sintel_matched_df["mean_epe"]
):
    plt.text(
        index,
        value,
        f"{value:.3f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "sintel_matched_pair_accuracy.png",
    dpi=180
)

plt.close()


# ============================================================
# CHART 3: KITTI RUNTIME
# ============================================================

plt.figure(figsize=(10, 6))

plt.bar(
    kitti_df["algorithm"],
    kitti_df["runtime_seconds"]
)

plt.ylabel("Average Runtime (seconds)")
plt.xlabel("Optical Flow Algorithm")
plt.title(
    "KITTI: Runtime Comparison Across Ten Image Pairs"
)

plt.xticks(rotation=20, ha="right")
plt.yscale("log")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "kitti_runtime_comparison.png",
    dpi=180
)

plt.close()


# ============================================================
# CHART 4: SINTEL SEQUENCE PERFORMANCE
# ============================================================

sequence_df = sequence_df.sort_values(
    "weighted_mean_epe"
)

plt.figure(figsize=(12, 6))

bars = plt.bar(
    sequence_df["sequence"],
    sequence_df["weighted_mean_epe"]
)

plt.ylabel("Weighted Mean EPE (pixels)")
plt.xlabel("Sintel Sequence")
plt.title(
    "RAFT Large: Performance Across Ten Sintel Sequences"
)

plt.xticks(rotation=35, ha="right")

for bar, value in zip(
    bars,
    sequence_df["weighted_mean_epe"]
):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.2f}",
        ha="center",
        va="bottom",
        fontsize=8
    )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "sintel_sequence_performance.png",
    dpi=180
)

plt.close()


# ============================================================
# CHART 5: OCCLUSION SENSITIVITY
# ============================================================

occlusion_values = [
    float(raft_sintel["weighted_non_occluded_mean_epe"]),
    float(raft_sintel["weighted_occluded_mean_epe"]),
]

plt.figure(figsize=(7, 5))

plt.bar(
    ["Non-occluded", "Occluded"],
    occlusion_values
)

plt.ylabel("Weighted Mean EPE (pixels)")
plt.title(
    "RAFT Large: Sintel Occlusion Sensitivity"
)

for index, value in enumerate(occlusion_values):
    plt.text(
        index,
        value,
        f"{value:.3f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "sintel_occlusion_comparison.png",
    dpi=180
)

plt.close()


# ============================================================
# FINAL NUMERICAL SUMMARY
# ============================================================

best_kitti = kitti_df.loc[
    kitti_df["mean_epe"].idxmin()
]

best_sintel = sintel_matched_df.loc[
    sintel_matched_df["mean_epe"].idxmin()
]

occlusion_ratio = (
    float(raft_sintel["weighted_occluded_mean_epe"])
    /
    float(raft_sintel["weighted_non_occluded_mean_epe"])
)

summary = {
    "KITTI_pairs": 10,
    "KITTI_best_algorithm": best_kitti["algorithm"],
    "KITTI_best_mean_EPE": best_kitti["mean_epe"],
    "Sintel_matched_pairs": 1,
    "Sintel_matched_best_algorithm": best_sintel["algorithm"],
    "Sintel_matched_best_mean_EPE": best_sintel["mean_epe"],
    "Sintel_sequences": int(raft_sintel["sequences"]),
    "Sintel_50_pair_count": int(raft_sintel["image_pairs"]),
    "Sintel_weighted_mean_EPE": float(
        raft_sintel["weighted_mean_epe"]
    ),
    "Sintel_mean_pair_EPE": float(
        raft_sintel["mean_pair_epe"]
    ),
    "Sintel_mean_runtime_seconds": float(
        raft_sintel["mean_runtime_seconds"]
    ),
    "Sintel_occluded_mean_EPE": float(
        raft_sintel["weighted_occluded_mean_epe"]
    ),
    "Sintel_non_occluded_mean_EPE": float(
        raft_sintel["weighted_non_occluded_mean_epe"]
    ),
    "Sintel_occlusion_error_ratio": occlusion_ratio,
}

pd.DataFrame([summary]).to_csv(
    OUTPUT_DIR / "final_experimental_summary.csv",
    index=False
)


# ============================================================
# FINAL RESEARCH NOTES
# ============================================================

notes = f"""
STAGE 7 - TASK 6
CROSS-DATASET BENCHMARKING AND FINAL RAFT ANALYSIS

1. KITTI QUANTITATIVE BENCHMARK

Evaluation:
10 selected KITTI training image pairs.

Best algorithm by weighted mean EPE:
{best_kitti['algorithm']}

Weighted mean EPE:
{best_kitti['mean_epe']:.6f} pixels

KITTI RAFT:
Mean EPE = {kitti_df.loc[
    kitti_df['algorithm'] == 'RAFT Large',
    'mean_epe'
].iloc[0]:.6f} pixels

Fl-all = {kitti_df.loc[
    kitti_df['algorithm'] == 'RAFT Large',
    'fl_all_percent'
].iloc[0]:.4f} percent


2. SINTEL MATCHED-PAIR BENCHMARK

Evaluation:
One matched alley_1 frame pair.

Best algorithm:
{best_sintel['algorithm']}

Mean EPE:
{best_sintel['mean_epe']:.6f} pixels


3. SINTEL MULTI-SEQUENCE RAFT EVALUATION

Sequences:
{int(raft_sintel['sequences'])}

Image pairs:
{int(raft_sintel['image_pairs'])}

Valid pixels:
{int(raft_sintel['total_valid_pixels'])}

Weighted mean EPE:
{raft_sintel['weighted_mean_epe']:.6f} pixels

Mean pair EPE:
{raft_sintel['mean_pair_epe']:.6f} pixels

Mean runtime:
{raft_sintel['mean_runtime_seconds']:.3f} seconds


4. OCCLUSION ANALYSIS

Occluded EPE:
{raft_sintel['weighted_occluded_mean_epe']:.6f} pixels

Non-occluded EPE:
{raft_sintel['weighted_non_occluded_mean_epe']:.6f} pixels

Occlusion error ratio:
{occlusion_ratio:.3f}


5. RESEARCH LIMITATIONS

- KITTI results use ten selected training pairs, not the
  official KITTI test-server benchmark.
- The multi-sequence Sintel experiment uses ten selected
  training sequences and five transitions per sequence.
- The matched classical-vs-RAFT Sintel comparison uses
  only one pair.
- The multi-sequence Sintel experiment evaluates RAFT only.
- Runtime measurements are from CPU inference and depend
  on hardware and system load.
- Results from different datasets should not be directly
  interpreted as a controlled comparison of dataset difficulty.


6. FINAL CONCLUSION

The pretrained RAFT Large model achieved substantially
lower endpoint error than the evaluated classical methods
on the selected KITTI benchmark and the matched Sintel pair.

The multi-sequence Sintel evaluation showed that RAFT
performance varies by scene and that occluded regions
remain challenging.

RAFT provides strong accuracy at a considerably higher
CPU inference cost than the classical methods.
"""

with open(
    OUTPUT_DIR / "final_research_conclusions.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(notes.strip())


# ============================================================
# PRINT FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("STAGE 7 - TASK 6 COMPLETED")
print("=" * 70)

print("\nKITTI benchmark:")
print(
    kitti_df[
        ["algorithm", "mean_epe", "fl_all_percent",
         "runtime_seconds"]
    ].to_string(index=False)
)

print("\nMatched Sintel benchmark:")
print(
    sintel_matched_df[
        ["algorithm", "mean_epe", "runtime_seconds"]
    ].to_string(index=False)
)

print("\nMulti-sequence Sintel RAFT:")
print(
    "Weighted mean EPE:",
    f"{raft_sintel['weighted_mean_epe']:.6f}"
)

print(
    "Occlusion error ratio:",
    f"{occlusion_ratio:.3f}"
)

print("\nAll Task 6 results saved to:")
print(OUTPUT_DIR)
