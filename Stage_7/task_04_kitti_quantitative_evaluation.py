
"""
STAGE 7 - TASK 4
MULTI-PAIR KITTI QUANTITATIVE OPTICAL FLOW EVALUATION

Evaluates:
1. Farneback
2. Horn-Schunck
3. TV-L1
4. DIS Medium
5. Pretrained RAFT Large

Dataset: 10 KITTI training image pairs.

Metrics:
- Mean and median EPE
- Standard deviation and 95th percentile EPE
- EPE below 1, 3 and 5 pixels
- KITTI Fl-all
- Runtime

RAFT is loaded once and reused for all image pairs.
"""

from pathlib import Path
import csv
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torchvision.models.optical_flow import (
    raft_large,
    Raft_Large_Weights
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = (
    ROOT / "KITTI_Optical_Flow_2025"
    / "data_scene_flow" / "training"
)

IMAGE_ROOT = DATA_ROOT / "image_2"
GT_ROOT = DATA_ROOT / "flow_occ"

OUTPUT_ROOT = ROOT / "Stage_7" / "results" / "Task 4"

PAIR_IDS = [
    "000000",
    "000020",
    "000040",
    "000060",
    "000080",
    "000100",
    "000120",
    "000140",
    "000160",
    "000180",
]

DEVICE = torch.device("cpu")

RAFT_WEIGHTS = Raft_Large_Weights.C_T_SKHT_V2

# Save detailed visualizations for this representative pair.
VISUALIZATION_PAIR = "000000"

# Horn-Schunck settings.
HS_ALPHA = 1.0
HS_ITERATIONS = 100

# Farneback settings.
FARNEBACK_PARAMS = {
    "pyr_scale": 0.5,
    "levels": 5,
    "winsize": 21,
    "iterations": 5,
    "poly_n": 7,
    "poly_sigma": 1.5,
    "flags": 0,
}


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

FLOW_DIR = OUTPUT_ROOT / "flow_visualizations"
ERROR_DIR = OUTPUT_ROOT / "error_maps"

FLOW_DIR.mkdir(parents=True, exist_ok=True)
ERROR_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# KITTI GROUND-TRUTH LOADER
# ============================================================

def load_kitti_gt(path):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if raw is None:
        raise FileNotFoundError(path)

    if raw.dtype != np.uint16 or raw.ndim != 3:
        raise ValueError(
            "Unexpected KITTI ground-truth format: " + str(path)
        )

    u = (
        raw[:, :, 2].astype(np.float32) - 32768.0
    ) / 64.0

    v = (
        raw[:, :, 1].astype(np.float32) - 32768.0
    ) / 64.0

    flow = np.stack([u, v], axis=-1)

    valid = raw[:, :, 0] > 0

    return flow, valid


# ============================================================
# FLOW VISUALIZATION
# ============================================================

def flow_to_color(flow):
    magnitude, angle = cv2.cartToPolar(
        flow[:, :, 0],
        flow[:, :, 1],
        angleInDegrees=True
    )

    hsv = np.zeros(
        (flow.shape[0], flow.shape[1], 3),
        dtype=np.uint8
    )

    hsv[:, :, 0] = (angle / 2).astype(np.uint8)
    hsv[:, :, 1] = 255

    scale = np.percentile(magnitude, 99)

    if scale > 0:
        value = np.clip(
            magnitude / scale * 255,
            0,
            255
        )
        hsv[:, :, 2] = value.astype(np.uint8)

    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# ============================================================
# CLASSICAL OPTICAL FLOW METHODS
# ============================================================

def farneback_flow(image1, image2):
    gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

    return cv2.calcOpticalFlowFarneback(
        gray1,
        gray2,
        None,
        **FARNEBACK_PARAMS
    )


def horn_schunck_flow(image1, image2):
    gray1 = cv2.cvtColor(
        image1, cv2.COLOR_BGR2GRAY
    ).astype(np.float32) / 255.0

    gray2 = cv2.cvtColor(
        image2, cv2.COLOR_BGR2GRAY
    ).astype(np.float32) / 255.0

    # Spatial and temporal derivatives.
    kernel_x = np.array(
        [[-1, 1], [-1, 1]], dtype=np.float32
    ) * 0.25

    kernel_y = np.array(
        [[-1, -1], [1, 1]], dtype=np.float32
    ) * 0.25

    kernel_t = np.ones(
        (2, 2), dtype=np.float32
    ) * 0.25

    ix = cv2.filter2D(
        gray1, -1, kernel_x
    ) + cv2.filter2D(gray2, -1, kernel_x)

    iy = cv2.filter2D(
        gray1, -1, kernel_y
    ) + cv2.filter2D(gray2, -1, kernel_y)

    it = (
        cv2.filter2D(gray2, -1, kernel_t)
        - cv2.filter2D(gray1, -1, kernel_t)
    )

    u = np.zeros_like(gray1)
    v = np.zeros_like(gray1)

    averaging_kernel = np.array(
        [
            [1, 2, 1],
            [2, 4, 2],
            [1, 2, 1]
        ],
        dtype=np.float32
    ) / 16.0

    alpha_squared = HS_ALPHA ** 2

    for _ in range(HS_ITERATIONS):
        u_avg = cv2.filter2D(
            u, -1, averaging_kernel
        )

        v_avg = cv2.filter2D(
            v, -1, averaging_kernel
        )

        denominator = (
            alpha_squared + ix ** 2 + iy ** 2
        )

        common = (
            ix * u_avg + iy * v_avg + it
        ) / denominator

        u = u_avg - ix * common
        v = v_avg - iy * common

    return np.stack([u, v], axis=-1).astype(np.float32)


def tvl1_flow(image1, image2):
    if not hasattr(cv2, "optflow"):
        raise RuntimeError("cv2.optflow is unavailable.")

    if not hasattr(
        cv2.optflow, "DualTVL1OpticalFlow_create"
    ):
        raise RuntimeError("TV-L1 factory is unavailable.")

    gray1 = cv2.cvtColor(
        image1, cv2.COLOR_BGR2GRAY
    )

    gray2 = cv2.cvtColor(
        image2, cv2.COLOR_BGR2GRAY
    )

    algorithm = (
        cv2.optflow.DualTVL1OpticalFlow_create()
    )

    return algorithm.calc(gray1, gray2, None)


def dis_flow(image1, image2):
    gray1 = cv2.cvtColor(
        image1, cv2.COLOR_BGR2GRAY
    )

    gray2 = cv2.cvtColor(
        image2, cv2.COLOR_BGR2GRAY
    )

    algorithm = cv2.DISOpticalFlow_create(
        cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
    )

    return algorithm.calc(gray1, gray2, None)


# ============================================================
# PRETRAINED RAFT LARGE
# ============================================================

def load_raft_model():
    print("\nLoading pretrained RAFT Large...")

    weights = RAFT_WEIGHTS

    model = raft_large(weights=weights)

    model = model.to(DEVICE)
    model.eval()

    transforms = weights.transforms()

    print("RAFT parameters:", sum(
        p.numel() for p in model.parameters()
    ))

    return model, transforms


def raft_flow(model, transforms, image1, image2):
    rgb1 = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)
    rgb2 = cv2.cvtColor(image2, cv2.COLOR_BGR2RGB)

    tensor1 = torch.from_numpy(
        rgb1.copy()
    ).permute(2, 0, 1).unsqueeze(0)

    tensor2 = torch.from_numpy(
        rgb2.copy()
    ).permute(2, 0, 1).unsqueeze(0)

    tensor1, tensor2 = transforms(
        tensor1, tensor2
    )

    original_height, original_width = rgb1.shape[:2]

    pad_height = (
        (8 - original_height % 8) % 8
    )

    pad_width = (
        (8 - original_width % 8) % 8
    )

    tensor1 = F.pad(
        tensor1,
        (0, pad_width, 0, pad_height)
    )

    tensor2 = F.pad(
        tensor2,
        (0, pad_width, 0, pad_height)
    )

    with torch.inference_mode():
        predictions = model(tensor1, tensor2)

        prediction = predictions[-1]

    flow = prediction[0].permute(
        1, 2, 0
    ).cpu().numpy()

    flow = flow[
        :original_height,
        :original_width,
        :
    ]

    return flow.astype(np.float32)


# ============================================================
# METRICS
# ============================================================

def evaluate_flow(prediction, ground_truth, valid):
    if prediction.shape != ground_truth.shape:
        raise ValueError("Prediction and GT shapes differ.")

    if not np.isfinite(prediction).all():
        raise ValueError("Prediction contains NaN or Inf.")

    difference = prediction - ground_truth

    epe = np.sqrt(
        np.sum(difference ** 2, axis=-1)
    )

    values = epe[valid]

    gt_magnitude = np.linalg.norm(
        ground_truth, axis=-1
    )[valid]

    outliers = (
        (values > 3.0)
        & (values > 0.05 * gt_magnitude)
    )

    metrics = {
        "valid_pixels": int(values.size),
        "mean_epe": float(np.mean(values)),
        "median_epe": float(np.median(values)),
        "std_epe": float(np.std(values)),
        "p95_epe": float(np.percentile(values, 95)),
        "epe_below_1_percent": float(
            np.mean(values < 1.0) * 100
        ),
        "epe_below_3_percent": float(
            np.mean(values < 3.0) * 100
        ),
        "epe_below_5_percent": float(
            np.mean(values < 5.0) * 100
        ),
        "fl_all_percent": float(
            np.mean(outliers) * 100
        ),
        "outlier_pixels": int(np.sum(outliers)),
        "epe_sum": float(np.sum(values)),
    }

    return metrics, epe


# ============================================================
# CSV EXPORT
# ============================================================

def write_csv(path, records):
    if not records:
        return

    fields = list(dict.fromkeys(
        key for record in records for key in record
    ))

    with open(
        path, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(records)


# ============================================================
# VISUALIZATION EXPORT
# ============================================================

def save_visualizations(
    pair_id,
    image1,
    ground_truth,
    valid,
    predictions,
    errors
):
    cv2.imwrite(
        str(FLOW_DIR / f"{pair_id}_image.png"),
        image1
    )

    cv2.imwrite(
        str(FLOW_DIR / f"{pair_id}_ground_truth.png"),
        flow_to_color(ground_truth)
    )

    for method, flow in predictions.items():
        color = flow_to_color(flow)

        cv2.imwrite(
            str(FLOW_DIR / f"{pair_id}_{method}_flow.png"),
            color
        )

        if method == "RAFT_Large":
            error = errors[method]

            display = np.where(valid, error, np.nan)

            plt.figure(figsize=(14, 5))
            plt.imshow(
                display,
                cmap="inferno",
                vmin=0,
                vmax=np.nanpercentile(display, 99)
            )

            plt.colorbar(
                label="Endpoint Error (pixels)"
            )

            plt.title(
                f"KITTI {pair_id} - RAFT Large EPE"
            )

            plt.axis("off")
            plt.tight_layout()

            plt.savefig(
                ERROR_DIR / f"{pair_id}_raft_error.png",
                dpi=180
            )

            plt.close()


# ============================================================
# AGGREGATE RESULTS
# ============================================================

def calculate_aggregate_results(records):
    methods = sorted(set(
        record["method"] for record in records
    ))

    aggregate = []

    for method in methods:
        selected = [
            record for record in records
            if record["method"] == method
        ]

        total_pixels = sum(
            r["valid_pixels"] for r in selected
        )

        total_epe = sum(
            r["epe_sum"] for r in selected
        )

        total_outliers = sum(
            r["outlier_pixels"] for r in selected
        )

        weighted_mean_epe = total_epe / total_pixels

        aggregate.append({
            "method": method,
            "image_pairs": len(selected),
            "total_valid_pixels": total_pixels,
            "weighted_mean_epe": weighted_mean_epe,
            "mean_pair_epe": float(np.mean([
                r["mean_epe"] for r in selected
            ])),
            "mean_pair_median_epe": float(np.mean([
                r["median_epe"] for r in selected
            ])),
            "mean_pair_fl_all_percent": float(np.mean([
                r["fl_all_percent"] for r in selected
            ])),
            "weighted_fl_all_percent": (
                total_outliers / total_pixels * 100
            ),
            "mean_runtime_seconds": float(np.mean([
                r["runtime_seconds"] for r in selected
            ])),
        })

    return aggregate


def save_aggregate_charts(aggregate):
    names = [r["method"] for r in aggregate]

    # Mean EPE.
    values = [
        r["weighted_mean_epe"] for r in aggregate
    ]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(names, values)

    plt.ylabel("Weighted Mean EPE (pixels)")
    plt.title("KITTI - Multi-Pair Mean EPE Comparison")
    plt.xticks(rotation=20, ha="right")

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_ROOT / "epe_comparison.png",
        dpi=180
    )
    plt.close()

    # Fl-all.
    values = [
        r["weighted_fl_all_percent"] for r in aggregate
    ]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(names, values)

    plt.ylabel("KITTI Fl-all (%)")
    plt.title("KITTI - Multi-Pair Fl-all Comparison")
    plt.xticks(rotation=20, ha="right")

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}%",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_ROOT / "fl_all_comparison.png",
        dpi=180
    )
    plt.close()

    # Runtime.
    values = [
        r["mean_runtime_seconds"] for r in aggregate
    ]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(names, values)

    plt.ylabel("Mean Runtime (seconds)")
    plt.title("KITTI - Average Runtime Comparison")
    plt.xticks(rotation=20, ha="right")

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_ROOT / "runtime_comparison.png",
        dpi=180
    )
    plt.close()


# ============================================================
# MAIN BENCHMARK
# ============================================================

def main():
    print("=" * 70)
    print("STAGE 7 - TASK 4: KITTI MULTI-PAIR EVALUATION")
    print("=" * 70)

    print("Device:", DEVICE)
    print("OpenCV:", cv2.__version__)
    print("PyTorch:", torch.__version__)
    print("Number of image pairs:", len(PAIR_IDS))

    # Load RAFT once.
    model, transforms = load_raft_model()

    methods = {
        "Farneback": farneback_flow,
        "Horn_Schunck": horn_schunck_flow,
        "TV_L1": tvl1_flow,
        "DIS": dis_flow,
    }

    records = []

    for pair_id in PAIR_IDS:
        print("\n" + "=" * 65)
        print("PROCESSING KITTI PAIR:", pair_id)
        print("=" * 65)

        image1_path = IMAGE_ROOT / f"{pair_id}_10.png"
        image2_path = IMAGE_ROOT / f"{pair_id}_11.png"
        gt_path = GT_ROOT / f"{pair_id}_10.png"

        image1 = cv2.imread(str(image1_path))
        image2 = cv2.imread(str(image2_path))

        if image1 is None or image2 is None:
            raise FileNotFoundError(
                "Missing KITTI input image for " + pair_id
            )

        ground_truth, valid = load_kitti_gt(gt_path)

        if image1.shape[:2] != ground_truth.shape[:2]:
            raise ValueError(
                "Image and GT dimensions differ for " + pair_id
            )

        if image2.shape[:2] != ground_truth.shape[:2]:
            raise ValueError(
                "Second image and GT dimensions differ for " + pair_id
            )

        print("Resolution:", image1.shape[1], "x", image1.shape[0])
        print("Valid GT pixels:", int(np.sum(valid)))

        predictions = {}
        errors = {}

        # Classical algorithms.
        for method, function in methods.items():
            print(f"\nRunning {method}...")

            start = time.perf_counter()

            try:
                prediction = function(image1, image2)

                runtime = time.perf_counter() - start

                metrics, epe = evaluate_flow(
                    prediction,
                    ground_truth,
                    valid
                )

                predictions[method] = prediction
                errors[method] = epe

                record = {
                    "pair_id": pair_id,
                    "method": method,
                    **metrics,
                    "runtime_seconds": runtime,
                    "status": "success",
                }

                records.append(record)

                print(
                    f"{method}: Mean EPE="
                    f"{metrics['mean_epe']:.6f}, "
                    f"Fl-all={metrics['fl_all_percent']:.4f}%, "
                    f"Runtime={runtime:.3f}s"
                )

            except Exception as error:
                print(f"WARNING: {method} failed: {error}")

                records.append({
                    "pair_id": pair_id,
                    "method": method,
                    "status": "error",
                    "error": str(error),
                })

        # Pretrained RAFT.
        print("\nRunning RAFT Large...")

        start = time.perf_counter()

        prediction = raft_flow(
            model,
            transforms,
            image1,
            image2
        )

        runtime = time.perf_counter() - start

        metrics, epe = evaluate_flow(
            prediction,
            ground_truth,
            valid
        )

        predictions["RAFT_Large"] = prediction
        errors["RAFT_Large"] = epe

        records.append({
            "pair_id": pair_id,
            "method": "RAFT_Large",
            **metrics,
            "runtime_seconds": runtime,
            "status": "success",
        })

        print(
            f"RAFT Large: Mean EPE="
            f"{metrics['mean_epe']:.6f}, "
            f"Fl-all={metrics['fl_all_percent']:.4f}%, "
            f"Runtime={runtime:.3f}s"
        )

        # Save representative visualizations.
        if pair_id == VISUALIZATION_PAIR:
            save_visualizations(
                pair_id,
                image1,
                ground_truth,
                valid,
                predictions,
                errors
            )

        # Save RAFT prediction for each pair.
        np.save(
            FLOW_DIR / f"{pair_id}_raft_large_flow.npy",
            predictions["RAFT_Large"]
        )

        # Save intermediate CSV after each pair.
        write_csv(
            OUTPUT_ROOT / "per_image_results.csv",
            records
        )

    # Aggregate.
    successful_records = [
        r for r in records
        if r.get("status") == "success"
    ]

    aggregate = calculate_aggregate_results(
        successful_records
    )

    write_csv(
        OUTPUT_ROOT / "aggregate_results.csv",
        aggregate
    )

    save_aggregate_charts(aggregate)

    # Final summary.
    print("\n" + "=" * 70)
    print("STAGE 7 - TASK 4: AGGREGATE RESULTS")
    print("=" * 70)

    for result in aggregate:
        print(
            f"{result['method']:15s} "
            f"Mean EPE={result['weighted_mean_epe']:.6f}, "
            f"Fl-all={result['weighted_fl_all_percent']:.4f}%, "
            f"Runtime={result['mean_runtime_seconds']:.3f}s"
        )

    print("\nImage pairs processed:", len(PAIR_IDS))
    print("Results saved to:", OUTPUT_ROOT)
    print("\nSTAGE 7 - TASK 4 COMPLETED")


if __name__ == "__main__":
    main()
