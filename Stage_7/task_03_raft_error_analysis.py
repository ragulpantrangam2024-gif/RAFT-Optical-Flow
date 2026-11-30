
"""
STAGE 7 - TASK 3
QUANTITATIVE ERROR ANALYSIS AND VISUAL EVALUATION

Uses predictions saved by Stage 7 Task 2.
No model inference is performed.
"""

from pathlib import Path
import csv
import struct

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TASK2_ROOT = ROOT / "Stage_7" / "results" / "Task 2"
OUTPUT_ROOT = ROOT / "Stage_7" / "results" / "Task 3"

KITTI_ROOT = (
    ROOT / "KITTI_Optical_Flow_2025"
    / "data_scene_flow" / "training"
)

SINTEL_ROOT = ROOT / "training"

METHODS = {
    "Farneback": "farneback_flow.npy",
    "Horn_Schunck": "horn_schunck_flow.npy",
    "TV_L1": "tv_l1_flow.npy",
    "DIS": "dis_flow.npy",
    "RAFT_Large": "raft_large_flow.npy",
}

METHOD_COLORS = {
    "Farneback": "blue",
    "Horn_Schunck": "orange",
    "TV_L1": "green",
    "DIS": "purple",
    "RAFT_Large": "red",
}

# Ground-truth motion categories, in pixels.
MOTION_BINS = [
    ("Small", 0.0, 5.0),
    ("Medium", 5.0, 20.0),
    ("Large", 20.0, np.inf),
]


# ============================================================
# GROUND-TRUTH LOADERS
# ============================================================

def load_kitti_gt(path):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if raw is None:
        raise FileNotFoundError(path)

    if raw.dtype != np.uint16 or raw.ndim != 3:
        raise ValueError("Unexpected KITTI ground-truth format.")

    u = (raw[:, :, 2].astype(np.float32) - 32768.0) / 64.0
    v = (raw[:, :, 1].astype(np.float32) - 32768.0) / 64.0

    flow = np.stack([u, v], axis=-1)
    valid = raw[:, :, 0] > 0

    return flow, valid


def load_flo(path):
    with open(path, "rb") as file:
        magic = struct.unpack("f", file.read(4))[0]

        if magic != 202021.25:
            raise ValueError("Invalid .flo file: " + str(path))

        width = struct.unpack("i", file.read(4))[0]
        height = struct.unpack("i", file.read(4))[0]

        data = np.fromfile(file, np.float32)

    expected = height * width * 2

    if data.size != expected:
        raise ValueError("Unexpected .flo data size.")

    return data.reshape(height, width, 2)


def load_sintel_gt():
    gt_path = SINTEL_ROOT / "flow" / "alley_1" / "frame_0001.flo"
    invalid_path = (
        SINTEL_ROOT / "invalid" / "alley_1" / "frame_0001.png"
    )
    occlusion_path = (
        SINTEL_ROOT / "occlusions" / "alley_1" / "frame_0001.png"
    )

    flow = load_flo(gt_path)

    invalid = cv2.imread(str(invalid_path), cv2.IMREAD_GRAYSCALE)

    if invalid is None:
        raise FileNotFoundError(invalid_path)

    valid = invalid == 0

    occluded = None

    if occlusion_path.exists():
        occ = cv2.imread(
            str(occlusion_path), cv2.IMREAD_GRAYSCALE
        )

        if occ is not None:
            occluded = occ > 0

    return flow, valid, occluded


# ============================================================
# METRICS
# ============================================================

def calculate_epe(prediction, ground_truth):
    difference = prediction - ground_truth
    return np.sqrt(np.sum(difference ** 2, axis=-1))


def calculate_metrics(epe, valid, gt_flow, dataset):
    values = epe[valid]
    gt_magnitude = np.linalg.norm(gt_flow, axis=-1)[valid]

    metrics = {
        "mean_epe": float(np.mean(values)),
        "median_epe": float(np.median(values)),
        "std_epe": float(np.std(values)),
        "p90_epe": float(np.percentile(values, 90)),
        "p95_epe": float(np.percentile(values, 95)),
        "max_epe": float(np.max(values)),
        "epe_below_1_percent": float(np.mean(values < 1) * 100),
        "epe_below_3_percent": float(np.mean(values < 3) * 100),
        "epe_below_5_percent": float(np.mean(values < 5) * 100),
        "valid_pixels": int(values.size),
    }

    if dataset == "KITTI":
        outlier = (values > 3.0) & (values > 0.05 * gt_magnitude)
        metrics["fl_all_percent"] = float(np.mean(outlier) * 100)

    return metrics


# ============================================================
# VISUALIZATION
# ============================================================

def flow_to_color(flow):
    magnitude, angle = cv2.cartToPolar(
        flow[:, :, 0], flow[:, :, 1], angleInDegrees=True
    )

    hsv = np.zeros(
        (flow.shape[0], flow.shape[1], 3), dtype=np.uint8
    )

    hsv[:, :, 0] = (angle / 2).astype(np.uint8)
    hsv[:, :, 1] = 255

    scale = np.percentile(magnitude, 99)

    if scale > 0:
        value = np.clip(magnitude / scale * 255, 0, 255)
        hsv[:, :, 2] = value.astype(np.uint8)

    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def save_error_map(epe, valid, path, title):
    display = np.where(valid, epe, np.nan)

    plt.figure(figsize=(14, 5))
    plt.imshow(display, cmap="inferno", vmin=0, vmax=np.nanpercentile(
        display, 99
    ))
    plt.colorbar(label="Endpoint Error (pixels)")
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_error_histogram(errors, path, title):
    plt.figure(figsize=(9, 5))
    plt.hist(errors, bins=100, range=(0, np.percentile(errors, 99)))
    plt.xlabel("Endpoint Error (pixels)")
    plt.ylabel("Number of pixels")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_comparison_chart(records, path, title):
    names = [r["method"] for r in records]
    means = [r["mean_epe"] for r in records]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(
        names,
        means,
        color=[METHOD_COLORS[n] for n in names]
    )

    plt.ylabel("Mean EPE (pixels)")
    plt.title(title)
    plt.xticks(rotation=20, ha="right")

    for bar, value in zip(bars, means):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise IOError("Could not save image: " + str(path))


# ============================================================
# ANALYSIS
# ============================================================

def write_csv(path, records):
    if not records:
        return

    fields = list(dict.fromkeys(
        key for record in records for key in record
    ))

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(records)


def analyse_dataset(
    dataset,
    gt_flow,
    valid,
    occluded,
    original_image,
    result_folder
):
    print("\n" + "=" * 65)
    print("TASK 3 ANALYSIS:", dataset)
    print("=" * 65)

    result_folder.mkdir(parents=True, exist_ok=True)

    error_folder = result_folder / "error_maps"
    flow_folder = result_folder / "flow_visualizations"
    motion_folder = result_folder / "motion_analysis"
    occlusion_folder = result_folder / "occlusion_analysis"

    for folder in [
        error_folder, flow_folder, motion_folder, occlusion_folder
    ]:
        folder.mkdir(parents=True, exist_ok=True)

    height, width = gt_flow.shape[:2]

    gt_magnitude = np.linalg.norm(gt_flow, axis=-1)

    records = []
    motion_records = []
    occlusion_records = []

    # Save ground-truth flow visualization.
    save_image(
        flow_folder / "ground_truth_flow.png",
        flow_to_color(gt_flow)
    )

    save_image(
        flow_folder / "original_image.png",
        original_image
    )

    for method, filename in METHODS.items():
        prediction_path = TASK2_ROOT / dataset / filename

        if not prediction_path.exists():
            print("WARNING: Missing prediction:", prediction_path)
            continue

        prediction = np.load(prediction_path)

        if prediction.shape != gt_flow.shape:
            raise ValueError(
                f"{method}: prediction shape {prediction.shape} "
                f"does not match GT {gt_flow.shape}"
            )

        if not np.isfinite(prediction).all():
            raise ValueError(method + " contains non-finite values.")

        epe = calculate_epe(prediction, gt_flow)

        metrics = calculate_metrics(
            epe, valid, gt_flow, dataset
        )

        record = {"method": method, **metrics}
        records.append(record)

        print(
            f"{method:15s} Mean EPE: "
            f"{metrics['mean_epe']:.6f}"
        )

        # Flow and error visualizations.
        save_image(
            flow_folder / f"{method.lower()}_flow.png",
            flow_to_color(prediction)
        )

        save_error_map(
            epe,
            valid,
            error_folder / f"{method.lower()}_error.png",
            f"{dataset} - {method} EPE"
        )

        if method == "RAFT_Large":
            save_error_histogram(
                epe[valid],
                error_folder / "raft_error_histogram.png",
                f"{dataset} - RAFT EPE distribution"
            )

        # Motion magnitude analysis.
        for category, lower, upper in MOTION_BINS:
            region = (
                valid
                & (gt_magnitude >= lower)
                & (gt_magnitude < upper)
            )

            if not np.any(region):
                continue

            motion_records.append({
                "dataset": dataset,
                "method": method,
                "motion_category": category,
                "pixel_count": int(np.sum(region)),
                "mean_epe": float(np.mean(epe[region])),
                "median_epe": float(np.median(epe[region])),
            })

        # Occlusion analysis where a suitable mask exists.
        if occluded is not None:
            for label, region in [
                ("Occluded", valid & occluded),
                ("Non_occluded", valid & ~occluded),
            ]:
                if np.any(region):
                    occlusion_records.append({
                        "dataset": dataset,
                        "method": method,
                        "region": label,
                        "pixel_count": int(np.sum(region)),
                        "mean_epe": float(np.mean(epe[region])),
                        "median_epe": float(np.median(epe[region])),
                    })

            if method == "RAFT_Large":
                plt.figure(figsize=(12, 5))

                plt.subplot(1, 2, 1)
                plt.imshow(occluded, cmap="gray")
                plt.title("Occlusion mask")
                plt.axis("off")

                plt.subplot(1, 2, 2)
                plt.imshow(
                    np.where(valid, epe, np.nan),
                    cmap="inferno"
                )
                plt.title("RAFT EPE")
                plt.colorbar(fraction=0.046)
                plt.axis("off")

                plt.tight_layout()
                plt.savefig(
                    occlusion_folder / "raft_occlusion_comparison.png",
                    dpi=180
                )
                plt.close()

    # Export all metrics.
    write_csv(result_folder / "error_summary.csv", records)
    write_csv(motion_folder / "motion_error_analysis.csv",
              motion_records)
    write_csv(occlusion_folder / "occlusion_error_analysis.csv",
              occlusion_records)

    # Comparison chart.
    if records:
        save_comparison_chart(
            records,
            result_folder / "mean_epe_comparison.png",
            f"{dataset} - Dense Optical Flow Mean EPE"
        )

    # Motion comparison chart.
    raft_motion = [
        r for r in motion_records if r["method"] == "RAFT_Large"
    ]

    if raft_motion:
        labels = [r["motion_category"] for r in raft_motion]
        values = [r["mean_epe"] for r in raft_motion]

        plt.figure(figsize=(8, 5))
        plt.bar(labels, values)
        plt.xlabel("Ground-truth motion category")
        plt.ylabel("Mean EPE (pixels)")
        plt.title(f"{dataset} - RAFT Error by Motion Magnitude")
        plt.tight_layout()
        plt.savefig(
            motion_folder / "raft_motion_error.png", dpi=180
        )
        plt.close()

    print("\nSaved analysis to:", result_folder)


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 65)
    print("STAGE 7 - TASK 3: RAFT ERROR ANALYSIS")
    print("=" * 65)

    print("OpenCV:", cv2.__version__)
    print("KITTI and Sintel saved predictions will be reused.")

    # ---------------- KITTI ----------------

    kitti_gt_path = (
        KITTI_ROOT / "flow_occ" / "000000_10.png"
    )

    kitti_image_path = (
        KITTI_ROOT / "image_2" / "000000_10.png"
    )

    kitti_flow, kitti_valid = load_kitti_gt(kitti_gt_path)

    kitti_image = cv2.imread(str(kitti_image_path))

    if kitti_image is None:
        raise FileNotFoundError(kitti_image_path)

    analyse_dataset(
        "KITTI",
        kitti_flow,
        kitti_valid,
        None,
        kitti_image,
        OUTPUT_ROOT / "KITTI"
    )

    # ---------------- SINTEL ----------------

    sintel_flow, sintel_valid, sintel_occluded = load_sintel_gt()

    sintel_image_path = (
        ROOT / "MPI-Sintel-training_images"
        / "training" / "final" / "alley_1" / "frame_0001.png"
    )

    sintel_image = cv2.imread(str(sintel_image_path))

    if sintel_image is None:
        raise FileNotFoundError(sintel_image_path)

    if sintel_occluded is not None:
        if sintel_occluded.shape != sintel_valid.shape:
            raise ValueError("Sintel occlusion mask shape mismatch.")

        print("Sintel occlusion mask: available")
    else:
        print("Sintel occlusion mask: unavailable")

    analyse_dataset(
        "Sintel",
        sintel_flow,
        sintel_valid,
        sintel_occluded,
        sintel_image,
        OUTPUT_ROOT / "Sintel"
    )

    print("\n" + "=" * 65)
    print("STAGE 7 - TASK 3 COMPLETED")
    print("Results saved to:", OUTPUT_ROOT)
    print("=" * 65)


if __name__ == "__main__":
    main()
