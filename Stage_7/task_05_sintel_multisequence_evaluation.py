
"""
STAGE 7 - TASK 5
MULTI-SEQUENCE MPI-SINTEL EVALUATION USING PRETRAINED RAFT LARGE

Dataset:
MPI-Sintel training - final rendering

Evaluates up to five consecutive transitions per sequence.

Metrics:
- Mean EPE
- Median EPE
- Standard deviation
- 90th and 95th percentile EPE
- EPE below 1, 3 and 5 pixels
- Occluded and non-occluded EPE
- Inference runtime

RAFT model is loaded once and reused.
"""

from pathlib import Path
import csv
import struct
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

IMAGE_ROOT = (
    ROOT / "MPI-Sintel-training_images"
    / "training" / "final"
)

FLOW_ROOT = ROOT / "training" / "flow"
INVALID_ROOT = ROOT / "training" / "invalid"
OCCLUSION_ROOT = ROOT / "training" / "occlusions"

OUTPUT_ROOT = (
    ROOT / "Stage_7" / "results" / "Task 5"
)

SEQUENCES = [
    "alley_1",
    "alley_2",
    "ambush_2",
    "ambush_4",
    "bamboo_1",
    "cave_2",
    "market_2",
    "mountain_1",
    "shaman_2",
    "temple_2",
]

MAX_TRANSITIONS_PER_SEQUENCE = 5

DEVICE = torch.device("cpu")

WEIGHTS = Raft_Large_Weights.C_T_SKHT_V2

# Save detailed images only for the first transition
# of each sequence.
SAVE_VISUALIZATIONS = True


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

FLOW_OUTPUT = OUTPUT_ROOT / "flow_visualizations"
ERROR_OUTPUT = OUTPUT_ROOT / "error_maps"
OCCLUSION_OUTPUT = OUTPUT_ROOT / "occlusion_analysis"

for folder in [
    OUTPUT_ROOT,
    FLOW_OUTPUT,
    ERROR_OUTPUT,
    OCCLUSION_OUTPUT,
]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD MPI-SINTEL .FLO FILE
# ============================================================

def load_flo(path):
    with open(path, "rb") as file:
        magic = struct.unpack("f", file.read(4))[0]

        if magic != 202021.25:
            raise ValueError(
                "Invalid Sintel .flo file: " + str(path)
            )

        width = struct.unpack("i", file.read(4))[0]
        height = struct.unpack("i", file.read(4))[0]

        data = np.fromfile(file, dtype=np.float32)

    expected_size = height * width * 2

    if data.size != expected_size:
        raise ValueError(
            "Unexpected flow data size: " + str(path)
        )

    return data.reshape(height, width, 2)


# ============================================================
# LOAD INVALID AND OCCLUSION MASKS
# ============================================================

def load_masks(sequence, flow_path):
    stem = flow_path.stem

    invalid_path = (
        INVALID_ROOT / sequence / f"{stem}.png"
    )

    occlusion_path = (
        OCCLUSION_ROOT / sequence / f"{stem}.png"
    )

    invalid = cv2.imread(
        str(invalid_path),
        cv2.IMREAD_GRAYSCALE
    )

    if invalid is None:
        raise FileNotFoundError(invalid_path)

    # Sintel invalid pixels are marked nonzero.
    valid = invalid == 0

    occlusion = None

    if occlusion_path.exists():
        occlusion = cv2.imread(
            str(occlusion_path),
            cv2.IMREAD_GRAYSCALE
        )

        if occlusion is None:
            raise IOError(
                "Could not read occlusion mask: "
                + str(occlusion_path)
            )

        if occlusion.shape != valid.shape:
            raise ValueError(
                "Occlusion mask shape mismatch: "
                + str(occlusion_path)
            )

        # Sintel occluded pixels are marked nonzero.
        occlusion = occlusion > 0

    return valid, occlusion


# ============================================================
# RAFT MODEL
# ============================================================

def load_raft():
    print("\nLoading pretrained RAFT Large...")

    model = raft_large(weights=WEIGHTS)

    model = model.to(DEVICE)
    model.eval()

    transforms = WEIGHTS.transforms()

    print(
        "RAFT parameters:",
        sum(p.numel() for p in model.parameters())
    )

    return model, transforms


def predict_raft(model, transforms, image1, image2):
    rgb1 = cv2.cvtColor(
        image1, cv2.COLOR_BGR2RGB
    )

    rgb2 = cv2.cvtColor(
        image2, cv2.COLOR_BGR2RGB
    )

    tensor1 = torch.from_numpy(
        rgb1.copy()
    ).permute(2, 0, 1).unsqueeze(0)

    tensor2 = torch.from_numpy(
        rgb2.copy()
    ).permute(2, 0, 1).unsqueeze(0)

    tensor1, tensor2 = transforms(
        tensor1, tensor2
    )

    height, width = rgb1.shape[:2]

    pad_height = (8 - height % 8) % 8
    pad_width = (8 - width % 8) % 8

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
        final_prediction = predictions[-1]

    flow = final_prediction[0].permute(
        1, 2, 0
    ).cpu().numpy()

    flow = flow[:height, :width, :]

    return flow.astype(np.float32)


# ============================================================
# METRICS
# ============================================================

def calculate_epe(prediction, ground_truth):
    difference = prediction - ground_truth

    return np.sqrt(
        np.sum(difference ** 2, axis=-1)
    )


def calculate_region_metrics(epe, mask):
    if mask is None or not np.any(mask):
        return {
            "pixel_count": 0,
            "mean_epe": None,
            "median_epe": None,
        }

    values = epe[mask]

    return {
        "pixel_count": int(values.size),
        "mean_epe": float(np.mean(values)),
        "median_epe": float(np.median(values)),
    }


def calculate_metrics(
    prediction,
    ground_truth,
    valid,
    occlusion
):
    if prediction.shape != ground_truth.shape:
        raise ValueError(
            "RAFT flow shape does not match GT."
        )

    if not np.isfinite(prediction).all():
        raise ValueError(
            "RAFT prediction contains NaN or Inf."
        )

    epe = calculate_epe(
        prediction,
        ground_truth
    )

    values = epe[valid]

    metrics = {
        "valid_pixels": int(values.size),
        "mean_epe": float(np.mean(values)),
        "median_epe": float(np.median(values)),
        "std_epe": float(np.std(values)),
        "p90_epe": float(np.percentile(values, 90)),
        "p95_epe": float(np.percentile(values, 95)),
        "max_epe": float(np.max(values)),
        "epe_below_1_percent": float(
            np.mean(values < 1.0) * 100
        ),
        "epe_below_3_percent": float(
            np.mean(values < 3.0) * 100
        ),
        "epe_below_5_percent": float(
            np.mean(values < 5.0) * 100
        ),
    }

    if occlusion is not None:
        occluded_mask = valid & occlusion
        non_occluded_mask = valid & ~occlusion

        occ_metrics = calculate_region_metrics(
            epe, occluded_mask
        )

        non_occ_metrics = calculate_region_metrics(
            epe, non_occluded_mask
        )

        metrics.update({
            "occluded_pixels": occ_metrics["pixel_count"],
            "occluded_mean_epe": occ_metrics["mean_epe"],
            "occluded_median_epe": occ_metrics["median_epe"],
            "non_occluded_pixels": non_occ_metrics["pixel_count"],
            "non_occluded_mean_epe": non_occ_metrics["mean_epe"],
            "non_occluded_median_epe": non_occ_metrics["median_epe"],
        })

    return metrics, epe


# ============================================================
# VISUALIZATION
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

    return cv2.cvtColor(
        hsv, cv2.COLOR_HSV2BGR
    )


def save_visualizations(
    sequence,
    frame_name,
    image1,
    ground_truth,
    prediction,
    epe,
    valid,
    occlusion
):
    prefix = f"{sequence}_{frame_name}"

    cv2.imwrite(
        str(FLOW_OUTPUT / f"{prefix}_image.png"),
        image1
    )

    cv2.imwrite(
        str(FLOW_OUTPUT / f"{prefix}_ground_truth.png"),
        flow_to_color(ground_truth)
    )

    cv2.imwrite(
        str(FLOW_OUTPUT / f"{prefix}_raft_flow.png"),
        flow_to_color(prediction)
    )

    display = np.where(valid, epe, np.nan)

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
        f"{sequence} - RAFT EPE"
    )

    plt.axis("off")
    plt.tight_layout()

    plt.savefig(
        ERROR_OUTPUT / f"{prefix}_raft_error.png",
        dpi=180
    )

    plt.close()

    if occlusion is not None:
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.imshow(occlusion, cmap="gray")
        plt.title("Sintel occlusion mask")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(display, cmap="inferno")
        plt.title("RAFT endpoint error")
        plt.colorbar(fraction=0.046)
        plt.axis("off")

        plt.tight_layout()

        plt.savefig(
            OCCLUSION_OUTPUT / f"{prefix}_occlusion.png",
            dpi=180
        )

        plt.close()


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
# DISCOVER VALID TRANSITIONS
# ============================================================

def discover_transitions(sequence):
    sequence_image_dir = IMAGE_ROOT / sequence
    sequence_flow_dir = FLOW_ROOT / sequence

    if not sequence_image_dir.exists():
        raise FileNotFoundError(sequence_image_dir)

    if not sequence_flow_dir.exists():
        raise FileNotFoundError(sequence_flow_dir)

    flow_files = sorted(
        sequence_flow_dir.glob("*.flo")
    )

    transitions = []

    for flow_path in flow_files:
        stem = flow_path.stem

        if not stem.startswith("frame_"):
            continue

        try:
            frame_number = int(stem.split("_")[1])
        except (IndexError, ValueError):
            continue

        next_frame_number = frame_number + 1

        image1_name = f"frame_{frame_number:04d}.png"
        image2_name = f"frame_{next_frame_number:04d}.png"

        image1_path = sequence_image_dir / image1_name
        image2_path = sequence_image_dir / image2_name

        invalid_path = (
            INVALID_ROOT / sequence / f"{stem}.png"
        )

        if not (
            image1_path.exists()
            and image2_path.exists()
            and invalid_path.exists()
        ):
            continue

        transitions.append({
            "flow_path": flow_path,
            "image1_path": image1_path,
            "image2_path": image2_path,
            "frame_name": stem,
        })

        if len(transitions) >= MAX_TRANSITIONS_PER_SEQUENCE:
            break

    if not transitions:
        raise RuntimeError(
            "No valid transitions found for " + sequence
        )

    return transitions


# ============================================================
# AGGREGATE RESULTS
# ============================================================

def aggregate_results(pair_records):
    total_pixels = sum(
        record["valid_pixels"]
        for record in pair_records
    )

    total_epe = sum(
        record["mean_epe"] * record["valid_pixels"]
        for record in pair_records
    )

    all_pair_means = [
        record["mean_epe"]
        for record in pair_records
    ]

    total_occluded_pixels = sum(
        record.get("occluded_pixels", 0) or 0
        for record in pair_records
    )

    total_non_occluded_pixels = sum(
        record.get("non_occluded_pixels", 0) or 0
        for record in pair_records
    )

    occ_epe_sum = sum(
        (record.get("occluded_mean_epe") or 0)
        * (record.get("occluded_pixels") or 0)
        for record in pair_records
    )

    non_occ_epe_sum = sum(
        (record.get("non_occluded_mean_epe") or 0)
        * (record.get("non_occluded_pixels") or 0)
        for record in pair_records
    )

    return {
        "image_pairs": len(pair_records),
        "sequences": len(set(
            record["sequence"]
            for record in pair_records
        )),
        "total_valid_pixels": total_pixels,
        "weighted_mean_epe": total_epe / total_pixels,
        "mean_pair_epe": float(np.mean(all_pair_means)),
        "occluded_pixels": total_occluded_pixels,
        "weighted_occluded_mean_epe": (
            occ_epe_sum / total_occluded_pixels
            if total_occluded_pixels else None
        ),
        "non_occluded_pixels": total_non_occluded_pixels,
        "weighted_non_occluded_mean_epe": (
            non_occ_epe_sum / total_non_occluded_pixels
            if total_non_occluded_pixels else None
        ),
        "mean_runtime_seconds": float(np.mean([
            record["runtime_seconds"]
            for record in pair_records
        ])),
    }


# ============================================================
# SEQUENCE SUMMARY
# ============================================================

def calculate_sequence_summary(pair_records):
    sequences = sorted(set(
        record["sequence"]
        for record in pair_records
    ))

    summary = []

    for sequence in sequences:
        selected = [
            record for record in pair_records
            if record["sequence"] == sequence
        ]

        total_pixels = sum(
            r["valid_pixels"] for r in selected
        )

        weighted_epe = sum(
            r["mean_epe"] * r["valid_pixels"]
            for r in selected
        ) / total_pixels

        summary.append({
            "sequence": sequence,
            "image_pairs": len(selected),
            "total_valid_pixels": total_pixels,
            "weighted_mean_epe": weighted_epe,
            "mean_pair_epe": float(np.mean([
                r["mean_epe"] for r in selected
            ])),
            "mean_pair_median_epe": float(np.mean([
                r["median_epe"] for r in selected
            ])),
            "mean_runtime_seconds": float(np.mean([
                r["runtime_seconds"] for r in selected
            ])),
            "weighted_occluded_epe": (
                sum(
                    (r.get("occluded_mean_epe") or 0)
                    * (r.get("occluded_pixels") or 0)
                    for r in selected
                )
                / sum(
                    r.get("occluded_pixels", 0) or 0
                    for r in selected
                )
                if sum(
                    r.get("occluded_pixels", 0) or 0
                    for r in selected
                ) else None
            ),
            "weighted_non_occluded_epe": (
                sum(
                    (r.get("non_occluded_mean_epe") or 0)
                    * (r.get("non_occluded_pixels") or 0)
                    for r in selected
                )
                / sum(
                    r.get("non_occluded_pixels", 0) or 0
                    for r in selected
                )
                if sum(
                    r.get("non_occluded_pixels", 0) or 0
                    for r in selected
                ) else None
            ),
        })

    return summary


# ============================================================
# CHARTS
# ============================================================

def save_sequence_chart(summary):
    names = [r["sequence"] for r in summary]
    values = [
        r["weighted_mean_epe"] for r in summary
    ]

    plt.figure(figsize=(12, 6))

    bars = plt.bar(names, values)

    plt.ylabel("Weighted Mean EPE (pixels)")
    plt.xlabel("Sintel sequence")
    plt.title("RAFT Large - Multi-Sequence Sintel Evaluation")

    plt.xticks(rotation=35, ha="right")

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8
        )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_ROOT / "sequence_epe_comparison.png",
        dpi=180
    )

    plt.close()


def save_occlusion_chart(aggregate):
    labels = ["Non-occluded", "Occluded"]

    values = [
        aggregate["weighted_non_occluded_mean_epe"],
        aggregate["weighted_occluded_mean_epe"],
    ]

    if any(value is None for value in values):
        return

    plt.figure(figsize=(7, 5))

    plt.bar(labels, values)

    plt.ylabel("Mean EPE (pixels)")
    plt.title("RAFT - Sintel Occlusion Error Comparison")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_ROOT / "occlusion_epe_comparison.png",
        dpi=180
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("STAGE 7 - TASK 5: MULTI-SEQUENCE SINTEL EVALUATION")
    print("=" * 70)

    print("Device:", DEVICE)
    print("OpenCV:", cv2.__version__)
    print("PyTorch:", torch.__version__)
    print("Sequences:", len(SEQUENCES))
    print(
        "Maximum transitions per sequence:",
        MAX_TRANSITIONS_PER_SEQUENCE
    )

    model, transforms = load_raft()

    pair_records = []

    for sequence in SEQUENCES:
        print("\n" + "=" * 65)
        print("PROCESSING SEQUENCE:", sequence)
        print("=" * 65)

        transitions = discover_transitions(sequence)

        print(
            "Available transitions selected:",
            len(transitions)
        )

        for index, transition in enumerate(transitions):
            flow_path = transition["flow_path"]
            image1_path = transition["image1_path"]
            image2_path = transition["image2_path"]
            frame_name = transition["frame_name"]

            print("\nProcessing:", frame_name)

            image1 = cv2.imread(str(image1_path))
            image2 = cv2.imread(str(image2_path))

            if image1 is None or image2 is None:
                raise IOError(
                    "Could not read images for " + frame_name
                )

            ground_truth = load_flo(flow_path)

            valid, occlusion = load_masks(
                sequence, flow_path
            )

            if image1.shape[:2] != ground_truth.shape[:2]:
                raise ValueError(
                    "Image/GT dimensions mismatch: "
                    + frame_name
                )

            if image2.shape[:2] != ground_truth.shape[:2]:
                raise ValueError(
                    "Second image/GT dimensions mismatch: "
                    + frame_name
                )

            if valid.shape != ground_truth.shape[:2]:
                raise ValueError(
                    "Invalid mask dimensions mismatch: "
                    + frame_name
                )

            print(
                "Resolution:",
                image1.shape[1],
                "x",
                image1.shape[0]
            )

            print(
                "Valid pixels:",
                int(np.sum(valid))
            )

            start = time.perf_counter()

            prediction = predict_raft(
                model,
                transforms,
                image1,
                image2
            )

            runtime = time.perf_counter() - start

            metrics, epe = calculate_metrics(
                prediction,
                ground_truth,
                valid,
                occlusion
            )

            record = {
                "sequence": sequence,
                "frame": frame_name,
                **metrics,
                "runtime_seconds": runtime,
                "status": "success",
            }

            pair_records.append(record)

            print(
                f"RAFT Mean EPE: {metrics['mean_epe']:.6f}"
            )

            print(
                f"RAFT Median EPE: {metrics['median_epe']:.6f}"
            )

            print(
                f"RAFT Runtime: {runtime:.3f}s"
            )

            if metrics.get("occluded_mean_epe") is not None:
                print(
                    "Occluded EPE:",
                    f"{metrics['occluded_mean_epe']:.6f}"
                )

                print(
                    "Non-occluded EPE:",
                    f"{metrics['non_occluded_mean_epe']:.6f}"
                )

            # Save detailed visualizations for the first
            # evaluated transition of each sequence.
            if SAVE_VISUALIZATIONS and index == 0:
                save_visualizations(
                    sequence,
                    frame_name,
                    image1,
                    ground_truth,
                    prediction,
                    epe,
                    valid,
                    occlusion
                )

            # Keep intermediate results safe.
            write_csv(
                OUTPUT_ROOT / "per_pair_results.csv",
                pair_records
            )

    # --------------------------------------------------------
    # FINAL AGGREGATION
    # --------------------------------------------------------

    aggregate = aggregate_results(pair_records)

    sequence_summary = calculate_sequence_summary(
        pair_records
    )

    write_csv(
        OUTPUT_ROOT / "sequence_results.csv",
        sequence_summary
    )

    write_csv(
        OUTPUT_ROOT / "aggregate_results.csv",
        [aggregate]
    )

    save_sequence_chart(sequence_summary)
    save_occlusion_chart(aggregate)

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STAGE 7 - TASK 5: SEQUENCE SUMMARY")
    print("=" * 70)

    for result in sequence_summary:
        print(
            f"{result['sequence']:15s} "
            f"Mean EPE={result['weighted_mean_epe']:.6f}, "
            f"Pairs={result['image_pairs']}"
        )

    print("\n" + "=" * 70)
    print("OVERALL SINTEL RESULTS")
    print("=" * 70)

    print("Sequences:", aggregate["sequences"])
    print("Image pairs:", aggregate["image_pairs"])
    print("Valid pixels:", aggregate["total_valid_pixels"])

    print(
        "Weighted mean EPE:",
        f"{aggregate['weighted_mean_epe']:.6f}"
    )

    print(
        "Mean pair EPE:",
        f"{aggregate['mean_pair_epe']:.6f}"
    )

    print(
        "Mean runtime:",
        f"{aggregate['mean_runtime_seconds']:.3f}s"
    )

    print(
        "Weighted occluded EPE:",
        aggregate["weighted_occluded_mean_epe"]
    )

    print(
        "Weighted non-occluded EPE:",
        aggregate["weighted_non_occluded_mean_epe"]
    )

    print("\nResults saved to:", OUTPUT_ROOT)

    print("\nSTAGE 7 - TASK 5 COMPLETED")


if __name__ == "__main__":
    main()
