
from pathlib import Path
import time
import struct
import csv
import gc

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from torchvision.models.optical_flow import (
    raft_large,
    Raft_Large_Weights
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = ROOT / "Stage_7"
OUTPUT_ROOT = STAGE_DIR / "results" / "Task 2"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

KITTI_IMAGE_DIR = (
    ROOT / "KITTI_Optical_Flow_2025"
    / "data_scene_flow" / "training" / "image_2"
)
KITTI_GT = (
    ROOT / "KITTI_Optical_Flow_2025"
    / "data_scene_flow" / "training" / "flow_occ"
)

SINTEL_IMAGE_DIR = (
    ROOT / "MPI-Sintel-training_images"
    / "training" / "final" / "alley_1"
)

# Adjust these if your Sintel ground-truth folder has a
# different name or location.
SINTEL_GT_ROOT_CANDIDATES = [
    ROOT / "training",
]

SINTEL_INVALID_ROOT_CANDIDATES = [
    ROOT / "training" / "invalid",
]

RAFT_WEIGHTS = Raft_Large_Weights.C_T_SKHT_V2

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# COMMON UTILITIES
# ============================================================

def load_bgr(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")

    return image


def to_gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def read_flo(path):
    """Read a Middlebury/Sintel .flo optical-flow file."""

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

    if data.size != height * width * 2:
        raise ValueError(f"Incomplete .flo file: {path}")

    return data.reshape(height, width, 2)


def read_kitti_gt(path):
    """
    KITTI flow PNG encoding:
    OpenCV reads BGR:
      channel 2 = horizontal flow
      channel 1 = vertical flow
      channel 0 = validity
    """

    encoded = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED
    )

    if encoded is None:
        raise FileNotFoundError(path)

    if encoded.ndim != 3 or encoded.shape[2] != 3:
        raise ValueError("Unexpected KITTI flow PNG format.")

    flow = np.zeros(
        (encoded.shape[0], encoded.shape[1], 2),
        dtype=np.float32
    )

    flow[..., 0] = (
        encoded[..., 2].astype(np.float32) - 32768.0
    ) / 64.0

    flow[..., 1] = (
        encoded[..., 1].astype(np.float32) - 32768.0
    ) / 64.0

    valid = encoded[..., 0] > 0

    return flow, valid


def find_sintel_gt():
    for root in SINTEL_GT_ROOT_CANDIDATES:
        candidate = root / "flow" / "alley_1" / "frame_0001.flo"

        if candidate.exists():
            return candidate

        candidate = root / "alley_1" / "frame_0001.flo"

        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "Could not locate Sintel frame_0001.flo. "
        "Check SINTEL_GT_ROOT_CANDIDATES."
    )


def find_sintel_invalid_mask():
    for root in SINTEL_INVALID_ROOT_CANDIDATES:
        candidate = root / "alley_1" / "frame_0001.png"

        if candidate.exists():
            return candidate

    return None


def load_sintel_gt():
    gt_path = find_sintel_gt()
    flow = read_flo(gt_path)

    invalid_path = find_sintel_invalid_mask()

    if invalid_path is not None:
        invalid = cv2.imread(
            str(invalid_path),
            cv2.IMREAD_UNCHANGED
        )

        if invalid is None:
            raise FileNotFoundError(invalid_path)

        valid = invalid == 0
    else:
        # Sintel .flo files use large/invalid values for
        # invalid pixels. Exclude non-finite and extreme values.
        valid = (
            np.isfinite(flow).all(axis=2)
            & (np.abs(flow).max(axis=2) < 1e9)
        )

        print(
            "WARNING: Sintel invalid mask not found. "
            "Using finite-flow validity filtering only."
        )

    valid &= np.isfinite(flow).all(axis=2)

    return flow, valid, gt_path


# ============================================================
# METRICS
# ============================================================

def evaluate_flow(predicted, ground_truth, valid, dataset):
    if predicted.shape != ground_truth.shape:
        raise ValueError(
            f"Shape mismatch: prediction={predicted.shape}, "
            f"ground truth={ground_truth.shape}"
        )

    error = np.linalg.norm(
        predicted - ground_truth,
        axis=2
    )

    gt_magnitude = np.linalg.norm(
        ground_truth,
        axis=2
    )

    valid = valid & np.isfinite(error)

    if valid.sum() == 0:
        raise ValueError("No valid ground-truth pixels.")

    epe = error[valid]
    gt_mag = gt_magnitude[valid]

    result = {
        "mean_epe": float(epe.mean()),
        "median_epe": float(np.median(epe)),
        "epe_lt_1_percent": float((epe < 1).mean() * 100),
        "epe_lt_3_percent": float((epe < 3).mean() * 100),
        "epe_lt_5_percent": float((epe < 5).mean() * 100),
        "valid_pixels": int(valid.sum()),
    }

    if dataset == "KITTI":
        outlier = (
            (epe > 3.0)
            & (epe > 0.05 * gt_mag)
        )

        result["fl_all_percent"] = float(
            outlier.mean() * 100
        )
    else:
        result["fl_all_percent"] = ""

    return result


# ============================================================
# FLOW VISUALIZATION
# ============================================================

def flow_to_color(flow):
    magnitude, angle = cv2.cartToPolar(
        flow[..., 0],
        flow[..., 1],
        angleInDegrees=True
    )

    hsv = np.zeros(
        (flow.shape[0], flow.shape[1], 3),
        dtype=np.uint8
    )

    hsv[..., 0] = (angle / 2).astype(np.uint8)
    hsv[..., 1] = 255

    scale = np.percentile(magnitude, 99)

    if scale > 0:
        hsv[..., 2] = np.clip(
            magnitude / scale * 255,
            0,
            255
        ).astype(np.uint8)

    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# ============================================================
# CLASSICAL DENSE ALGORITHMS
# ============================================================

def farneback_flow(gray1, gray2):
    return cv2.calcOpticalFlowFarneback(
        gray1,
        gray2,
        None,
        0.5,
        3,
        21,
        3,
        5,
        1.2,
        0
    )


def horn_schunck_flow(gray1, gray2, alpha=1.0, iterations=100):
    """Educational Horn-Schunck implementation."""

    first = gray1.astype(np.float32) / 255.0
    second = gray2.astype(np.float32) / 255.0

    kernel_x = np.array([
        [-1, 1],
        [-1, 1]
    ], dtype=np.float32) * 0.25

    kernel_y = np.array([
        [-1, -1],
        [1, 1]
    ], dtype=np.float32) * 0.25

    kernel_t = np.ones((2, 2), dtype=np.float32) * 0.25

    ix = cv2.filter2D(first, -1, kernel_x)
    ix += cv2.filter2D(second, -1, kernel_x)

    iy = cv2.filter2D(first, -1, kernel_y)
    iy += cv2.filter2D(second, -1, kernel_y)

    it = cv2.filter2D(second, -1, kernel_t)
    it -= cv2.filter2D(first, -1, kernel_t)

    u = np.zeros_like(first)
    v = np.zeros_like(first)

    average_kernel = np.array([
        [1 / 12, 1 / 6, 1 / 12],
        [1 / 6,  0,    1 / 6],
        [1 / 12, 1 / 6, 1 / 12]
    ], dtype=np.float32)

    for _ in range(iterations):
        u_avg = cv2.filter2D(u, -1, average_kernel)
        v_avg = cv2.filter2D(v, -1, average_kernel)

        correction = (
            ix * u_avg + iy * v_avg + it
        ) / (
            alpha ** 2 + ix ** 2 + iy ** 2
        )

        u = u_avg - ix * correction
        v = v_avg - iy * correction

    return np.stack([u, v], axis=2)


def tvl1_flow(gray1, gray2):
    if not hasattr(cv2, "optflow"):
        raise RuntimeError(
            "cv2.optflow unavailable. Install opencv-contrib-python."
        )

    if not hasattr(cv2.optflow, "DualTVL1OpticalFlow_create"):
        raise RuntimeError(
            "TV-L1 implementation unavailable in this OpenCV build."
        )

    algorithm = cv2.optflow.DualTVL1OpticalFlow_create()

    return algorithm.calc(
        gray1,
        gray2,
        None
    )


def dis_flow(gray1, gray2):
    algorithm = cv2.DISOpticalFlow_create(
        cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
    )

    return algorithm.calc(
        gray1,
        gray2,
        None
    )


# ============================================================
# SPARSE LUCAS-KANADE
# ============================================================

def lucas_kanade_sparse(gray1, gray2, ground_truth, valid):
    points = cv2.goodFeaturesToTrack(
        gray1,
        maxCorners=1000,
        qualityLevel=0.01,
        minDistance=7,
        blockSize=7
    )

    if points is None:
        raise RuntimeError("Lucas-Kanade found no feature points.")

    tracked, status, _ = cv2.calcOpticalFlowPyrLK(
        gray1,
        gray2,
        points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(
            cv2.TERM_CRITERIA_EPS
            | cv2.TERM_CRITERIA_COUNT,
            30,
            0.01
        )
    )

    p0 = points.reshape(-1, 2)
    p1 = tracked.reshape(-1, 2)

    x = np.round(p0[:, 0]).astype(int)
    y = np.round(p0[:, 1]).astype(int)

    inside = (
        (x >= 0) & (x < valid.shape[1])
        & (y >= 0) & (y < valid.shape[0])
    )

    good = status.reshape(-1).astype(bool) & inside

    selected = np.where(good)[0]
    selected = selected[valid[y[selected], x[selected]]]

    if len(selected) == 0:
        raise RuntimeError(
            "No valid tracked Lucas-Kanade points."
        )

    estimated = p1[selected] - p0[selected]
    reference = ground_truth[
        y[selected],
        x[selected]
    ]

    error = np.linalg.norm(
        estimated - reference,
        axis=1
    )

    result = {
        "tracked_points": int(len(points)),
        "valid_tracked_points": int(len(selected)),
        "mean_epe": float(error.mean()),
        "median_epe": float(np.median(error)),
        "epe_lt_1_percent": float((error < 1).mean() * 100),
        "epe_lt_3_percent": float((error < 3).mean() * 100),
        "epe_lt_5_percent": float((error < 5).mean() * 100),
    }

    return result


# ============================================================
# PRETRAINED RAFT
# ============================================================

def load_raft():
    print("\nLoading pretrained RAFT Large...")

    model = raft_large(
        weights=RAFT_WEIGHTS,
        progress=True
    ).to(DEVICE)

    model.eval()

    return model, RAFT_WEIGHTS.transforms()


def raft_predict(model, transforms, image1_bgr, image2_bgr):
    image1 = cv2.cvtColor(image1_bgr, cv2.COLOR_BGR2RGB)
    image2 = cv2.cvtColor(image2_bgr, cv2.COLOR_BGR2RGB)

    tensor1 = torch.from_numpy(image1.copy()).permute(2, 0, 1).unsqueeze(0)
    tensor2 = torch.from_numpy(image2.copy()).permute(2, 0, 1).unsqueeze(0)

    height, width = tensor1.shape[-2:]

    pad_h = (8 - height % 8) % 8
    pad_w = (8 - width % 8) % 8

    padding = (0, pad_w, 0, pad_h)

    tensor1 = F.pad(tensor1, padding, mode="replicate")
    tensor2 = F.pad(tensor2, padding, mode="replicate")

    tensor1, tensor2 = transforms(tensor1, tensor2)

    tensor1 = tensor1.to(DEVICE)
    tensor2 = tensor2.to(DEVICE)

    with torch.inference_mode():
        predictions = model(tensor1, tensor2)

    flow = predictions[-1][
        :, :, :height, :width
    ]

    result = (
        flow[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )

    del predictions, tensor1, tensor2
    return result


# ============================================================
# BENCHMARK RUNNER
# ============================================================

def run_dense_method(
    name,
    function,
    gray1,
    gray2,
    ground_truth,
    valid,
    dataset,
    output_dir,
    color_image
):
    print(f"\nRunning {name}...")

    start = time.perf_counter()

    prediction = function()

    runtime = time.perf_counter() - start

    prediction = np.asarray(
        prediction,
        dtype=np.float32
    )

    if prediction.shape != ground_truth.shape:
        raise ValueError(
            f"{name} returned {prediction.shape}; "
            f"expected {ground_truth.shape}"
        )

    if not np.isfinite(prediction).all():
        raise ValueError(
            f"{name} returned non-finite flow values."
        )

    metrics = evaluate_flow(
        prediction,
        ground_truth,
        valid,
        dataset
    )

    metrics["algorithm"] = name
    metrics["runtime_seconds"] = float(runtime)

    np.save(
        output_dir / f"{name.lower()}_flow.npy",
        prediction
    )

    color = flow_to_color(prediction)

    cv2.imwrite(
        str(output_dir / f"{name.lower()}_flow_color.png"),
        color
    )

    overlay = cv2.addWeighted(
        color_image,
        0.55,
        color,
        0.45,
        0
    )

    cv2.imwrite(
        str(output_dir / f"{name.lower()}_overlay.png"),
        overlay
    )

    print(
        f"{name}: EPE={metrics['mean_epe']:.4f}, "
        f"runtime={runtime:.4f}s"
    )

    return metrics



def write_csv(path, records):
    if not records:
        return

    # Collect every field from every record.
    # This supports both successful and skipped algorithms.
    fields = list(dict.fromkeys(
        key
        for record in records
        for key in record.keys()
    ))

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(records)

# ============================================================
# DATASET BENCHMARK
# ============================================================

def benchmark_dataset(
    dataset,
    image1_path,
    image2_path,
    gt_path=None
):
    print("\n" + "=" * 70)
    print(f"BENCHMARKING {dataset}")
    print("=" * 70)

    output_dir = OUTPUT_ROOT / dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    image1 = load_bgr(image1_path)
    image2 = load_bgr(image2_path)

    if image1.shape != image2.shape:
        raise ValueError("Image pair dimensions do not match.")

    if dataset == "KITTI":
        ground_truth, valid = read_kitti_gt(gt_path)
    else:
        ground_truth, valid, gt_path = load_sintel_gt()

    if ground_truth.shape[:2] != image1.shape[:2]:
        raise ValueError(
            "Ground-truth and image dimensions do not match."
        )

    print(f"Image resolution: {image1.shape[1]} x {image1.shape[0]}")
    print(f"Ground-truth file: {gt_path}")
    print(f"Valid pixels: {valid.sum():,}")

    gray1 = to_gray(image1)
    gray2 = to_gray(image2)

    dense_records = []

    # Dense classical algorithms.
    methods = [
        (
            "Farneback",
            lambda: farneback_flow(gray1, gray2)
        ),
        (
            "Horn_Schunck",
            lambda: horn_schunck_flow(gray1, gray2)
        ),
        (
            "TV_L1",
            lambda: tvl1_flow(gray1, gray2)
        ),
        (
            "DIS",
            lambda: dis_flow(gray1, gray2)
        )
    ]

    for name, function in methods:
        try:
            result = run_dense_method(
                name,
                function,
                gray1,
                gray2,
                ground_truth,
                valid,
                dataset,
                output_dir,
                image1
            )

            dense_records.append(result)

        except Exception as error:
            print(f"WARNING: {name} skipped: {error}")

            dense_records.append({
                "algorithm": name,
                "error": str(error)
            })

    # Pretrained RAFT.
    raft_model, raft_transforms = load_raft()

    raft_result = run_dense_method(
        "RAFT_Large",
        lambda: raft_predict(
            raft_model,
            raft_transforms,
            image1,
            image2
        ),
        gray1,
        gray2,
        ground_truth,
        valid,
        dataset,
        output_dir,
        image1
    )

    dense_records.append(raft_result)

    del raft_model
    gc.collect()

    # Sparse Lucas-Kanade, evaluated at tracked points only.
    print("\nRunning sparse Lucas-Kanade...")

    start = time.perf_counter()

    lk_result = lucas_kanade_sparse(
        gray1,
        gray2,
        ground_truth,
        valid
    )

    lk_runtime = time.perf_counter() - start

    lk_result["algorithm"] = "Lucas_Kanade_sparse"
    lk_result["runtime_seconds"] = float(lk_runtime)

    write_csv(
        output_dir / "dense_benchmark_results.csv",
        dense_records
    )

    write_csv(
        output_dir / "lucas_kanade_sparse_results.csv",
        [lk_result]
    )

    # Human-readable summary.
    summary = [
        f"STAGE 7 - TASK 2: {dataset} BENCHMARK",
        "=" * 55,
        f"Image resolution: {image1.shape[1]} x {image1.shape[0]}",
        f"Valid GT pixels: {valid.sum()}",
        "",
        "DENSE ALGORITHM RESULTS"
    ]

    for record in dense_records:
        if "mean_epe" not in record:
            summary.append(
                f"{record['algorithm']}: SKIPPED - {record.get('error', '')}"
            )
            continue

        summary.append(
            f"{record['algorithm']}: "
            f"Mean EPE={record['mean_epe']:.6f}, "
            f"Median EPE={record['median_epe']:.6f}, "
            f"Runtime={record['runtime_seconds']:.6f}s"
        )

    summary.extend([
        "",
        "SPARSE LUCAS-KANADE RESULTS",
        f"Tracked points: {lk_result['tracked_points']}",
        f"Valid tracked points: {lk_result['valid_tracked_points']}",
        f"Mean EPE: {lk_result['mean_epe']:.6f}",
        f"Median EPE: {lk_result['median_epe']:.6f}",
        f"Runtime: {lk_result['runtime_seconds']:.6f}s",
        "",
        "NOTE: Lucas-Kanade is evaluated only at valid tracked points.",
        "Dense algorithms are evaluated over the common valid GT mask."
    ])

    with open(
        output_dir / "benchmark_summary.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write("\n".join(summary))

    print("\n" + "\n".join(summary))


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("STAGE 7 - TASK 2: OPTICAL FLOW BENCHMARK")
    print("=" * 70)

    print(f"Device: {DEVICE}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"PyTorch: {torch.__version__}")

    # KITTI pair and ground truth.
    benchmark_dataset(
        "KITTI",
        KITTI_IMAGE_DIR / "000000_10.png",
        KITTI_IMAGE_DIR / "000000_11.png",
        KITTI_GT / "000000_10.png"
    )

    # Sintel pair and ground truth.
    benchmark_dataset(
        "Sintel",
        SINTEL_IMAGE_DIR / "frame_0001.png",
        SINTEL_IMAGE_DIR / "frame_0002.png"
    )

    print("\n" + "=" * 70)
    print("STAGE 7 - TASK 2 COMPLETED")
    print(f"Results saved to: {OUTPUT_ROOT}")
    print("=" * 70)


if __name__ == "__main__":
    main()
