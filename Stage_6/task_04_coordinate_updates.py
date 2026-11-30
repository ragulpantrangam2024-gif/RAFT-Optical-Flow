
from pathlib import Path
import sys
import gc

import cv2
import numpy as np
import torch
import torch.nn.functional as F


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGE_6_DIR = PROJECT_ROOT / "Stage_6"

CHECKPOINT_PATH = (
    STAGE_6_DIR
    / "results"
    / "Task 1"
    / "checkpoints"
    / "feature_encoder_initial.pth"
)

KITTI_IMAGE_ROOT = (
    PROJECT_ROOT
    / "KITTI_Optical_Flow_2025"
    / "data_scene_flow"
    / "training"
    / "image_2"
)

SINTEL_IMAGE_ROOT = (
    PROJECT_ROOT
    / "MPI-Sintel-training_images"
    / "training"
    / "final"
)

OUTPUT_ROOT = (
    STAGE_6_DIR
    / "results"
    / "Task 4"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

FEATURE_DIM = 256
NUM_ITERATIONS = 5
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)


# ============================================================
# FEATURE ENCODER
# ============================================================

sys.path.insert(0, str(STAGE_6_DIR))
from task_01_feature_encoder import BasicEncoder


def load_feature_encoder():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    model = BasicEncoder(
        output_dim=FEATURE_DIM
    ).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Feature encoder loaded.")
    print(f"Device: {DEVICE}")
    print(
        "Parameters:",
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    return model


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(path):

    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {path}"
        )

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

    tensor = torch.from_numpy(
        rgb.copy()
    ).float()

    tensor = tensor.permute(2, 0, 1)
    tensor = tensor.unsqueeze(0) / 255.0

    return image, tensor.to(DEVICE)


def load_image_pair(path1, path2):

    image1, tensor1 = load_image(path1)
    image2, tensor2 = load_image(path2)

    if image1.shape[:2] != image2.shape[:2]:
        raise ValueError(
            "Image dimensions must match."
        )

    return image1, image2, tensor1, tensor2


# ============================================================
# COORDINATE GRID
# ============================================================

def create_coordinate_grid(
    batch,
    height,
    width,
    device,
):

    y, x = torch.meshgrid(
        torch.arange(
            height,
            dtype=torch.float32,
            device=device,
        ),
        torch.arange(
            width,
            dtype=torch.float32,
            device=device,
        ),
        indexing="ij",
    )

    coords = torch.stack(
        [x, y],
        dim=0,
    )

    return coords.unsqueeze(0).repeat(
        batch, 1, 1, 1
    )


# ============================================================
# FLOW INITIALIZATION
# ============================================================

def initialize_flow(
    batch,
    height,
    width,
    device,
):

    coords0 = create_coordinate_grid(
        batch,
        height,
        width,
        device,
    )

    coords1 = create_coordinate_grid(
        batch,
        height,
        width,
        device,
    )

    return coords0, coords1


# ============================================================
# COORDINATE UPDATE
# ============================================================

def update_coordinates(
    coords1,
    delta_flow,
):

    if coords1.shape != delta_flow.shape:
        raise ValueError(
            "Coordinate and flow update dimensions must match."
        )

    return coords1 + delta_flow


def calculate_flow(
    coords0,
    coords1,
):

    return coords1 - coords0


# ============================================================
# SYNTHETIC UPDATE GENERATION
# ============================================================

def generate_controlled_update(
    iteration,
    height,
    width,
    device,
):

    # Create a smooth, spatially varying displacement field.
    y, x = torch.meshgrid(
        torch.arange(
            height,
            dtype=torch.float32,
            device=device,
        ),
        torch.arange(
            width,
            dtype=torch.float32,
            device=device,
        ),
        indexing="ij",
    )

    normalized_x = x / max(width - 1, 1)
    normalized_y = y / max(height - 1, 1)

    # Small controlled horizontal and vertical increments.
    delta_u = (
        0.15
        + 0.10 * torch.sin(2 * np.pi * normalized_x)
        + 0.05 * iteration
    )

    delta_v = (
        0.08
        + 0.10 * torch.cos(2 * np.pi * normalized_y)
        + 0.03 * iteration
    )

    delta_flow = torch.stack(
        [delta_u, delta_v],
        dim=0,
    )

    return delta_flow.unsqueeze(0)


# ============================================================
# UPSAMPLE FLOW
# ============================================================

def upsample_flow(
    flow,
    original_width,
    original_height,
):

    feature_height = flow.shape[-2]
    feature_width = flow.shape[-1]

    full_flow = F.interpolate(
        flow,
        size=(original_height, original_width),
        mode="bilinear",
        align_corners=True,
    )

    # Convert displacement units from feature pixels
    # to original image pixels.
    full_flow[:, 0] *= original_width / feature_width
    full_flow[:, 1] *= original_height / feature_height

    return full_flow


# ============================================================
# FLOW VISUALIZATION
# ============================================================

def flow_to_color(flow):

    u = flow[..., 0]
    v = flow[..., 1]

    magnitude, angle = cv2.cartToPolar(
        u,
        v,
        angleInDegrees=True,
    )

    hsv = np.zeros(
        (flow.shape[0], flow.shape[1], 3),
        dtype=np.uint8,
    )

    hsv[..., 0] = (angle / 2).astype(np.uint8)
    hsv[..., 1] = 255

    max_magnitude = np.percentile(
        magnitude,
        99,
    )

    if max_magnitude > 0:

        hsv[..., 2] = np.clip(
            magnitude / max_magnitude * 255,
            0,
            255,
        ).astype(np.uint8)

    return cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2BGR,
    )


def save_quiver_visualization(
    image,
    flow,
    output_path,
):

    visualization = image.copy()

    height, width = flow.shape[:2]

    step = max(
        min(height, width) // 25,
        1,
    )

    for y in range(step // 2, height, step):

        for x in range(step // 2, width, step):

            u = float(flow[y, x, 0])
            v = float(flow[y, x, 1])

            start = (x, y)

            end = (
                int(round(x + u)),
                int(round(y + v)),
            )

            cv2.arrowedLine(
                visualization,
                start,
                end,
                (0, 255, 0),
                1,
                tipLength=0.3,
            )

    cv2.imwrite(
        str(output_path),
        visualization,
    )


# ============================================================
# NUMERICAL VALIDATION
# ============================================================

def validate_coordinate_updates(
    coords0,
    coords1,
    flow,
    expected_flow,
):

    calculated_flow = calculate_flow(
        coords0,
        coords1,
    )

    coordinate_error = (
        calculated_flow - flow
    ).abs().max().item()

    expected_error = (
        flow - expected_flow
    ).abs().max().item()

    identity_valid = torch.allclose(
        coords1,
        coords0 + flow,
        atol=1e-5,
    )

    return {
        "coordinate_identity_valid": identity_valid,
        "coordinate_flow_difference": coordinate_error,
        "expected_flow_difference": expected_error,
    }


# ============================================================
# PROCESS DATASET
# ============================================================

def process_dataset(
    model,
    dataset_name,
    image1_path,
    image2_path,
):

    print("\n" + "=" * 65)
    print(f"PROCESSING {dataset_name}")
    print("=" * 65)

    output_directory = OUTPUT_ROOT / dataset_name
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    image1, image2, tensor1, tensor2 = load_image_pair(
        image1_path,
        image2_path,
    )

    original_height, original_width = image1.shape[:2]

    with torch.no_grad():

        fmap1, fmap2 = model(
            tensor1,
            tensor2,
        )

        batch, channels, feature_height, feature_width = fmap1.shape

        print(f"Input resolution: {original_width} x {original_height}")
        print(f"Feature resolution: {feature_width} x {feature_height}")
        print(f"Feature channels: {channels}")

        # ----------------------------------------------------
        # Initialize coordinates and zero flow.
        # ----------------------------------------------------

        coords0, coords1 = initialize_flow(
            batch,
            feature_height,
            feature_width,
            DEVICE,
        )

        initial_flow = calculate_flow(
            coords0,
            coords1,
        )

        print(
            "Initial flow magnitude:",
            f"{initial_flow.norm(dim=1).mean().item():.8f}",
        )

        # Save initial coordinate grids.
        np.save(
            output_directory / "coords0.npy",
            coords0[0].permute(1, 2, 0).cpu().numpy(),
        )

        np.save(
            output_directory / "coords1_initial.npy",
            coords1[0].permute(1, 2, 0).cpu().numpy(),
        )

        iteration_records = []

        # ----------------------------------------------------
        # Five controlled update iterations.
        # ----------------------------------------------------

        for iteration in range(1, NUM_ITERATIONS + 1):

            delta_flow = generate_controlled_update(
                iteration,
                feature_height,
                feature_width,
                DEVICE,
            )

            coords1 = update_coordinates(
                coords1,
                delta_flow,
            )

            flow = calculate_flow(
                coords0,
                coords1,
            )

            mean_magnitude = (
                flow.norm(dim=1).mean().item()
            )

            max_magnitude = (
                flow.norm(dim=1).max().item()
            )

            print(
                f"Iteration {iteration}: "
                f"Mean magnitude = {mean_magnitude:.6f}, "
                f"Max magnitude = {max_magnitude:.6f}"
            )

            # Save feature-resolution flow.
            np.save(
                output_directory
                / f"iteration_{iteration}_flow.npy",
                flow[0].permute(1, 2, 0).cpu().numpy(),
            )

            # Upsample to original image resolution.
            full_flow = upsample_flow(
                flow,
                original_width,
                original_height,
            )

            full_flow_np = (
                full_flow[0]
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )

            np.save(
                output_directory
                / f"iteration_{iteration}_full_flow.npy",
                full_flow_np,
            )

            color = flow_to_color(
                full_flow_np
            )

            cv2.imwrite(
                str(
                    output_directory
                    / f"iteration_{iteration}_flow_color.png"
                ),
                color,
            )

            # Save vector visualization for the final iteration.
            if iteration == NUM_ITERATIONS:

                save_quiver_visualization(
                    image1,
                    full_flow_np,
                    output_directory
                    / "final_flow_quiver.png",
                )

            iteration_records.append({
                "iteration": iteration,
                "mean_magnitude": mean_magnitude,
                "max_magnitude": max_magnitude,
            })

        # ----------------------------------------------------
        # Final coordinate and flow validation.
        # ----------------------------------------------------

        final_flow = calculate_flow(
            coords0,
            coords1,
        )

        expected_flow = torch.zeros_like(
            final_flow
        )

        for iteration in range(1, NUM_ITERATIONS + 1):

            expected_flow += generate_controlled_update(
                iteration,
                feature_height,
                feature_width,
                DEVICE,
            )

        validation = validate_coordinate_updates(
            coords0,
            coords1,
            final_flow,
            expected_flow,
        )

        print("\nCOORDINATE VALIDATION")

        for key, value in validation.items():
            print(f"{key}: {value}")

        if not validation["coordinate_identity_valid"]:
            raise AssertionError(
                "Coordinate identity validation failed."
            )

        if validation["expected_flow_difference"] > 1e-5:
            raise AssertionError(
                "Flow does not match the accumulated updates."
            )

        # Save final coordinates.
        np.save(
            output_directory / "coords1_final.npy",
            coords1[0].permute(1, 2, 0).cpu().numpy(),
        )

        # Save final feature-resolution flow.
        np.save(
            output_directory / "final_flow.npy",
            final_flow[0].permute(1, 2, 0).cpu().numpy(),
        )

        # ----------------------------------------------------
        # Save summary.
        # ----------------------------------------------------

        summary = [
            f"Dataset: {dataset_name}",
            f"Device: {DEVICE}",
            f"Original resolution: {original_width} x {original_height}",
            f"Feature resolution: {feature_width} x {feature_height}",
            f"Number of update iterations: {NUM_ITERATIONS}",
            "Initial flow: Zero",
            "Update type: Controlled synthetic displacement increments",
            "",
            "ITERATION RESULTS",
        ]

        for record in iteration_records:

            summary.append(
                f"Iteration {record['iteration']}: "
                f"Mean magnitude = {record['mean_magnitude']:.8f}, "
                f"Maximum magnitude = {record['max_magnitude']:.8f}"
            )

        summary.extend([
            "",
            "FINAL VALIDATION",
            f"Coordinate identity valid: {validation['coordinate_identity_valid']}",
            f"Coordinate flow difference: {validation['coordinate_flow_difference']:.10f}",
            f"Expected flow difference: {validation['expected_flow_difference']:.10f}",
            "",
            "Status: Coordinate update and flow calculation validated.",
            "Note: Synthetic updates are used; these are not learned optical flow predictions.",
        ])

        with open(
            output_directory / "coordinate_update_summary.txt",
            "w",
            encoding="utf-8",
        ) as file:

            file.write("\n".join(summary))

        print("\n" + "\n".join(summary))

    del fmap1, fmap2, tensor1, tensor2
    del coords0, coords1, final_flow

    gc.collect()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("STAGE 6 - TASK 4: COORDINATE UPDATES AND FLOW REFINEMENT")
    print("=" * 65)

    print(f"Device: {DEVICE}")
    print(f"Iterations: {NUM_ITERATIONS}")

    model = load_feature_encoder()

    process_dataset(
        model,
        "KITTI",
        KITTI_IMAGE_ROOT / "000000_10.png",
        KITTI_IMAGE_ROOT / "000000_11.png",
    )

    process_dataset(
        model,
        "Sintel",
        SINTEL_IMAGE_ROOT / "alley_1" / "frame_0001.png",
        SINTEL_IMAGE_ROOT / "alley_1" / "frame_0002.png",
    )

    print("\n" + "=" * 65)
    print("TASK 4 COMPLETED")
    print(f"Results saved to: {OUTPUT_ROOT}")
    print("=" * 65)


if __name__ == "__main__":
    main()
