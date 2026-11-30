
from pathlib import Path
import sys
import gc

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGE_6_DIR = PROJECT_ROOT / "Stage_6"

CHECKPOINT_PATH = (
    STAGE_6_DIR / "results" / "Task 1"
    / "checkpoints" / "feature_encoder_initial.pth"
)

KITTI_IMAGE_ROOT = (
    PROJECT_ROOT / "KITTI_Optical_Flow_2025"
    / "data_scene_flow" / "training" / "image_2"
)

SINTEL_IMAGE_ROOT = (
    PROJECT_ROOT / "MPI-Sintel-training_images"
    / "training" / "final"
)

OUTPUT_ROOT = STAGE_6_DIR / "results" / "Task 5"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

FEATURE_DIM = 256
HIDDEN_DIM = 128
CONTEXT_DIM = 128
CORRELATION_CHANNELS = 324
NUM_LEVELS = 4
RADIUS = 4
NUM_ITERATIONS = 5

SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

sys.path.insert(0, str(STAGE_6_DIR))

from task_01_feature_encoder import BasicEncoder
from task_03_multiscale_correlation_lookup import (
    compute_all_pairs_correlation,
    build_correlation_pyramid,
    create_coordinate_grid,
    correlation_lookup,
)


# ============================================================
# MOTION ENCODER
# ============================================================

class MotionEncoder(nn.Module):

    def __init__(
        self,
        correlation_channels=CORRELATION_CHANNELS,
    ):
        super().__init__()

        # Correlation branch.
        self.corr_conv1 = nn.Conv2d(
            correlation_channels,
            256,
            kernel_size=1,
        )

        self.corr_conv2 = nn.Conv2d(
            256,
            192,
            kernel_size=3,
            padding=1,
        )

        # Current-flow branch.
        self.flow_conv1 = nn.Conv2d(
            2,
            128,
            kernel_size=7,
            padding=3,
        )

        self.flow_conv2 = nn.Conv2d(
            128,
            64,
            kernel_size=3,
            padding=1,
        )

        # Combine correlation and flow features.
        self.combine = nn.Conv2d(
            192 + 64,
            126,
            kernel_size=3,
            padding=1,
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, correlation, flow):

        corr_features = self.relu(
            self.corr_conv1(correlation)
        )

        corr_features = self.relu(
            self.corr_conv2(corr_features)
        )

        flow_features = self.relu(
            self.flow_conv1(flow)
        )

        flow_features = self.relu(
            self.flow_conv2(flow_features)
        )

        combined = torch.cat(
            [corr_features, flow_features],
            dim=1,
        )

        output = self.relu(
            self.combine(combined)
        )

        # Include the original two flow channels.
        return torch.cat(
            [output, flow],
            dim=1,
        )


# ============================================================
# CONVGRU
# ============================================================

class ConvGRU(nn.Module):

    def __init__(
        self,
        hidden_dim=HIDDEN_DIM,
        input_dim=HIDDEN_DIM + CONTEXT_DIM,
    ):
        super().__init__()

        combined_dim = hidden_dim + input_dim

        self.convz = nn.Conv2d(
            combined_dim,
            hidden_dim,
            kernel_size=3,
            padding=1,
        )

        self.convr = nn.Conv2d(
            combined_dim,
            hidden_dim,
            kernel_size=3,
            padding=1,
        )

        self.convq = nn.Conv2d(
            combined_dim,
            hidden_dim,
            kernel_size=3,
            padding=1,
        )

    def forward(self, hidden, inputs):

        combined = torch.cat(
            [hidden, inputs],
            dim=1,
        )

        update_gate = torch.sigmoid(
            self.convz(combined)
        )

        reset_gate = torch.sigmoid(
            self.convr(combined)
        )

        candidate_input = torch.cat(
            [reset_gate * hidden, inputs],
            dim=1,
        )

        candidate = torch.tanh(
            self.convq(candidate_input)
        )

        hidden_new = (
            (1.0 - update_gate) * hidden
            + update_gate * candidate
        )

        return hidden_new


# ============================================================
# FLOW HEAD
# ============================================================

class FlowHead(nn.Module):

    def __init__(
        self,
        input_dim=HIDDEN_DIM,
    ):
        super().__init__()

        self.conv1 = nn.Conv2d(
            input_dim,
            256,
            kernel_size=3,
            padding=1,
        )

        self.conv2 = nn.Conv2d(
            256,
            2,
            kernel_size=3,
            padding=1,
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, hidden):

        output = self.relu(
            self.conv1(hidden)
        )

        return self.conv2(output)


# ============================================================
# CONTEXT ENCODER
# ============================================================

class ContextEncoder(nn.Module):

    def __init__(
        self,
        input_dim=FEATURE_DIM,
    ):
        super().__init__()

        self.conv = nn.Conv2d(
            input_dim,
            HIDDEN_DIM + CONTEXT_DIM,
            kernel_size=3,
            padding=1,
        )

    def forward(self, features):

        output = self.conv(features)

        hidden, context = torch.split(
            output,
            [HIDDEN_DIM, CONTEXT_DIM],
            dim=1,
        )

        hidden = torch.tanh(hidden)
        context = F.relu(context)

        return hidden, context


# ============================================================
# RECURRENT UPDATE BLOCK
# ============================================================

class RecurrentUpdateBlock(nn.Module):

    def __init__(self):

        super().__init__()

        self.motion_encoder = MotionEncoder()

        self.gru = ConvGRU()

        self.flow_head = FlowHead()

    def forward(
        self,
        hidden,
        context,
        correlation,
        flow,
    ):

        motion_features = self.motion_encoder(
            correlation,
            flow,
        )

        gru_inputs = torch.cat(
            [context, motion_features],
            dim=1,
        )

        hidden = self.gru(
            hidden,
            gru_inputs,
        )

        delta_flow = self.flow_head(hidden)

        return hidden, delta_flow


# ============================================================
# COMPLETE FEATURE AND UPDATE MODEL
# ============================================================

class RAFTUpdateModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.feature_encoder = BasicEncoder(
            output_dim=FEATURE_DIM
        )

        self.context_encoder = ContextEncoder()

        self.update_block = RecurrentUpdateBlock()

    def forward(self, image1, image2):

        # Extract feature maps.
        fmap1, fmap2 = self.feature_encoder(
            image1,
            image2,
        )

        # Build context features from the first image.
        hidden, context = self.context_encoder(
            fmap1
        )

        batch, _, height, width = fmap1.shape

        # Construct all-pairs correlation and pyramid.
        correlation = compute_all_pairs_correlation(
            fmap1,
            fmap2,
        )

        pyramid = build_correlation_pyramid(
            correlation,
            NUM_LEVELS,
        )

        # Initial coordinates and zero flow.
        coords0 = create_coordinate_grid(
            batch,
            height,
            width,
            image1.device,
        )

        coords1 = coords0.clone()

        flow = torch.zeros_like(coords0)

        predictions = []

        for iteration in range(NUM_ITERATIONS):

            # Coordinates are not backpropagated through lookup.
            coords1 = coords1.detach()

            flow = coords1 - coords0

            # Multi-scale correlation lookup.
            corr_features = correlation_lookup(
                pyramid,
                coords1,
                RADIUS,
            )

            # Recurrent update.
            hidden, delta_flow = self.update_block(
                hidden,
                context,
                corr_features,
                flow,
            )

            # Update target coordinates.
            coords1 = coords1 + delta_flow

            flow = coords1 - coords0

            predictions.append({
                "flow": flow,
                "delta_flow": delta_flow,
                "hidden": hidden,
            })

            print(
                f"Iteration {iteration + 1}: "
                f"Flow shape {tuple(flow.shape)}, "
                f"Delta shape {tuple(delta_flow.shape)}"
            )

        return predictions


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


# ============================================================
# CHECKPOINT LOADING
# ============================================================

def load_model():

    model = RAFTUpdateModel().to(DEVICE)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
    )

    model.feature_encoder.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model


# ============================================================
# FLOW UPSAMPLING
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

    full_flow[:, 0] *= (
        original_width / feature_width
    )

    full_flow[:, 1] *= (
        original_height / feature_height
    )

    return full_flow


# ============================================================
# VISUALIZATION
# ============================================================

def flow_to_color(flow):

    magnitude, angle = cv2.cartToPolar(
        flow[..., 0],
        flow[..., 1],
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


# ============================================================
# DATASET PROCESSING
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

    image1, tensor1 = load_image(image1_path)
    image2, tensor2 = load_image(image2_path)

    if image1.shape[:2] != image2.shape[:2]:
        raise ValueError(
            "Input image dimensions do not match."
        )

    original_height, original_width = image1.shape[:2]

    print(
        f"Input resolution: "
        f"{original_width} x {original_height}"
    )

    with torch.no_grad():

        predictions = model(
            tensor1,
            tensor2,
        )

        iteration_records = []

        for index, prediction in enumerate(
            predictions,
            start=1,
        ):

            flow = prediction["flow"]
            delta_flow = prediction["delta_flow"]
            hidden = prediction["hidden"]

            flow_magnitude = torch.sqrt(
                flow[:, 0] ** 2
                + flow[:, 1] ** 2
            )

            delta_magnitude = torch.sqrt(
                delta_flow[:, 0] ** 2
                + delta_flow[:, 1] ** 2
            )

            print(
                f"Iteration {index}: "
                f"Mean flow = {flow_magnitude.mean().item():.6f}, "
                f"Mean update = {delta_magnitude.mean().item():.6f}"
            )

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

            flow_color = flow_to_color(
                full_flow_np
            )

            np.save(
                output_directory
                / f"iteration_{index}_flow.npy",
                flow[0].permute(1, 2, 0).cpu().numpy(),
            )

            np.save(
                output_directory
                / f"iteration_{index}_delta_flow.npy",
                delta_flow[0].permute(1, 2, 0).cpu().numpy(),
            )

            cv2.imwrite(
                str(
                    output_directory
                    / f"iteration_{index}_flow_color.png"
                ),
                flow_color,
            )

            iteration_records.append({
                "iteration": index,
                "mean_flow_magnitude": flow_magnitude.mean().item(),
                "max_flow_magnitude": flow_magnitude.max().item(),
                "mean_update_magnitude": delta_magnitude.mean().item(),
            })

        # Final outputs.
        final_flow = predictions[-1]["flow"]

        final_full_flow = upsample_flow(
            final_flow,
            original_width,
            original_height,
        )

        final_flow_np = (
            final_full_flow[0]
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )

        np.save(
            output_directory / "final_flow.npy",
            final_flow_np,
        )

        cv2.imwrite(
            str(output_directory / "final_flow_color.png"),
            flow_to_color(final_flow_np),
        )

        # Save hidden state for inspection.
        np.save(
            output_directory / "final_hidden_state.npy",
            predictions[-1]["hidden"][0]
            .cpu()
            .numpy(),
        )

        # Summary.
        summary = [
            f"Dataset: {dataset_name}",
            f"Device: {DEVICE}",
            f"Original resolution: {original_width} x {original_height}",
            f"Feature encoder channels: {FEATURE_DIM}",
            f"Hidden channels: {HIDDEN_DIM}",
            f"Context channels: {CONTEXT_DIM}",
            f"Correlation channels: {CORRELATION_CHANNELS}",
            f"Recurrent iterations: {NUM_ITERATIONS}",
            "",
            "ITERATION RESULTS",
        ]

        for record in iteration_records:

            summary.append(
                f"Iteration {record['iteration']}: "
                f"Mean flow = {record['mean_flow_magnitude']:.8f}, "
                f"Max flow = {record['max_flow_magnitude']:.8f}, "
                f"Mean update = {record['mean_update_magnitude']:.8f}"
            )

        summary.extend([
            "",
            f"Final flow shape: {final_flow_np.shape}",
            f"Final mean magnitude: "
            f"{np.linalg.norm(final_flow_np, axis=2).mean():.8f}",
            f"Final maximum magnitude: "
            f"{np.linalg.norm(final_flow_np, axis=2).max():.8f}",
            "",
            "Status: Recurrent update block executed successfully.",
            "Note: Update block weights are randomly initialized.",
            "Note: Predictions are architectural demonstrations, not trained optical flow results.",
        ])

        with open(
            output_directory / "recurrent_update_summary.txt",
            "w",
            encoding="utf-8",
        ) as file:

            file.write("\n".join(summary))

        print("\n" + "\n".join(summary))

    del predictions, tensor1, tensor2
    gc.collect()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("STAGE 6 - TASK 5: RECURRENT UPDATE BLOCK")
    print("=" * 65)

    print(f"Device: {DEVICE}")
    print(f"Recurrent iterations: {NUM_ITERATIONS}")

    model = load_model()

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Total model parameters: {total_parameters:,}")

    # KITTI.
    process_dataset(
        model,
        "KITTI",
        KITTI_IMAGE_ROOT / "000000_10.png",
        KITTI_IMAGE_ROOT / "000000_11.png",
    )

    # Sintel.
    process_dataset(
        model,
        "Sintel",
        SINTEL_IMAGE_ROOT / "alley_1" / "frame_0001.png",
        SINTEL_IMAGE_ROOT / "alley_1" / "frame_0002.png",
    )

    print("\n" + "=" * 65)
    print("TASK 5 COMPLETED")
    print(f"Results saved to: {OUTPUT_ROOT}")
    print("=" * 65)


if __name__ == "__main__":
    main()
