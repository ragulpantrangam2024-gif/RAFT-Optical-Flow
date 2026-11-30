Stage 6 – RAFT Architecture and Pipeline Integration

Overview

This stage implements and integrates the major components of a RAFT-style optical flow architecture. The objective is to understand how CNN feature extraction, all-pairs correlation, multi-scale correlation lookup, coordinate updates and recurrent refinement work together.

The implementation is an educational RAFT-style pipeline, not an exact reproduction of the original RAFT architecture.

Tasks Completed

Task 1 – Feature Encoder Implementation

Implemented a BasicEncoder using convolutional and residual blocks.

Extracted 256-channel feature maps from two consecutive images.

Used shared encoder weights for both images.

Tested feature extraction using KITTI and MPI-Sintel images.

Saved the feature encoder checkpoint.

Task 2 – All-Pairs Correlation Volume

Implemented scaled dot-product correlation between feature maps.

Generated all-pairs correlation volumes.

Constructed a four-level correlation pyramid using average pooling.

Examined correlation distributions and selected correlation maps.

Saved correlation visualizations and numerical summaries.

Task 3 – Multi-Scale Correlation Lookup

Implemented local correlation lookup around coordinate locations.

Used four pyramid levels with a lookup radius of 4.

Generated 324-channel correlation features (81 values per level).

Validated lookup results against centre-point correlation values.

Saved lookup arrays and visualizations.

Task 4 – Coordinate Updates and Flow Refinement

Implemented coordinate grid generation.

Initialized optical flow using coordinate differences.

Applied controlled synthetic displacement updates.

Verified coordinate and flow consistency over five iterations.

Saved coordinate arrays, flow fields and visualizations.

Task 5 – Recurrent Update Block

Implemented the main recurrent refinement components:

Motion Encoder

Convolutional GRU (ConvGRU)

Flow Head

Context Encoder

Recurrent Update Block

The model performed five iterative flow updates on KITTI and MPI-Sintel image pairs.

Task 6 – Complete RAFT Pipeline Integration

Integrated the components into a single end-to-end inference pipeline:

Feature extraction

All-pairs correlation computation

Multi-scale correlation lookup

Motion encoding

Recurrent hidden-state updates

Iterative coordinate updates

Full-resolution flow reconstruction

Generated per-iteration and final flow visualizations, numerical flow arrays, magnitude maps, overlays and summary reports.

Implementation Configuration

Feature encoder channels: 256

Hidden state channels: 128

Context channels: 128

Correlation pyramid levels: 4

Correlation lookup radius: 4

Correlation lookup channels: 324

Recurrent iterations: 5

Execution device: CPU

Final Pipeline Results

KITTI

Input resolution: 1242 × 375

Final flow shape: (375, 1242, 2)

Mean flow magnitude: 1.518785

Maximum flow magnitude: 4.903072

Numerical validation: Passed

MPI-Sintel

Input resolution: 1024 × 436

Final flow shape: (436, 1024, 2)

Mean flow magnitude: 1.550685

Maximum flow magnitude: 5.488345

Numerical validation: Passed

Important Limitations

This implementation is an educational RAFT-style architecture.

The feature encoder uses the checkpoint generated in Task 1. The context encoder and recurrent update block use randomly initialized weights. Consequently, the generated flow fields demonstrate architectural execution and iterative refinement, not accurate or trained optical-flow predictions.

The results should not be interpreted as benchmark performance or compared directly with official RAFT results.

Technologies Used

Python

PyTorch

OpenCV

NumPy

Matplotlib

KITTI Optical Flow Dataset

MPI-Sintel Dataset

Stage Outcome

Successfully implemented and integrated the major components of a RAFT-style optical flow pipeline. Verified five recurrent updates and full-resolution flow generation on both KITTI and MPI-Sintel image pairs.