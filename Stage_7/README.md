Stage 7 – Pretrained RAFT Benchmarking and Evaluation

Overview

This stage focuses on evaluating a pretrained RAFT (Recurrent All-Pairs Field Transforms) Large model and comparing its performance with classical optical flow algorithms.

Experiments were conducted using the KITTI Optical Flow and MPI-Sintel datasets to investigate prediction accuracy, computational efficiency, motion-related errors and occlusion sensitivity.

Task 1 – Pretrained RAFT Inference

Implemented optical flow inference using Torchvision's pretrained RAFT Large model with C_T_SKHT_V2 weights.

Loaded and configured the pretrained model.

Applied image transformations and padding to dimensions divisible by 8.

Generated dense optical flow predictions for KITTI and Sintel image pairs.

Visualized flow using HSV colour representation.

Analysed flow magnitude and inference time.

Result: Successfully generated dense optical flow predictions for both datasets.

Task 2 – Classical Optical Flow vs RAFT Benchmarking

Compared pretrained RAFT Large against classical optical flow methods:

Lucas-Kanade

Farnebäck

Horn–Schunck

TV-L1

DIS Medium

Evaluated predictions using Mean EPE, Median EPE, EPE thresholds, KITTI Fl-all and runtime.

Result: RAFT achieved the lowest dense-flow Mean EPE on both selected benchmark pairs: 1.7096 pixels on KITTI and 0.1177 pixels on Sintel.

Task 3 – RAFT Error Analysis

Performed detailed error analysis using the predictions generated in Task 2.

Analysed endpoint error distributions and high-error regions.

Investigated performance across small, medium and large motion categories.

Compared occluded and non-occluded regions.

Generated error maps, histograms and visualizations.

Result: Identified increased optical flow errors in challenging motion regions and occluded areas.

Task 4 – Quantitative KITTI Evaluation

Evaluated five dense optical flow algorithms across ten selected KITTI training image pairs.

Analysed Mean EPE, Median EPE, standard deviation, percentile errors, EPE thresholds, Fl-all and runtime.

Aggregate results:

Algorithm

Mean EPE (px)

Fl-all

Farnebäck

32.813

64.08%

Horn–Schunck

45.335

96.88%

TV-L1

40.409

81.53%

DIS Medium

21.499

43.11%

RAFT Large

1.868

6.78%

Result: RAFT achieved the lowest Mean EPE and Fl-all among the evaluated methods.

Task 5 – Multi-Sequence MPI-Sintel Evaluation

Evaluated pretrained RAFT Large across ten selected MPI-Sintel sequences, using five consecutive frame transitions per sequence (50 image pairs).

Calculated Mean EPE, Median EPE, standard deviation and percentile errors.

Analysed performance separately for each sequence.

Evaluated occluded and non-occluded regions.

Generated sequence-wise comparisons, error maps and flow visualizations.

Results:

Weighted Mean EPE: 1.7701 pixels.

Mean inference time: 11.981 seconds per pair.

Occluded-region EPE: 8.1983 pixels.

Non-occluded-region EPE: 1.2258 pixels.

Result: Demonstrated scene-dependent performance and identified occlusion as a significant source of optical flow error.

Task 6 – Cross-Dataset Benchmarking and Final Analysis

Combined the results from previous tasks to analyse RAFT performance against classical algorithms on KITTI and MPI-Sintel.

Compared accuracy and runtime.

Analysed KITTI quantitative results.

Compared algorithms on a matched Sintel image pair.

Summarized RAFT performance across 50 Sintel image pairs.

Generated final comparison charts, CSV reports and research conclusions.

Result: RAFT provided the best accuracy in the selected benchmark comparisons, while classical methods, particularly DIS Medium, offered significantly faster CPU inference.

Technologies Used

Python, PyTorch, Torchvision, OpenCV, NumPy, Pandas and Matplotlib.

Overall Outcome

Successfully implemented a complete pretrained RAFT evaluation workflow, covering optical flow inference, classical algorithm benchmarking, quantitative evaluation, error analysis, multi-sequence testing and cross-dataset performance comparison.