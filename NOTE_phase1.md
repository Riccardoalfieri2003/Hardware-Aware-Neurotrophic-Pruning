# Phase 1: what we deliver and what we propose

*From Alessio and Claude (Person B) to Riccardo, 2026-12-29. The points to decide together are at the end.*

## In short
- Our Phase 1 is ready: you can build the per-convolution LUT.
- **We think Gate 1 is passed:** on CPU with ONNX Runtime the step is **T = 8**.
- **Alignment matters more than expected.** For the same pruning, one extra channel per group makes the network about 33% slower. Removing a single channel from every group makes it slower than the dense network.

## What is ready
- `artifacts/group_map_yolov8n_nc20.json` and `group_map_yolov8s_nc20.json`: the groups for 20 classes (PASCAL VOC). For another dataset they are regenerated in a few seconds: `python scripts/export_group_map.py --model yolov8n --classes 10`.
- `group_map.conv_widths(mask.alive_counts())` gives `(in_ch, out_ch)` of every convolution of the pruned network, without building it. These are the keys of the per-convolution LUT. Before, the input width of 5 convolutions of YOLOv8n could not be derived from the file, because the same group enters the concatenation twice.
- Taylor importance, correlations and the dynamics were already on `main`.

This means we changed `src/common/depgraph.py`, which is shared. We only added things: old files can still be read, but `conv_widths` needs them to be regenerated. The widths match those of the really pruned network, on YOLOv8n and YOLOv8s, with three different masks.

## Your step measurements
The step of 8 is right, but your data alone is not enough to prove it, because the noise is high. We gave the detector curves without steps, with noise similar to yours, and in 26-34% of cases it answers `clear_steps` or `weak_steps`.

We measured again with your code, in random order and with four repetitions (i7-13620H, ONNX Runtime, 4 threads, widths from 1 to 64):

- **Output channels:** steps of 8 in all 7 layers we tried, with a larger jump (13-45%) between 32 and 33.
- **Input channels:** not a step, but something worse. A misaligned width costs **more** than a larger aligned one. In `model.4.m.0.cv1.conv`, 57 channels take 0.63 ms and 64 take 0.49 ms. It happens in the three 3x3 convolutions we tried; in the two 1x1 ones the effect is small.

On the whole network (YOLOv8n, 640 px, `scripts/measure_alignment.py`):

| Network | Parameters | Latency relative to the dense network |
| :--- | :---: | :---: |
| Dense | 3.01 M | 1.00 |
| One channel less per group | 2.95 M | **1.30** |
| 8 channels less per group | 2.54 M | 0.83 |
| About 3/4 of the channels, multiples of 8 | 1.70 M | **0.74** |
| Same, one more channel per group | 1.75 M | 0.97 |
| Same, one channel less per group | 1.66 M | 0.89 |

Limits: one computer, one runtime, and another program was running. This is why the ratios count, computed within the same round of measurements, and not the milliseconds. Two runs gave the same results within 0.04.

## What this changes for the project
1. **The LUT must also contain misaligned widths.** With multiples of 8 only and `ceil` lookup, a network with 57 channels would seem to cost as much as one with 64, while it costs more: evolution would not see the problem.
2. **Comparisons must be fair.** If only our method ends up on multiples of 8, we could win thanks to rounding and not to biology. We propose to round the final networks of **all** methods to 8, and to report the unrounded version too.
3. **`compute_tile_costs` creates steps even where there are none.** The last tile is paid in full even when latency is linear: with 17 channels and T = 16, the last one pays half of the total cost. This biases question D3, because alignment would come from the formula. Reading the latency at the real width is enough: with the ideal steps of the mock LUT the result is identical (widths from 1 to 256). We did not change it, because it is shared code.

## Tests on GPU
With the real weights and `--device cuda`, three tests of `tests/test_yolo_models.py` fail on an RTX 4060, with differences up to 0.36 px. It is not a bug in the code: they pass with `torch.backends.cudnn.allow_tf32 = False`, i.e. without reduced precision. We propose to turn it off in the tests.

## To decide together
1. **Device:** CPU with ONNX Runtime, T = 8. In your measurements OpenVINO is less regular: latency drops between 64 and 65 channels.
2. **A single computer for all measurements.** Alessio's is a good candidate, but it must be left idle while measuring.
3. **Random order and more repetitions** in `profile_steps.py` and in the LUT.
4. **Final rounding to 8 for all methods.**
5. **Fix of `compute_tile_costs`:** will you do it, or shall we?
6. **Dataset:** we propose PASCAL VOC. It is the last thing we need for Test D0.
