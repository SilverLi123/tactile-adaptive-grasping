# Module 4: Behavior-Cloning Grasp Policy Architectures

## 1. Unified Multi-Architecture Policy (`TactileGraspPolicy`)

To compare sensing modalities and temporal heads under identical training and evaluation code, a single `TactileGraspPolicy` class exposes seven architectures via `PolicyConfig.arch`:

| `arch` | Input Modalities | Encoder and Temporal Fusion | Trainable Params | Role |
|---|---|---|---:|---|
| `no_tactile` | Gripper history `(B, H, 1)` only | Flatten `(B, H)` -> MLP | 17,668 | Blind baseline |
| `force_gru` | Bilateral 12-D force + gripper pos | `LayerNorm` projection + state proj -> GRU -> MLP | 121,348 | Physical force baseline (aligned with FARM and `xensesdk`) |
| `res_force_gru` | `sign(f)·log1p(|f|)` force + gripper pos | Proprioceptive `base_head` + zero-init force residual GRU | 139,016 | OOD-force-compressed residual variant |
| `cnn_mlp` | Bilateral tactile images + gripper pos | Shared `TactileEncoder` + flatten `(B, H*160)` -> MLP | 344,260 | Non-recurrent visuotactile baseline |
| `cnn_gru` | Bilateral tactile images + gripper pos | Shared `TactileEncoder` + 1-layer GRU -> MLP | 390,084 | Recurrent visuotactile baseline (and v3 CSO backbone) |
| `res_cnn_gru` | Bilateral tactile images + gripper pos | `CompactTactileEncoder` (Avg+Max pool + Dropout) + zero-init residual GRU | 276,808 | Anti-overfitting offline visuotactile variant |
| `res_multimodal_gru` | Bilateral tactile images + `log1p` force + gripper pos | `CompactTactileEncoder` + force encoder + zero-init residual GRU | 302,344 | Multimodal image + force fusion |

## 2. Key Design Decisions

1. Compact 4-layer 2-D CNN (`TactileEncoder` / `CompactTactileEncoder`) instead of ResNet:
   Input frames are 6-channel bilateral tactile difference images (left RGB + right RGB stacked), whose statistics differ sharply from natural photographs. Four `Conv2d(stride=2) + BatchNorm2d + ReLU` blocks followed by global pooling (`AdaptiveAvgPool2d` in v1, concatenated `AvgPool + MaxPool` + `LayerNorm` in `CompactTactileEncoder`) keep parameters in the 277k–390k range, curbing overfitting on ~10k–24k frames while keeping real-time 30–100 Hz inference lightweight.
2. Shared CNN weights across time:
   `(B, H, 6, h, w)` is reshaped to `(B*H, 6, h, w)` through a single encoder and unflattened back to `(B, H, 128)` so every history step maps to the same embedding space.
3. Low-dimensional state projection before concatenation:
   Scalar `gripper_pos` passes through `Linear(1 -> 32) + ReLU` before concatenating with the 128-D tactile embedding so proprioception is not drowned out by high-dimensional tactile features.
4. Normalization statistics stored as buffers (`register_buffer`):
   Because step-1 and step-4 `target_delta` standard deviations differ by 3.3× (`0.00251` vs `0.00828`), `action_mean` and `action_std` are stored inside `state_dict`. `forward()` predicts normalized `delta_w_norm` during training, while `predict_delta()` automatically denormalizes back to physical units during inference.
5. Strict modality isolation and backward compatibility:
   - `no_tactile` instantiates no CNN and ignores tactile tensors completely (verified by unit tests checking identical output under zero vs high-amplitude noise tactile inputs).
   - `force_gru`, `res_force_gru`, and `res_multimodal_gru` register `force_mean` / `force_std` buffers only when force is used (fit strictly on the training split), keeping older non-force checkpoints loadable with `strict=True`. Force-only runs set `load_tactile = False` to skip image I/O.
6. Decoupled history switch (`current_state_only` / `--current-state-only`):
   When enabled, past `H-1` gripper positions are masked out (keeping only current `w(t)`) while preserving the full `H`-frame tactile image or force history for the GRU. This removes the velocity-extrapolation shortcut that causes closed-loop causal confusion. Unit tests verify zero leakage from past gripper positions, live sensitivity to past tactile frames, and full backward compatibility with checkpoints saved before this field existed.

## 3. Verification

All 78 unit tests in `tests/test_grasp_policy.py` and the rest of the core test suite pass with zero warnings, covering output shapes for all seven architectures, full-parameter gradient flow, `no_tactile` / `force_gru` image isolation, `current_state_only` zero-leakage guarantees, checkpoint backward compatibility, arbitrary image resolutions, and buffer persistence.
