# MuJoCo Closed-Loop Adaptive Grasping Benchmark

## Overall Summary

| Policy | Trials | Success Rate | Damage Rate | Slip Rate | Mean Peak Force (N) | Mean Lift Gain (m) |
|---|---:|---:|---:|---:|---:|---:|
| `open_loop_blind` | 30 | 0.0% | 93.3% | 6.7% | 14.46 | 0.080 |
| `force_threshold` | 30 | 100.0% | 0.0% | 0.0% | 1.26 | 0.089 |
| `h1_no_tactile` | 30 | 33.3% | 66.7% | 0.0% | 8.26 | 0.087 |
| `h1_force_gru` | 30 | 90.0% | 10.0% | 0.0% | 1.78 | 0.089 |
| `cso_force_gru` | 30 | 90.0% | 10.0% | 0.0% | 2.47 | 0.089 |
| `cso_res_force_gru` | 30 | 46.7% | 53.3% | 0.0% | 4.78 | 0.089 |

## Object: `rigid_block`

| Policy | Success Rate | Damage Rate | Slip Rate | Mean Peak Force (N) |
|---|---:|---:|---:|---:|
| `open_loop_blind` | 0.0% | 80.0% | 20.0% | 13.79 |
| `force_threshold` | 100.0% | 0.0% | 0.0% | 1.44 |
| `h1_no_tactile` | 50.0% | 50.0% | 0.0% | 10.29 |
| `h1_force_gru` | 100.0% | 0.0% | 0.0% | 2.00 |
| `cso_force_gru` | 100.0% | 0.0% | 0.0% | 3.16 |
| `cso_res_force_gru` | 100.0% | 0.0% | 0.0% | 5.75 |

## Object: `fragile_egg`

| Policy | Success Rate | Damage Rate | Slip Rate | Mean Peak Force (N) |
|---|---:|---:|---:|---:|
| `open_loop_blind` | 0.0% | 100.0% | 0.0% | 14.35 |
| `force_threshold` | 100.0% | 0.0% | 0.0% | 1.16 |
| `h1_no_tactile` | 30.0% | 70.0% | 0.0% | 7.51 |
| `h1_force_gru` | 100.0% | 0.0% | 0.0% | 1.51 |
| `cso_force_gru` | 100.0% | 0.0% | 0.0% | 2.04 |
| `cso_res_force_gru` | 40.0% | 60.0% | 0.0% | 3.81 |

## Object: `soft_bread`

| Policy | Success Rate | Damage Rate | Slip Rate | Mean Peak Force (N) |
|---|---:|---:|---:|---:|
| `open_loop_blind` | 0.0% | 100.0% | 0.0% | 15.25 |
| `force_threshold` | 100.0% | 0.0% | 0.0% | 1.19 |
| `h1_no_tactile` | 20.0% | 80.0% | 0.0% | 6.99 |
| `h1_force_gru` | 70.0% | 30.0% | 0.0% | 1.83 |
| `cso_force_gru` | 70.0% | 30.0% | 0.0% | 2.21 |
| `cso_res_force_gru` | 0.0% | 100.0% | 0.0% | 4.79 |
