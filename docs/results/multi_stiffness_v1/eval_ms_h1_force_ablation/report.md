# Evaluation Report: `multi_stiffness` (split=`val`)

## Overall Metrics

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.001290` | `0.003068` | **`0.008883`** | **0.0%** | 2151/6488 |
| h1_no_tactile | `no_tactile` | 0.1573 | `0.001451` | `0.003292` | **`0.007573`** | **63.7%** | 2151/6488 |
| h1_force_gru | `force_gru` | 0.1458 | `0.001259` | `0.002836` | **`0.007063`** | **68.8%** | 2151/6488 |

## Contact-Onset Braking Window (`contact_start ± 10` frames)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.004755` | **`0.010708`** | **`0.000102`** | **4.2%** | 0.0% | 903 |
| h1_no_tactile | `no_tactile` | `0.004015` | **`0.008530`** | **`0.000308`** | **12.3%** | 96.6% | 903 |
| h1_force_gru | `force_gru` | `0.003971` | **`0.008348`** | **`0.000866`** | **15.9%** | 82.3% | 903 |

## Per-Task Breakdown

### `xtac-umi-g1-parts-sorting`

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.000554` | `0.001335` | **`0.005230`** | **0.0%** | 636/2723 |
| h1_no_tactile | `no_tactile` | 0.0559 | `0.000775` | `0.001797` | **`0.004795`** | **67.7%** | 636/2723 |
| h1_force_gru | `force_gru` | 0.0534 | `0.000745` | `0.001661` | **`0.004242`** | **64.2%** | 636/2723 |

#### `xtac-umi-g1-parts-sorting` — Contact-Onset Braking Window (`±10f`)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.002621` | **`0.005944`** | **`0.000025`** | **0.0%** | 0.0% | 315 |
| h1_no_tactile | `no_tactile` | `0.002344` | **`0.005236`** | **`0.000194`** | **11.5%** | 99.6% | 315 |
| h1_force_gru | `force_gru` | `0.002527` | **`0.005283`** | **`0.001321`** | **18.8%** | 82.8% | 315 |

### `xtac-umi-g1-pick-one-bread-item-of-each-type`

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.003173` | `0.007533` | **`0.017454`** | **0.0%** | 733/1728 |
| h1_no_tactile | `no_tactile` | 0.4323 | `0.003050` | `0.006833` | **`0.014065`** | **63.7%** | 733/1728 |
| h1_force_gru | `force_gru` | 0.3848 | `0.002571` | `0.005837` | **`0.012693`** | **71.6%** | 733/1728 |

#### `xtac-umi-g1-pick-one-bread-item-of-each-type` — Contact-Onset Braking Window (`±10f`)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.009398` | **`0.020886`** | **`0.000205`** | **10.4%** | 0.0% | 294 |
| h1_no_tactile | `no_tactile` | `0.007838` | **`0.016128`** | **`0.000511`** | **18.2%** | 94.2% | 294 |
| h1_force_gru | `force_gru` | `0.006773` | **`0.013868`** | **`0.000468`** | **14.3%** | 79.9% | 294 |

### `xtac-umi-g1-place-egg-into-tray`

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.000677` | `0.001595` | **`0.003820`** | **0.0%** | 782/2037 |
| h1_no_tactile | `no_tactile` | 0.0597 | `0.000998` | `0.002284` | **`0.003748`** | **60.4%** | 782/2037 |
| h1_force_gru | `force_gru` | 0.0665 | `0.000833` | `0.001861` | **`0.004081`** | **69.8%** | 782/2037 |

#### `xtac-umi-g1-place-egg-into-tray` — Contact-Onset Braking Window (`±10f`)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.002399` | **`0.005635`** | **`0.000082`** | **2.6%** | 0.0% | 294 |
| h1_no_tactile | `no_tactile` | `0.001983` | **`0.004461`** | **`0.000228`** | **7.1%** | 96.4% | 294 |
| h1_force_gru | `force_gru` | `0.002716` | **`0.006111`** | **`0.000778`** | **14.3%** | 84.2% | 294 |
