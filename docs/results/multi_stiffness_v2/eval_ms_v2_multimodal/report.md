# Evaluation Report: `multi_stiffness` (split=`val`)

## Overall Metrics

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.001290` | `0.003068` | **`0.008883`** | **0.0%** | 2151/6488 |
| no_tactile | `no_tactile` | 0.0854 | `0.000742` | `0.001763` | **`0.004528`** | **93.6%** | 2151/6488 |
| cnn_gru | `cnn_gru` | 0.1061 | `0.001084` | `0.002492` | **`0.005509`** | **78.5%** | 2151/6488 |
| res_cnn_gru | `res_cnn_gru` | 0.0819 | `0.000771` | `0.001796` | **`0.004414`** | **91.3%** | 2151/6488 |
| res_multimodal_gru | `res_multimodal_gru` | 0.0840 | `0.000830` | `0.001932` | **`0.004610`** | **87.3%** | 2151/6488 |

## Contact-Onset Braking Window (`contact_start ± 10` frames)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.004755` | **`0.010708`** | **`0.000102`** | **4.2%** | 0.0% | 903 |
| no_tactile | `no_tactile` | `0.002291` | **`0.005059`** | **`0.001235`** | **39.7%** | 96.8% | 903 |
| cnn_gru | `cnn_gru` | `0.002897` | **`0.005894`** | **`0.000563`** | **24.9%** | 87.5% | 903 |
| res_cnn_gru | `res_cnn_gru` | `0.002266` | **`0.004878`** | **`0.000801`** | **29.8%** | 97.4% | 903 |
| res_multimodal_gru | `res_multimodal_gru` | `0.002409` | **`0.005242`** | **`0.000957`** | **30.0%** | 95.3% | 903 |

## Per-Task Breakdown

### `xtac-umi-g1-parts-sorting`

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.000554` | `0.001335` | **`0.005230`** | **0.0%** | 636/2723 |
| no_tactile | `no_tactile` | 0.0358 | `0.000428` | `0.001033` | **`0.003266`** | **94.0%** | 636/2723 |
| cnn_gru | `cnn_gru` | 0.0378 | `0.000650` | `0.001492` | **`0.003649`** | **72.6%** | 636/2723 |
| res_cnn_gru | `res_cnn_gru` | 0.0286 | `0.000447` | `0.000997` | **`0.002993`** | **88.6%** | 636/2723 |
| res_multimodal_gru | `res_multimodal_gru` | 0.0331 | `0.000519` | `0.001152` | **`0.003382`** | **86.2%** | 636/2723 |

#### `xtac-umi-g1-parts-sorting` — Contact-Onset Braking Window (`±10f`)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.002621` | **`0.005944`** | **`0.000025`** | **0.0%** | 0.0% | 315 |
| no_tactile | `no_tactile` | `0.001824` | **`0.004044`** | **`0.000472`** | **18.8%** | 96.4% | 315 |
| cnn_gru | `cnn_gru` | `0.002048` | **`0.004114`** | **`0.000778`** | **33.9%** | 84.8% | 315 |
| res_cnn_gru | `res_cnn_gru` | `0.001748` | **`0.003687`** | **`0.000751`** | **34.5%** | 98.8% | 315 |
| res_multimodal_gru | `res_multimodal_gru` | `0.001970` | **`0.004191`** | **`0.001200`** | **32.7%** | 98.4% | 315 |

### `xtac-umi-g1-pick-one-bread-item-of-each-type`

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.003173` | `0.007533` | **`0.017454`** | **0.0%** | 733/1728 |
| no_tactile | `no_tactile` | 0.2259 | `0.001562` | `0.003748` | **`0.008121`** | **95.9%** | 733/1728 |
| cnn_gru | `cnn_gru` | 0.2805 | `0.002257` | `0.005146` | **`0.009736`** | **79.5%** | 733/1728 |
| res_cnn_gru | `res_cnn_gru` | 0.2191 | `0.001572` | `0.003717` | **`0.007834`** | **92.6%** | 733/1728 |
| res_multimodal_gru | `res_multimodal_gru` | 0.2266 | `0.001708` | `0.004103` | **`0.008198`** | **86.5%** | 733/1728 |

#### `xtac-umi-g1-pick-one-bread-item-of-each-type` — Contact-Onset Braking Window (`±10f`)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.009398` | **`0.020886`** | **`0.000205`** | **10.4%** | 0.0% | 294 |
| no_tactile | `no_tactile` | `0.003691` | **`0.007910`** | **`0.002240`** | **62.3%** | 97.8% | 294 |
| cnn_gru | `cnn_gru` | `0.004713` | **`0.009259`** | **`0.000359`** | **16.2%** | 86.1% | 294 |
| res_cnn_gru | `res_cnn_gru` | `0.003637` | **`0.007582`** | **`0.001169`** | **40.9%** | 97.4% | 294 |
| res_multimodal_gru | `res_multimodal_gru` | `0.003941` | **`0.008601`** | **`0.001070`** | **31.8%** | 91.6% | 294 |

### `xtac-umi-g1-place-egg-into-tray`

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.000677` | `0.001595` | **`0.003820`** | **0.0%** | 782/2037 |
| no_tactile | `no_tactile` | 0.0324 | `0.000465` | `0.001054` | **`0.002186`** | **91.1%** | 782/2037 |
| cnn_gru | `cnn_gru` | 0.0494 | `0.000671` | `0.001578` | **`0.003061`** | **82.2%** | 782/2037 |
| res_cnn_gru | `res_cnn_gru` | 0.0368 | `0.000524` | `0.001234` | **`0.002364`** | **92.3%** | 782/2037 |
| res_multimodal_gru | `res_multimodal_gru` | 0.0311 | `0.000501` | `0.001132` | **`0.002245`** | **88.9%** | 782/2037 |

#### `xtac-umi-g1-place-egg-into-tray` — Contact-Onset Braking Window (`±10f`)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.002399` | **`0.005635`** | **`0.000082`** | **2.6%** | 0.0% | 294 |
| no_tactile | `no_tactile` | `0.001391` | **`0.003295`** | **`0.001046`** | **39.6%** | 96.1% | 294 |
| cnn_gru | `cnn_gru` | `0.001989` | **`0.004434`** | **`0.000536`** | **24.0%** | 91.4% | 294 |
| res_cnn_gru | `res_cnn_gru` | `0.001449` | **`0.003450`** | **`0.000488`** | **13.6%** | 96.1% | 294 |
| res_multimodal_gru | `res_multimodal_gru` | `0.001347` | **`0.003008`** | **`0.000584`** | **25.3%** | 96.1% | 294 |
