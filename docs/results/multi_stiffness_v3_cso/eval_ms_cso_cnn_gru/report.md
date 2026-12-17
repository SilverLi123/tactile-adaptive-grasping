# Evaluation Report: `multi_stiffness` (split=`val`)

## Overall Metrics

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.001290` | `0.003068` | **`0.008883`** | **0.0%** | 2151/6488 |
| no_tactile | `no_tactile` | 0.0854 | `0.000742` | `0.001763` | **`0.004528`** | **93.6%** | 2151/6488 |
| cso_force_gru | `force_gru` | 0.1474 | `0.001231` | `0.002765` | **`0.006446`** | **77.8%** | 2151/6488 |
| cnn_gru | `cnn_gru` | 0.1061 | `0.001084` | `0.002492` | **`0.005509`** | **78.5%** | 2151/6488 |
| res_cnn_gru | `res_cnn_gru` | 0.0819 | `0.000771` | `0.001796` | **`0.004414`** | **91.3%** | 2151/6488 |
| cso_cnn_gru | `cnn_gru` | 0.1133 | `0.001005` | `0.002209` | **`0.005852`** | **84.5%** | 2151/6488 |

## Contact-Onset Braking Window (`contact_start ± 10` frames)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.004755` | **`0.010708`** | **`0.000102`** | **4.2%** | 0.0% | 903 |
| no_tactile | `no_tactile` | `0.002291` | **`0.005059`** | **`0.001235`** | **39.7%** | 96.8% | 903 |
| cso_force_gru | `force_gru` | `0.003569` | **`0.007448`** | **`0.001680`** | **27.9%** | 95.6% | 903 |
| cnn_gru | `cnn_gru` | `0.002897` | **`0.005894`** | **`0.000563`** | **24.9%** | 87.5% | 903 |
| res_cnn_gru | `res_cnn_gru` | `0.002266` | **`0.004878`** | **`0.000801`** | **29.8%** | 97.4% | 903 |
| cso_cnn_gru | `cnn_gru` | `0.003130` | **`0.006360`** | **`0.001050`** | **42.5%** | 96.4% | 903 |

## Per-Task Breakdown

### `xtac-umi-g1-parts-sorting`

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.000554` | `0.001335` | **`0.005230`** | **0.0%** | 636/2723 |
| no_tactile | `no_tactile` | 0.0358 | `0.000428` | `0.001033` | **`0.003266`** | **94.0%** | 636/2723 |
| cso_force_gru | `force_gru` | 0.0884 | `0.000847` | `0.001934` | **`0.004684`** | **75.0%** | 636/2723 |
| cnn_gru | `cnn_gru` | 0.0378 | `0.000650` | `0.001492` | **`0.003649`** | **72.6%** | 636/2723 |
| res_cnn_gru | `res_cnn_gru` | 0.0286 | `0.000447` | `0.000997` | **`0.002993`** | **88.6%** | 636/2723 |
| cso_cnn_gru | `cnn_gru` | 0.0336 | `0.000509` | `0.001072` | **`0.003466`** | **85.6%** | 636/2723 |

#### `xtac-umi-g1-parts-sorting` — Contact-Onset Braking Window (`±10f`)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.002621` | **`0.005944`** | **`0.000025`** | **0.0%** | 0.0% | 315 |
| no_tactile | `no_tactile` | `0.001824` | **`0.004044`** | **`0.000472`** | **18.8%** | 96.4% | 315 |
| cso_force_gru | `force_gru` | `0.003151` | **`0.007095`** | **`0.003061`** | **30.9%** | 97.2% | 315 |
| cnn_gru | `cnn_gru` | `0.002048` | **`0.004114`** | **`0.000778`** | **33.9%** | 84.8% | 315 |
| res_cnn_gru | `res_cnn_gru` | `0.001748` | **`0.003687`** | **`0.000751`** | **34.5%** | 98.8% | 315 |
| cso_cnn_gru | `cnn_gru` | `0.002014` | **`0.004160`** | **`0.001196`** | **57.0%** | 99.2% | 315 |

### `xtac-umi-g1-pick-one-bread-item-of-each-type`

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.003173` | `0.007533` | **`0.017454`** | **0.0%** | 733/1728 |
| no_tactile | `no_tactile` | 0.2259 | `0.001562` | `0.003748` | **`0.008121`** | **95.9%** | 733/1728 |
| cso_force_gru | `force_gru` | 0.3634 | `0.002497` | `0.005591` | **`0.011638`** | **83.7%** | 733/1728 |
| cnn_gru | `cnn_gru` | 0.2805 | `0.002257` | `0.005146` | **`0.009736`** | **79.5%** | 733/1728 |
| res_cnn_gru | `res_cnn_gru` | 0.2191 | `0.001572` | `0.003717` | **`0.007834`** | **92.6%** | 733/1728 |
| cso_cnn_gru | `cnn_gru` | 0.3213 | `0.002270` | `0.005033` | **`0.011019`** | **80.3%** | 733/1728 |

#### `xtac-umi-g1-pick-one-bread-item-of-each-type` — Contact-Onset Braking Window (`±10f`)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.009398` | **`0.020886`** | **`0.000205`** | **10.4%** | 0.0% | 294 |
| no_tactile | `no_tactile` | `0.003691` | **`0.007910`** | **`0.002240`** | **62.3%** | 97.8% | 294 |
| cso_force_gru | `force_gru` | `0.005741` | **`0.011330`** | **`0.001325`** | **38.3%** | 95.3% | 294 |
| cnn_gru | `cnn_gru` | `0.004713` | **`0.009260`** | **`0.000359`** | **16.2%** | 86.1% | 294 |
| res_cnn_gru | `res_cnn_gru` | `0.003637` | **`0.007582`** | **`0.001169`** | **40.9%** | 97.4% | 294 |
| cso_cnn_gru | `cnn_gru` | `0.005683` | **`0.011190`** | **`0.001429`** | **40.9%** | 93.1% | 294 |

### `xtac-umi-g1-place-egg-into-tray`

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.000677` | `0.001595` | **`0.003820`** | **0.0%** | 782/2037 |
| no_tactile | `no_tactile` | 0.0324 | `0.000465` | `0.001054` | **`0.002186`** | **91.1%** | 782/2037 |
| cso_force_gru | `force_gru` | 0.0429 | `0.000669` | `0.001479` | **`0.003012`** | **74.5%** | 782/2037 |
| cnn_gru | `cnn_gru` | 0.0494 | `0.000671` | `0.001578` | **`0.003061`** | **82.2%** | 782/2037 |
| res_cnn_gru | `res_cnn_gru` | 0.0368 | `0.000524` | `0.001234` | **`0.002364`** | **92.3%** | 782/2037 |
| cso_cnn_gru | `cnn_gru` | 0.0434 | `0.000594` | `0.001333` | **`0.002949`** | **87.6%** | 782/2037 |

#### `xtac-umi-g1-place-egg-into-tray` — Contact-Onset Braking Window (`±10f`)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.002399` | **`0.005635`** | **`0.000082`** | **2.6%** | 0.0% | 294 |
| no_tactile | `no_tactile` | `0.001391` | **`0.003295`** | **`0.001046`** | **39.6%** | 96.1% | 294 |
| cso_force_gru | `force_gru` | `0.001847` | **`0.003944`** | **`0.000557`** | **14.3%** | 94.6% | 294 |
| cnn_gru | `cnn_gru` | `0.001989` | **`0.004434`** | **`0.000536`** | **24.0%** | 91.4% | 294 |
| res_cnn_gru | `res_cnn_gru` | `0.001449` | **`0.003450`** | **`0.000488`** | **13.6%** | 96.1% | 294 |
| cso_cnn_gru | `cnn_gru` | `0.001772` | **`0.003887`** | **`0.000515`** | **28.6%** | 97.1% | 294 |
