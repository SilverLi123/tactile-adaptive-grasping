# Evaluation Report: `multi_stiffness` (split=`val`)

## Overall Metrics

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.001290` | `0.003068` | **`0.008883`** | **0.0%** | 2151/6488 |
| no_tactile | `no_tactile` | 0.0854 | `0.000742` | `0.001763` | **`0.004528`** | **93.6%** | 2151/6488 |
| force_gru | `force_gru` | 0.0921 | `0.000907` | `0.002170` | **`0.004887`** | **84.4%** | 2151/6488 |
| res_force_gru | `res_force_gru` | 0.0897 | `0.000944` | `0.002165` | **`0.004701`** | **84.1%** | 2151/6488 |
| cnn_mlp | `cnn_mlp` | 0.1104 | `0.001031` | `0.002314` | **`0.005733`** | **82.9%** | 2151/6488 |
| cnn_gru | `cnn_gru` | 0.1061 | `0.001084` | `0.002492` | **`0.005509`** | **78.5%** | 2151/6488 |

## Contact-Onset Braking Window (`contact_start ± 10` frames)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.004755` | **`0.010708`** | **`0.000102`** | **4.2%** | 0.0% | 903 |
| no_tactile | `no_tactile` | `0.002291` | **`0.005059`** | **`0.001235`** | **39.7%** | 96.8% | 903 |
| force_gru | `force_gru` | `0.002549` | **`0.005758`** | **`0.001724`** | **38.7%** | 94.6% | 903 |
| res_force_gru | `res_force_gru` | `0.002441` | **`0.005370`** | **`0.001384`** | **43.3%** | 97.9% | 903 |
| cnn_mlp | `cnn_mlp` | `0.003034` | **`0.006334`** | **`0.001432`** | **44.4%** | 92.7% | 903 |
| cnn_gru | `cnn_gru` | `0.002897` | **`0.005894`** | **`0.000563`** | **24.9%** | 87.5% | 903 |

## Per-Task Breakdown

### `xtac-umi-g1-parts-sorting`

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.000554` | `0.001335` | **`0.005230`** | **0.0%** | 636/2723 |
| no_tactile | `no_tactile` | 0.0358 | `0.000428` | `0.001033` | **`0.003266`** | **94.0%** | 636/2723 |
| force_gru | `force_gru` | 0.0491 | `0.000646` | `0.001521` | **`0.003901`** | **79.6%** | 636/2723 |
| res_force_gru | `res_force_gru` | 0.0447 | `0.000697` | `0.001566` | **`0.003582`** | **84.8%** | 636/2723 |
| cnn_mlp | `cnn_mlp` | 0.0453 | `0.000658` | `0.001474` | **`0.004080`** | **77.4%** | 636/2723 |
| cnn_gru | `cnn_gru` | 0.0378 | `0.000650` | `0.001492` | **`0.003649`** | **72.6%** | 636/2723 |

#### `xtac-umi-g1-parts-sorting` — Contact-Onset Braking Window (`±10f`)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.002621` | **`0.005944`** | **`0.000025`** | **0.0%** | 0.0% | 315 |
| no_tactile | `no_tactile` | `0.001824` | **`0.004044`** | **`0.000472`** | **18.8%** | 96.4% | 315 |
| force_gru | `force_gru` | `0.002370` | **`0.005326`** | **`0.002265`** | **48.5%** | 96.4% | 315 |
| res_force_gru | `res_force_gru` | `0.002165` | **`0.004854`** | **`0.001467`** | **51.5%** | 100.0% | 315 |
| cnn_mlp | `cnn_mlp` | `0.002557` | **`0.005396`** | **`0.002144`** | **60.6%** | 94.0% | 315 |
| cnn_gru | `cnn_gru` | `0.002048` | **`0.004114`** | **`0.000778`** | **33.9%** | 84.8% | 315 |

### `xtac-umi-g1-pick-one-bread-item-of-each-type`

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.003173` | `0.007533` | **`0.017454`** | **0.0%** | 733/1728 |
| no_tactile | `no_tactile` | 0.2259 | `0.001562` | `0.003748` | **`0.008121`** | **95.9%** | 733/1728 |
| force_gru | `force_gru` | 0.2317 | `0.001747` | `0.004318` | **`0.008510`** | **84.2%** | 733/1728 |
| res_force_gru | `res_force_gru` | 0.2277 | `0.001658` | `0.003962` | **`0.008167`** | **91.3%** | 733/1728 |
| cnn_mlp | `cnn_mlp` | 0.2826 | `0.002081` | `0.004591` | **`0.009949`** | **86.9%** | 733/1728 |
| cnn_gru | `cnn_gru` | 0.2805 | `0.002257` | `0.005146` | **`0.009736`** | **79.5%** | 733/1728 |

#### `xtac-umi-g1-pick-one-bread-item-of-each-type` — Contact-Onset Braking Window (`±10f`)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.009398` | **`0.020886`** | **`0.000205`** | **10.4%** | 0.0% | 294 |
| no_tactile | `no_tactile` | `0.003691` | **`0.007910`** | **`0.002240`** | **62.3%** | 97.8% | 294 |
| force_gru | `force_gru` | `0.003914` | **`0.008774`** | **`0.002322`** | **40.9%** | 91.2% | 294 |
| res_force_gru | `res_force_gru` | `0.003837` | **`0.008325`** | **`0.001669`** | **40.9%** | 96.7% | 294 |
| cnn_mlp | `cnn_mlp` | `0.004879` | **`0.009735`** | **`0.001507`** | **41.6%** | 89.4% | 294 |
| cnn_gru | `cnn_gru` | `0.004713` | **`0.009260`** | **`0.000359`** | **16.2%** | 86.1% | 294 |

### `xtac-umi-g1-place-egg-into-tray`

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.000677` | `0.001595` | **`0.003820`** | **0.0%** | 782/2037 |
| no_tactile | `no_tactile` | 0.0324 | `0.000465` | `0.001054` | **`0.002186`** | **91.1%** | 782/2037 |
| force_gru | `force_gru` | 0.0313 | `0.000542` | `0.001215` | **`0.002293`** | **88.7%** | 782/2037 |
| res_force_gru | `res_force_gru` | 0.0327 | `0.000668` | `0.001442` | **`0.002362`** | **76.8%** | 782/2037 |
| cnn_mlp | `cnn_mlp` | 0.0514 | `0.000638` | `0.001507` | **`0.003124`** | **83.5%** | 782/2037 |
| cnn_gru | `cnn_gru` | 0.0494 | `0.000671` | `0.001578` | **`0.003061`** | **82.2%** | 782/2037 |

#### `xtac-umi-g1-place-egg-into-tray` — Contact-Onset Braking Window (`±10f`)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.002399` | **`0.005635`** | **`0.000082`** | **2.6%** | 0.0% | 294 |
| no_tactile | `no_tactile` | `0.001391` | **`0.003295`** | **`0.001046`** | **39.6%** | 96.1% | 294 |
| force_gru | `force_gru` | `0.001375` | **`0.003206`** | **`0.000545`** | **26.0%** | 96.4% | 294 |
| res_force_gru | `res_force_gru` | `0.001341` | **`0.002967`** | **`0.001010`** | **37.0%** | 97.1% | 294 |
| cnn_mlp | `cnn_mlp` | `0.001699` | **`0.003940`** | **`0.000596`** | **29.9%** | 94.6% | 294 |
| cnn_gru | `cnn_gru` | `0.001989` | **`0.004434`** | **`0.000536`** | **24.0%** | 91.4% | 294 |
