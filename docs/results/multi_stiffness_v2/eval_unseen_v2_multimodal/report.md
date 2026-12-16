# Evaluation Report: `unseen_blocks` (split=`all`)

## Overall Metrics

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.001603` | `0.003757` | **`0.006353`** | **0.0%** | 1790/3106 |
| no_tactile | `no_tactile` | 0.1256 | `0.001012` | `0.002441` | **`0.003824`** | **97.0%** | 1790/3106 |
| cnn_gru | `cnn_gru` | 0.1735 | `0.001480` | `0.003233` | **`0.004871`** | **86.3%** | 1790/3106 |
| res_cnn_gru | `res_cnn_gru` | 0.0966 | `0.000854` | `0.002047` | **`0.003177`** | **97.4%** | 1790/3106 |
| res_multimodal_gru | `res_multimodal_gru` | 0.1080 | `0.001015` | `0.002434` | **`0.003899`** | **85.9%** | 1790/3106 |

## Contact-Onset Braking Window (`contact_start ± 10` frames)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.004016` | **`0.008620`** | **`0.000006`** | **0.6%** | 0.0% | 651 |
| no_tactile | `no_tactile` | `0.002696` | **`0.006205`** | **`0.001271`** | **28.4%** | 98.4% | 651 |
| cnn_gru | `cnn_gru` | `0.003698` | **`0.007818`** | **`0.001811`** | **19.9%** | 93.0% | 651 |
| res_cnn_gru | `res_cnn_gru` | `0.002263` | **`0.005399`** | **`0.000982`** | **10.0%** | 98.3% | 651 |
| res_multimodal_gru | `res_multimodal_gru` | `0.002474` | **`0.005771`** | **`0.001130`** | **33.1%** | 98.3% | 651 |
