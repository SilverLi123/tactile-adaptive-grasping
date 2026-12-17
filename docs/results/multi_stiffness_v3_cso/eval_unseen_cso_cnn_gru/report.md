# Evaluation Report: `unseen_blocks` (split=`all`)

## Overall Metrics

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.001603` | `0.003757` | **`0.006353`** | **0.0%** | 1790/3106 |
| no_tactile | `no_tactile` | 0.1256 | `0.001012` | `0.002441` | **`0.003824`** | **97.0%** | 1790/3106 |
| cso_force_gru | `force_gru` | 0.2414 | `0.001749` | `0.004301` | **`0.006925`** | **81.4%** | 1790/3106 |
| cnn_gru | `cnn_gru` | 0.1735 | `0.001480` | `0.003232` | **`0.004871`** | **86.3%** | 1790/3106 |
| res_cnn_gru | `res_cnn_gru` | 0.0966 | `0.000854` | `0.002047` | **`0.003177`** | **97.4%** | 1790/3106 |
| cso_cnn_gru | `cnn_gru` | 0.1802 | `0.001373` | `0.003312` | **`0.005253`** | **90.1%** | 1790/3106 |

## Contact-Onset Braking Window (`contact_start ± 10` frames)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.004016` | **`0.008620`** | **`0.000006`** | **0.6%** | 0.0% | 651 |
| no_tactile | `no_tactile` | `0.002696` | **`0.006205`** | **`0.001271`** | **28.4%** | 98.4% | 651 |
| cso_force_gru | `force_gru` | `0.005058` | **`0.012226`** | **`0.003957`** | **40.2%** | 98.4% | 651 |
| cnn_gru | `cnn_gru` | `0.003698` | **`0.007818`** | **`0.001811`** | **19.9%** | 93.0% | 651 |
| res_cnn_gru | `res_cnn_gru` | `0.002263` | **`0.005398`** | **`0.000982`** | **10.0%** | 98.3% | 651 |
| cso_cnn_gru | `cnn_gru` | `0.003706` | **`0.008709`** | **`0.002258`** | **44.9%** | 97.9% | 651 |
