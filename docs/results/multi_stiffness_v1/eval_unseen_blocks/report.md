# Evaluation Report: `unseen_blocks` (split=`all`)

## Overall Metrics

| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Active / Total |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | - | `0.001603` | `0.003757` | **`0.006353`** | **0.0%** | 1790/3106 |
| no_tactile | `no_tactile` | 0.1256 | `0.001012` | `0.002441` | **`0.003824`** | **97.0%** | 1790/3106 |
| force_gru | `force_gru` | 0.1342 | `0.001155` | `0.002935` | **`0.004612`** | **84.5%** | 1790/3106 |
| res_force_gru | `res_force_gru` | 0.1451 | `0.001361` | `0.003324` | **`0.004891`** | **76.7%** | 1790/3106 |
| cnn_mlp | `cnn_mlp` | 0.1154 | `0.001171` | `0.002473` | **`0.003772`** | **90.3%** | 1790/3106 |
| cnn_gru | `cnn_gru` | 0.1735 | `0.001480` | `0.003232` | **`0.004871`** | **86.3%** | 1790/3106 |

## Contact-Onset Braking Window (`contact_start ± 10` frames)

| Model | Arch | Contact MAE (step 1) | Contact MAE (all) | Post-Contact Overclose | Overclose Rate | Contact Sign Acc | Window Samples |
|---|---|---:|---:|---:|---:|---:|---:|
| zero_baseline | `zero` | `0.004016` | **`0.008620`** | **`0.000006`** | **0.6%** | 0.0% | 651 |
| no_tactile | `no_tactile` | `0.002696` | **`0.006205`** | **`0.001271`** | **28.4%** | 98.4% | 651 |
| force_gru | `force_gru` | `0.003010` | **`0.007745`** | **`0.002680`** | **58.4%** | 98.4% | 651 |
| res_force_gru | `res_force_gru` | `0.003241` | **`0.008007`** | **`0.001399`** | **59.8%** | 98.4% | 651 |
| cnn_mlp | `cnn_mlp` | `0.003154` | **`0.006288`** | **`0.001273`** | **33.7%** | 97.1% | 651 |
| cnn_gru | `cnn_gru` | `0.003698` | **`0.007818`** | **`0.001811`** | **19.9%** | 93.0% | 651 |
