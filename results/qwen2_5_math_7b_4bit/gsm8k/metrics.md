| Model                         | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | accuracy      | 1319 | Perplexity                 | 0.9014   | 0.9014      | 0.6491 | 0.0862 | 0.9308 | 0.3133   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | accuracy      | 1319 | MaximumSequenceProbability | 0.9014   | 0.9014      | 0.7411 | 0.0893 | 0.9527 | 0.5480   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | accuracy      | 1319 | AttentionScore (layer=0)   | 0.9014   | 0.9014      | 0.7045 | 0.3486 | 0.9457 | 0.4731   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | accuracy      | 1319 | p_true                     | 0.9014   | 0.9014      | N/A    | N/A    | N/A    | N/A      |
