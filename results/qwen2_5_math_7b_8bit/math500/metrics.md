| Model                         | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | accuracy      | 500 | Perplexity                 | 0.7140   | 0.7140      | 0.6760 | 0.2647 | 0.7863 | 0.3024   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | accuracy      | 500 | MaximumSequenceProbability | 0.7140   | 0.7140      | 0.7453 | 0.2696 | 0.8317 | 0.4911   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | accuracy      | 500 | AttentionScore (layer=0)   | 0.7140   | 0.7140      | 0.7199 | 0.0791 | 0.8259 | 0.4672   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | accuracy      | 500 | p_true                     | 0.7140   | 0.7140      | N/A    | N/A    | N/A    | N/A      |
