| Model                           | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | accuracy      | 500 | Perplexity                 | 0.1980   | 0.1980      | 0.5011 | 0.3899 | 0.1789 | -0.0581  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | accuracy      | 500 | MaximumSequenceProbability | 0.1980   | 0.1980      | 0.6561 | 0.5159 | 0.2743 | 0.2395   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | accuracy      | 500 | AttentionScore (layer=0)   | 0.1980   | 0.1980      | 0.6794 | 0.6022 | 0.2884 | 0.2836   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | accuracy      | 500 | p_true                     | 0.1980   | 0.1980      | N/A    | N/A    | N/A    | N/A      |
