| Model                           | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | accuracy      | 500 | Perplexity                 | 0.2160   | 0.2160      | 0.5272 | 0.4275 | 0.2124 | -0.0082  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | accuracy      | 500 | MaximumSequenceProbability | 0.2160   | 0.2160      | 0.7008 | 0.5858 | 0.3113 | 0.2904   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | accuracy      | 500 | AttentionScore (layer=0)   | 0.2160   | 0.2160      | 0.7090 | 0.5601 | 0.3125 | 0.2941   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | accuracy      | 500 | p_true                     | 0.2160   | 0.2160      | N/A    | N/A    | N/A    | N/A      |
