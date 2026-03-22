| Model                         | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | accuracy      | 500 | Perplexity                 | 0.6940   | 0.6940      | 0.6828 | 0.2857 | 0.7752 | 0.3243   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | accuracy      | 500 | MaximumSequenceProbability | 0.6940   | 0.6940      | 0.7343 | 0.2886 | 0.8228 | 0.5112   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | accuracy      | 500 | AttentionScore (layer=0)   | 0.6940   | 0.6940      | 0.7109 | 0.0965 | 0.8047 | 0.4402   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | accuracy      | 500 | p_true                     | 0.6940   | 0.6940      | N/A    | N/A    | N/A    | N/A      |
