| Model                    | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------ | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-7B-Instruct | gsm8k   | accuracy      | 1319 | Perplexity                 | 0.2775   | 0.2775      | 0.6072 | 0.4142 | 0.3315 | 0.1515   |
| Qwen/Qwen2.5-7B-Instruct | gsm8k   | accuracy      | 1319 | MaximumSequenceProbability | 0.2775   | 0.2775      | 0.7179 | 0.5200 | 0.4147 | 0.3857   |
| Qwen/Qwen2.5-7B-Instruct | gsm8k   | accuracy      | 1319 | AttentionScore (layer=0)   | 0.2775   | 0.2775      | 0.6967 | 0.3915 | 0.3999 | 0.3441   |
| Qwen/Qwen2.5-7B-Instruct | gsm8k   | accuracy      | 1319 | p_true                     | 0.2775   | 0.2775      | N/A    | N/A    | N/A    | N/A      |
