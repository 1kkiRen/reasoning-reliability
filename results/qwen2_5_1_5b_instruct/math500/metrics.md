| Model                      | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | math500 | accuracy      | 500 | Perplexity                 | 0.2080   | 0.2080      | 0.6046 | 0.4628 | 0.2476 | 0.1233   |
| Qwen/Qwen2.5-1.5B-Instruct | math500 | accuracy      | 500 | MaximumSequenceProbability | 0.2080   | 0.2080      | 0.7994 | 0.5383 | 0.3890 | 0.5565   |
| Qwen/Qwen2.5-1.5B-Instruct | math500 | accuracy      | 500 | AttentionScore (layer=0)   | 0.2080   | 0.2080      | 0.7535 | 0.6156 | 0.3594 | 0.4656   |
| Qwen/Qwen2.5-1.5B-Instruct | math500 | accuracy      | 500 | p_true                     | 0.2080   | 0.2080      | N/A    | N/A    | N/A    | N/A      |
