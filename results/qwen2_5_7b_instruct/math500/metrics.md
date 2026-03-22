| Model                    | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------ | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-7B-Instruct | math500 | accuracy      | 500 | Perplexity                 | 0.3540   | 0.3540      | 0.5567 | 0.3780 | 0.3561 | 0.0090   |
| Qwen/Qwen2.5-7B-Instruct | math500 | accuracy      | 500 | MaximumSequenceProbability | 0.3540   | 0.3540      | 0.7407 | 0.3370 | 0.5228 | 0.4617   |
| Qwen/Qwen2.5-7B-Instruct | math500 | accuracy      | 500 | AttentionScore (layer=0)   | 0.3540   | 0.3540      | 0.7553 | 0.4437 | 0.5263 | 0.4711   |
| Qwen/Qwen2.5-7B-Instruct | math500 | accuracy      | 500 | p_true                     | 0.3540   | 0.3540      | N/A    | N/A    | N/A    | N/A      |
