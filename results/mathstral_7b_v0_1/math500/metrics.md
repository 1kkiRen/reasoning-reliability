| Model                       | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| --------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| mistralai/Mathstral-7B-v0.1 | math500 | accuracy      | 500 | Perplexity                 | 0.4260   | 0.4260      | 0.5483 | 0.2082 | 0.4278 | 0.0067   |
| mistralai/Mathstral-7B-v0.1 | math500 | accuracy      | 500 | MaximumSequenceProbability | 0.4260   | 0.4260      | 0.7428 | 0.4027 | 0.5990 | 0.4776   |
| mistralai/Mathstral-7B-v0.1 | math500 | accuracy      | 500 | AttentionScore (layer=0)   | 0.4260   | 0.4260      | 0.7148 | 0.4219 | 0.5695 | 0.3965   |
| mistralai/Mathstral-7B-v0.1 | math500 | accuracy      | 500 | p_true                     | 0.4260   | 0.4260      | N/A    | N/A    | N/A    | N/A      |
