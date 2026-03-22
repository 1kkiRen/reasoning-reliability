| Model                         | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | accuracy      | 500 | Perplexity                 | 0.6820   | 0.6820      | 0.6808 | 0.2961 | 0.7587 | 0.2976   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | accuracy      | 500 | MaximumSequenceProbability | 0.6820   | 0.6820      | 0.7603 | 0.2998 | 0.8236 | 0.5453   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | accuracy      | 500 | AttentionScore (layer=0)   | 0.6820   | 0.6820      | 0.7532 | 0.0954 | 0.8207 | 0.5343   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | accuracy      | 500 | p_true                     | 0.6820   | 0.6820      | N/A    | N/A    | N/A    | N/A      |
