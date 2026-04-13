| Model                           | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | Perplexity                 | 0.1980   | 0.3394      | 0.5369 | 0.2314 | 0.3199 | -0.0523  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | MaximumSequenceProbability | 0.1980   | 0.3394      | 0.6265 | 0.3497 | 0.4260 | 0.2446   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.1980   | 0.3394      | 0.6108 | 0.4346 | 0.4240 | 0.2391   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | PTrue(final_answer)        | 0.1980   | 0.3394      | 0.5092 | 0.2609 | 0.3365 | -0.0059  |
