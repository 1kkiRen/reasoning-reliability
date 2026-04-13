| Model                           | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | Perplexity                 | 0.2160   | 0.3619      | 0.5131 | 0.2646 | 0.3493 | -0.0331  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | MaximumSequenceProbability | 0.2160   | 0.3619      | 0.6482 | 0.4178 | 0.4631 | 0.2836   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.2160   | 0.3619      | 0.6498 | 0.3924 | 0.4542 | 0.2590   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | PTrue(final_answer)        | 0.2160   | 0.3619      | 0.4519 | 0.2177 | 0.3148 | -0.1292  |
