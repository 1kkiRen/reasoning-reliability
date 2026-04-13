| Model                           | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | Perplexity                 | 0.2160   | 0.3650      | 0.5249 | 0.2611 | 0.3553 | -0.0260  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | MaximumSequenceProbability | 0.2160   | 0.3650      | 0.6539 | 0.3740 | 0.4692 | 0.2911   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.2160   | 0.3650      | 0.6488 | 0.3744 | 0.4539 | 0.2483   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | PTrue(final_answer)        | 0.2160   | 0.3650      | 0.4590 | 0.2513 | 0.3393 | -0.0704  |
