| Model                           | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.1437   | 0.3279      | 0.4873 | 0.3862 | 0.2816 | -0.1363  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.1437   | 0.3279      | 0.5296 | 0.4791 | 0.3282 | 0.0016   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.1437   | 0.3279      | 0.5448 | 0.3496 | 0.3270 | -0.0018  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.1437   | 0.3279      | 0.5073 | 0.2994 | 0.3039 | -0.0704  |
