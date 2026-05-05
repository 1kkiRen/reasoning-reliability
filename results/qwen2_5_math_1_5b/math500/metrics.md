| Model                           | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | Perplexity                 | 0.2200   | 0.3762      | 0.5115 | 0.3393 | 0.3691 | -0.0206  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | MaximumSequenceProbability | 0.2200   | 0.3762      | 0.6546 | 0.4232 | 0.4713 | 0.2646   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.2200   | 0.3762      | 0.6374 | 0.3872 | 0.4625 | 0.2402   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | PTrue(final_answer)        | 0.2200   | 0.3762      | 0.4296 | 0.2608 | 0.3352 | -0.1150  |
