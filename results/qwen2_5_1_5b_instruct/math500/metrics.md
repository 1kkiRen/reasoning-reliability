| Model                      | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | math500 | f1            | 500 | Perplexity                 | 0.2100   | 0.3601      | 0.5383 | 0.3183 | 0.3565 | -0.0052  |
| Qwen/Qwen2.5-1.5B-Instruct | math500 | f1            | 500 | MaximumSequenceProbability | 0.2100   | 0.3601      | 0.6716 | 0.4025 | 0.4894 | 0.3635   |
| Qwen/Qwen2.5-1.5B-Instruct | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.2100   | 0.3601      | 0.6451 | 0.4040 | 0.4694 | 0.3081   |
| Qwen/Qwen2.5-1.5B-Instruct | math500 | f1            | 500 | PTrue(final_answer)        | 0.2100   | 0.3601      | 0.4839 | 0.2931 | 0.3458 | -0.0349  |
