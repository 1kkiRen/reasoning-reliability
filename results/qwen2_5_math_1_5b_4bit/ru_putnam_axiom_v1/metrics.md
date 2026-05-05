| Model                           | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.1188   | 0.3096      | 0.4897 | 0.3985 | 0.2859 | -0.0680  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.1188   | 0.3096      | 0.5455 | 0.3339 | 0.3561 | 0.1433   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.1188   | 0.3096      | 0.5585 | 0.4578 | 0.3344 | 0.0779   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.1188   | 0.3096      | 0.4235 | 0.3038 | 0.2635 | -0.1352  |
