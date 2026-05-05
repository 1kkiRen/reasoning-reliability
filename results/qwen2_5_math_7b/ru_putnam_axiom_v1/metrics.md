| Model                         | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.1992   | 0.4139      | 0.6041 | 0.5324 | 0.4756 | 0.1801   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.1992   | 0.4139      | 0.6271 | 0.5421 | 0.5093 | 0.2780   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.1992   | 0.4139      | 0.6162 | 0.2502 | 0.4841 | 0.2047   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.1992   | 0.4139      | 0.6080 | 0.1483 | 0.4795 | 0.1914   |
