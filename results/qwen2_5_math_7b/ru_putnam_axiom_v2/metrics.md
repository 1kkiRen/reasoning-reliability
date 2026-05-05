| Model                         | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.2203   | 0.4149      | 0.5968 | 0.5374 | 0.4776 | 0.1822   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.2203   | 0.4149      | 0.6091 | 0.5431 | 0.4884 | 0.2134   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.2203   | 0.4149      | 0.5957 | 0.2153 | 0.4576 | 0.1246   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.2203   | 0.4149      | 0.5919 | 0.1993 | 0.4583 | 0.1266   |
