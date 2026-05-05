| Model                         | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.2050   | 0.4127      | 0.6052 | 0.5286 | 0.4919 | 0.2305   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.2050   | 0.4127      | 0.6354 | 0.5342 | 0.4998 | 0.2536   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.2050   | 0.4127      | 0.6154 | 0.2104 | 0.4851 | 0.2106   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.2050   | 0.4127      | 0.6325 | 0.2221 | 0.4765 | 0.1857   |
