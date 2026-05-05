| Model                           | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.0594   | 0.2064      | 0.3880 | 0.4201 | 0.1181 | -0.2973  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.0594   | 0.2064      | 0.6005 | 0.4219 | 0.2380 | 0.1064   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.0594   | 0.2064      | 0.6771 | 0.4548 | 0.2720 | 0.2208   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.0594   | 0.2064      | 0.5276 | 0.3512 | 0.2168 | 0.0348   |
