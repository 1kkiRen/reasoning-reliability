| Model                           | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.1245   | 0.3393      | 0.5546 | 0.1786 | 0.3464 | 0.0252   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.1245   | 0.3393      | 0.5869 | 0.3672 | 0.3878 | 0.1479   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.1245   | 0.3393      | 0.5522 | 0.4244 | 0.3500 | 0.0360   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.1245   | 0.3393      | 0.3962 | 0.2724 | 0.2566 | -0.2408  |
