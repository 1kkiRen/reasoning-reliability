| Model                           | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.0287   | 0.0856      | 0.2342 | 0.8732 | 0.0257 | -0.3057  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.0287   | 0.0856      | 0.5388 | 0.8111 | 0.0713 | -0.0744  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.0287   | 0.0856      | 0.8359 | 0.4199 | 0.1761 | 0.4564   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.0287   | 0.0856      | 0.7298 | 0.3710 | 0.1536 | 0.3422   |
