| Model                      | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.0383   | 0.1145      | 0.3632 | 0.5978 | 0.0579 | -0.2439  |
| Qwen/Qwen2.5-1.5B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.0383   | 0.1145      | 0.6262 | 0.7629 | 0.1480 | 0.1432   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.0383   | 0.1145      | 0.7303 | 0.5679 | 0.1710 | 0.2420   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.0383   | 0.1145      | 0.6587 | 0.3910 | 0.1526 | 0.1630   |
