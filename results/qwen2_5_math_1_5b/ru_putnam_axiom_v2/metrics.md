| Model                           | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.1743   | 0.3680      | 0.4937 | 0.2128 | 0.3338 | -0.0977  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.1743   | 0.3680      | 0.5309 | 0.2846 | 0.3872 | 0.0568   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.1743   | 0.3680      | 0.5383 | 0.3613 | 0.3729 | 0.0153   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.1743   | 0.3680      | 0.4656 | 0.1862 | 0.3132 | -0.1572  |
