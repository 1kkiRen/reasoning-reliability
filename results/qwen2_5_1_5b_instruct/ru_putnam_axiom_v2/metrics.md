| Model                      | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.0479   | 0.1326      | 0.3364 | 0.5785 | 0.0628 | -0.2787  |
| Qwen/Qwen2.5-1.5B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.0479   | 0.1326      | 0.4689 | 0.7658 | 0.1363 | 0.0127   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.0479   | 0.1326      | 0.6677 | 0.4987 | 0.1801 | 0.1863   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.0479   | 0.1326      | 0.6095 | 0.3057 | 0.1829 | 0.1976   |
