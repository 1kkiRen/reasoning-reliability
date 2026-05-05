| Model                         | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.2088   | 0.4334      | 0.6665 | 0.4945 | 0.5494 | 0.3417   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.2088   | 0.4334      | 0.6834 | 0.5006 | 0.5612 | 0.3764   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.2088   | 0.4334      | 0.6223 | 0.1950 | 0.5144 | 0.2392   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.2088   | 0.4334      | 0.6210 | 0.1396 | 0.5057 | 0.2137   |
