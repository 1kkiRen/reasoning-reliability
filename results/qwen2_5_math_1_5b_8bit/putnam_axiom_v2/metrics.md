| Model                           | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.1590   | 0.3434      | 0.4667 | 0.2642 | 0.3022 | -0.1174  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.1590   | 0.3434      | 0.6073 | 0.3618 | 0.4330 | 0.2615   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.1590   | 0.3434      | 0.6315 | 0.3688 | 0.4213 | 0.2277   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.1590   | 0.3434      | 0.5961 | 0.3152 | 0.3915 | 0.1413   |
