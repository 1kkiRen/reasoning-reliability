| Model                           | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.1360   | 0.3290      | 0.4833 | 0.2692 | 0.2807 | -0.1397  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.1360   | 0.3290      | 0.5972 | 0.3233 | 0.3752 | 0.1381   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.1360   | 0.3290      | 0.5920 | 0.3804 | 0.3794 | 0.1503   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.1360   | 0.3290      | 0.5516 | 0.2622 | 0.3557 | 0.0806   |
