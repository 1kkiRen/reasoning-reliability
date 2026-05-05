| Model                           | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.1552   | 0.3536      | 0.4564 | 0.2353 | 0.2946 | -0.1691  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.1552   | 0.3536      | 0.5813 | 0.3428 | 0.3970 | 0.1258   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.1552   | 0.3536      | 0.5988 | 0.3305 | 0.4109 | 0.1658   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.1552   | 0.3536      | 0.6099 | 0.1739 | 0.3922 | 0.1120   |
