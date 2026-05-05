| Model                      | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.1015   | 0.2674      | 0.4430 | 0.3870 | 0.2191 | -0.1494  |
| Qwen/Qwen2.5-1.5B-Instruct | putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.1015   | 0.2674      | 0.4929 | 0.3634 | 0.2705 | 0.0103   |
| Qwen/Qwen2.5-1.5B-Instruct | putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.1015   | 0.2674      | 0.5610 | 0.5360 | 0.2826 | 0.0478   |
| Qwen/Qwen2.5-1.5B-Instruct | putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.1015   | 0.2674      | 0.5356 | 0.3341 | 0.2638 | -0.0106  |
