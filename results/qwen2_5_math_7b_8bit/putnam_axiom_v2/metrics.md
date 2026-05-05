| Model                         | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.2203   | 0.4289      | 0.6012 | 0.5104 | 0.4998 | 0.2063   |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.2203   | 0.4289      | 0.6095 | 0.5174 | 0.5081 | 0.2304   |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.2203   | 0.4289      | 0.5881 | 0.2153 | 0.4765 | 0.1381   |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.2203   | 0.4289      | 0.5675 | 0.1706 | 0.4418 | 0.0367   |
