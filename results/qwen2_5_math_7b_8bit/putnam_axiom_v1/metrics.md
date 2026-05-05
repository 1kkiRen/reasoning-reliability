| Model                         | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.1897   | 0.4206      | 0.6485 | 0.5136 | 0.5236 | 0.3019   |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.1897   | 0.4206      | 0.6818 | 0.5189 | 0.5559 | 0.3966   |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.1897   | 0.4206      | 0.6678 | 0.2116 | 0.5172 | 0.2831   |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.1897   | 0.4206      | 0.5957 | 0.1457 | 0.4664 | 0.1337   |
