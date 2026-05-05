| Model                    | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------ | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-7B-Instruct | putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.0977   | 0.3000      | 0.4365 | 0.3411 | 0.2334 | -0.2053  |
| Qwen/Qwen2.5-7B-Instruct | putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.0977   | 0.3000      | 0.5234 | 0.3216 | 0.2960 | -0.0123  |
| Qwen/Qwen2.5-7B-Instruct | putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.0977   | 0.3000      | 0.6070 | 0.4235 | 0.3394 | 0.1217   |
| Qwen/Qwen2.5-7B-Instruct | putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.0977   | 0.3000      | 0.4189 | 0.2388 | 0.2361 | -0.1969  |
