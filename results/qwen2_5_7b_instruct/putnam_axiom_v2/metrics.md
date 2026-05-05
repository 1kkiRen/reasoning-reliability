| Model                    | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------ | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-7B-Instruct | putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.1284   | 0.3253      | 0.4187 | 0.3308 | 0.2418 | -0.2453  |
| Qwen/Qwen2.5-7B-Instruct | putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.1284   | 0.3253      | 0.4731 | 0.2525 | 0.2875 | -0.1105  |
| Qwen/Qwen2.5-7B-Instruct | putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.1284   | 0.3253      | 0.5974 | 0.3842 | 0.3680 | 0.1271   |
| Qwen/Qwen2.5-7B-Instruct | putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.1284   | 0.3253      | 0.4784 | 0.2325 | 0.3160 | -0.0265  |
