| Model                         | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.2241   | 0.4466      | 0.5545 | 0.5118 | 0.4952 | 0.1453   |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.2241   | 0.4466      | 0.5641 | 0.5186 | 0.5117 | 0.1940   |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.2241   | 0.4466      | 0.5659 | 0.2012 | 0.4888 | 0.1263   |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.2241   | 0.4466      | 0.5921 | 0.1005 | 0.4750 | 0.0854   |
