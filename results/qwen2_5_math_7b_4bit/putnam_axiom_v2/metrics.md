| Model                         | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.2241   | 0.4300      | 0.6207 | 0.5382 | 0.5017 | 0.2113   |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.2241   | 0.4300      | 0.6374 | 0.5443 | 0.5214 | 0.2689   |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.2241   | 0.4300      | 0.6127 | 0.2122 | 0.4989 | 0.2030   |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.2241   | 0.4300      | 0.5649 | 0.1447 | 0.4486 | 0.0559   |
