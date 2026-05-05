| Model                         | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.2261   | 0.4423      | 0.6413 | 0.5050 | 0.5376 | 0.2811   |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.2261   | 0.4423      | 0.6594 | 0.5138 | 0.5656 | 0.3638   |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.2261   | 0.4423      | 0.6075 | 0.2219 | 0.5209 | 0.2317   |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.2261   | 0.4423      | 0.5657 | 0.1297 | 0.4650 | 0.0664   |
