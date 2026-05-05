| Model                       | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| --------------------------- | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| mistralai/Mathstral-7B-v0.1 | putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.0690   | 0.2738      | 0.4735 | 0.3470 | 0.2282 | -0.1461  |
| mistralai/Mathstral-7B-v0.1 | putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.0690   | 0.2738      | 0.5343 | 0.4339 | 0.2926 | 0.0616   |
| mistralai/Mathstral-7B-v0.1 | putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.0690   | 0.2738      | 0.5542 | 0.4700 | 0.3158 | 0.1363   |
| mistralai/Mathstral-7B-v0.1 | putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.0690   | 0.2738      | 0.6055 | 0.2383 | 0.2978 | 0.0784   |
