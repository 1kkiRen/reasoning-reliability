| Model                       | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| --------------------------- | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| mistralai/Mathstral-7B-v0.1 | ru_putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.0536   | 0.2613      | 0.4882 | 0.3571 | 0.2279 | -0.1136  |
| mistralai/Mathstral-7B-v0.1 | ru_putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.0536   | 0.2613      | 0.5591 | 0.4444 | 0.2831 | 0.0781   |
| mistralai/Mathstral-7B-v0.1 | ru_putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.0536   | 0.2613      | 0.5721 | 0.5318 | 0.2949 | 0.1189   |
| mistralai/Mathstral-7B-v0.1 | ru_putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.0536   | 0.2613      | 0.5494 | 0.3205 | 0.2671 | 0.0222   |
