| Model                       | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| --------------------------- | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| mistralai/Mathstral-7B-v0.1 | ru_putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.0498   | 0.2539      | 0.4491 | 0.3798 | 0.2109 | -0.1464  |
| mistralai/Mathstral-7B-v0.1 | ru_putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.0498   | 0.2539      | 0.5246 | 0.4705 | 0.2501 | -0.0117  |
| mistralai/Mathstral-7B-v0.1 | ru_putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.0498   | 0.2539      | 0.5789 | 0.5360 | 0.2775 | 0.0822   |
| mistralai/Mathstral-7B-v0.1 | ru_putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.0498   | 0.2539      | 0.6397 | 0.3107 | 0.2885 | 0.1203   |
