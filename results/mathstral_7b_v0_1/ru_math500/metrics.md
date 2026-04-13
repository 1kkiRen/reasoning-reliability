| Model                       | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| --------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| mistralai/Mathstral-7B-v0.1 | ru_math500 | f1            | 500 | Perplexity                 | 0.4000   | 0.5850      | 0.4530 | 0.1641 | 0.5134 | -0.2295  |
| mistralai/Mathstral-7B-v0.1 | ru_math500 | f1            | 500 | MaximumSequenceProbability | 0.4000   | 0.5850      | 0.7126 | 0.1523 | 0.7172 | 0.4339   |
| mistralai/Mathstral-7B-v0.1 | ru_math500 | f1            | 500 | AttentionScore (layer=0)   | 0.4000   | 0.5850      | 0.7192 | 0.2048 | 0.7132 | 0.4209   |
| mistralai/Mathstral-7B-v0.1 | ru_math500 | f1            | 500 | PTrue(final_answer)        | 0.4000   | 0.5850      | 0.5187 | 0.1457 | 0.6144 | 0.0994   |
