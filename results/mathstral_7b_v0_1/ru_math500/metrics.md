| Model                       | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| --------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| mistralai/Mathstral-7B-v0.1 | ru_math500 | f1            | 500 | Perplexity                 | 0.3880   | 0.5769      | 0.4521 | 0.1559 | 0.5004 | -0.2446  |
| mistralai/Mathstral-7B-v0.1 | ru_math500 | f1            | 500 | MaximumSequenceProbability | 0.3880   | 0.5769      | 0.7004 | 0.1392 | 0.7070 | 0.4226   |
| mistralai/Mathstral-7B-v0.1 | ru_math500 | f1            | 500 | AttentionScore (layer=0)   | 0.3880   | 0.5769      | 0.7032 | 0.2257 | 0.7034 | 0.4109   |
| mistralai/Mathstral-7B-v0.1 | ru_math500 | f1            | 500 | PTrue(final_answer)        | 0.3880   | 0.5769      | 0.5083 | 0.1571 | 0.6039 | 0.0895   |
