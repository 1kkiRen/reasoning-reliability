| Model                       | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| --------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| mistralai/Mathstral-7B-v0.1 | ru_math500 | bertscore     | 500 | Perplexity                 | 0.4000   | 0.8356      | 0.1578 | 0.3655 | 0.7112 | -0.9249  |
| mistralai/Mathstral-7B-v0.1 | ru_math500 | bertscore     | 500 | MaximumSequenceProbability | 0.4000   | 0.8356      | 0.7285 | 0.1730 | 0.8869 | 0.3843   |
| mistralai/Mathstral-7B-v0.1 | ru_math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.4000   | 0.8356      | 0.9192 | 0.1278 | 0.9049 | 0.5182   |
| mistralai/Mathstral-7B-v0.1 | ru_math500 | bertscore     | 500 | PTrue                      | 0.4000   | 0.8356      | 0.9247 | 0.4027 | 0.8936 | 0.4342   |
