| Model                       | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| --------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| mistralai/Mathstral-7B-v0.1 | math500 | bertscore     | 500 | Perplexity                 | 0.4260   | 0.9283      | 0.0014 | 0.4107 | 0.8454 | -1.3047  |
| mistralai/Mathstral-7B-v0.1 | math500 | bertscore     | 500 | MaximumSequenceProbability | 0.4260   | 0.9283      | 0.7703 | 0.1499 | 0.9578 | 0.4611   |
| mistralai/Mathstral-7B-v0.1 | math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.4260   | 0.9283      | 1.0000 | 0.1325 | 0.9664 | 0.5966   |
| mistralai/Mathstral-7B-v0.1 | math500 | bertscore     | 500 | PTrue                      | 0.4260   | 0.9283      | 0.9213 | 0.4061 | 0.9535 | 0.3941   |
