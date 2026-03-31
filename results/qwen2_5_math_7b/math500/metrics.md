| Model                         | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | bertscore     | 500 | Perplexity                 | 0.6940   | 0.9481      | 0.9343 | 0.0150 | 0.9779 | 0.6064   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | bertscore     | 500 | MaximumSequenceProbability | 0.6940   | 0.9481      | 0.9560 | 0.0178 | 0.9841 | 0.7326   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.6940   | 0.9481      | 0.9808 | 0.1987 | 0.9841 | 0.7307   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | bertscore     | 500 | PTrue                      | 0.6940   | 0.9481      | 0.9982 | 0.3576 | 0.9828 | 0.7059   |
