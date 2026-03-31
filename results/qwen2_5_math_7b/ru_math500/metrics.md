| Model                         | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | bertscore     | 500 | Perplexity                 | 0.6560   | 0.9118      | 0.8556 | 0.0172 | 0.9495 | 0.4692   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | bertscore     | 500 | MaximumSequenceProbability | 0.6560   | 0.9118      | 0.9325 | 0.0219 | 0.9642 | 0.6514   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.6560   | 0.9118      | 0.9626 | 0.1523 | 0.9648 | 0.6589   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | bertscore     | 500 | PTrue                      | 0.6560   | 0.9118      | 0.9412 | 0.3531 | 0.9489 | 0.4625   |
