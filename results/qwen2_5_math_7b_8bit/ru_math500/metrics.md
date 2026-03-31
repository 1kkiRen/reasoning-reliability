| Model                         | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | bertscore     | 500 | Perplexity                 | 0.6780   | 0.9167      | 0.8760 | 0.0173 | 0.9534 | 0.4754   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | bertscore     | 500 | MaximumSequenceProbability | 0.6780   | 0.9167      | 0.9469 | 0.0226 | 0.9658 | 0.6392   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.6780   | 0.9167      | 0.9831 | 0.1939 | 0.9677 | 0.6636   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | bertscore     | 500 | PTrue                      | 0.6780   | 0.9167      | 0.9723 | 0.3736 | 0.9557 | 0.5061   |
