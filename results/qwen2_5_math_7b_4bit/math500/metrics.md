| Model                         | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | bertscore     | 500 | Perplexity                 | 0.6820   | 0.9535      | 0.9986 | 0.0114 | 0.9819 | 0.6476   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | bertscore     | 500 | MaximumSequenceProbability | 0.6820   | 0.9535      | 0.9991 | 0.0085 | 0.9862 | 0.7472   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.6820   | 0.9535      | 0.9990 | 0.2020 | 0.9856 | 0.7316   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | bertscore     | 500 | PTrue                      | 0.6820   | 0.9535      | 0.9986 | 0.3550 | 0.9831 | 0.6752   |
