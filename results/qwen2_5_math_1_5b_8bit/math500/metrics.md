| Model                           | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | bertscore     | 500 | Perplexity                 | 0.2160   | 0.8498      | 0.1253 | 0.3424 | 0.7005 | -1.1315  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | bertscore     | 500 | MaximumSequenceProbability | 0.2160   | 0.8498      | 0.8237 | 0.1392 | 0.9292 | 0.6013   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.2160   | 0.8498      | 1.0000 | 0.1439 | 0.9528 | 0.7794   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | bertscore     | 500 | PTrue                      | 0.2160   | 0.8498      | 0.5707 | 0.3061 | 0.8846 | 0.2630   |
