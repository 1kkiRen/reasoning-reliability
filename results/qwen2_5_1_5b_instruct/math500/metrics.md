| Model                      | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | math500 | bertscore     | 500 | Perplexity                 | 0.2080   | 0.8239      | 0.3865 | 0.2627 | 0.7476 | -0.5025  |
| Qwen/Qwen2.5-1.5B-Instruct | math500 | bertscore     | 500 | MaximumSequenceProbability | 0.2080   | 0.8239      | 0.6673 | 0.1309 | 0.8846 | 0.3988   |
| Qwen/Qwen2.5-1.5B-Instruct | math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.2080   | 0.8239      | 0.6975 | 0.0916 | 0.8819 | 0.3814   |
| Qwen/Qwen2.5-1.5B-Instruct | math500 | bertscore     | 500 | PTrue                      | 0.2080   | 0.8239      | 0.8495 | 0.2721 | 0.9278 | 0.6834   |
