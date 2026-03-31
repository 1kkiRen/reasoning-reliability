| Model                | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| EleutherAI/llemma_7b | gsm8k   | bertscore     | 1319 | Perplexity                 | 0.0174   | 0.1028      | 0.3583 | 0.5937 | 0.0564 | -0.2005  |
| EleutherAI/llemma_7b | gsm8k   | bertscore     | 1319 | MaximumSequenceProbability | 0.0174   | 0.1028      | 0.3583 | 0.5937 | 0.0564 | -0.2005  |
| EleutherAI/llemma_7b | gsm8k   | bertscore     | 1319 | AttentionScore (layer=0)   | 0.0174   | 0.1028      | 0.6114 | 0.7160 | 0.1235 | 0.0895   |
| EleutherAI/llemma_7b | gsm8k   | bertscore     | 1319 | PTrue                      | 0.0174   | 0.1028      | 0.7014 | 0.4455 | 0.1843 | 0.3525   |
