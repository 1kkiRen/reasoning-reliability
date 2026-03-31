| Model                | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| EleutherAI/llemma_7b | math500 | bertscore     | 500 | Perplexity                 | 0.0180   | 0.1038      | 0.3736 | 0.7495 | 0.0650 | -0.1690  |
| EleutherAI/llemma_7b | math500 | bertscore     | 500 | MaximumSequenceProbability | 0.0180   | 0.1038      | 0.3736 | 0.7495 | 0.0650 | -0.1690  |
| EleutherAI/llemma_7b | math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.0180   | 0.1038      | 0.6859 | 0.6511 | 0.1462 | 0.1811   |
| EleutherAI/llemma_7b | math500 | bertscore     | 500 | PTrue                      | 0.0180   | 0.1038      | 0.5502 | 0.5132 | 0.1302 | 0.1121   |
