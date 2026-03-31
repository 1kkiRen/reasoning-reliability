| Model                | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| EleutherAI/llemma_7b | ru_math500 | bertscore     | 500 | Perplexity                 | 0.0300   | 0.2650      | 0.3745 | 0.5296 | 0.1744 | -0.2837  |
| EleutherAI/llemma_7b | ru_math500 | bertscore     | 500 | MaximumSequenceProbability | 0.0300   | 0.2650      | 0.3745 | 0.5296 | 0.1744 | -0.2837  |
| EleutherAI/llemma_7b | ru_math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.0300   | 0.2650      | 0.5488 | 0.4541 | 0.3087 | 0.1357   |
| EleutherAI/llemma_7b | ru_math500 | bertscore     | 500 | PTrue                      | 0.0300   | 0.2650      | 0.5713 | 0.4452 | 0.2869 | 0.0678   |
