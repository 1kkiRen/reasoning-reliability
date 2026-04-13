| Model                | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| EleutherAI/llemma_7b | math500 | f1            | 500 | Perplexity                 | 0.0180   | 0.0430      | 0.4688 | 0.8171 | 0.0340 | -0.0703  |
| EleutherAI/llemma_7b | math500 | f1            | 500 | MaximumSequenceProbability | 0.0180   | 0.0430      | 0.4688 | 0.8171 | 0.0340 | -0.0703  |
| EleutherAI/llemma_7b | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.0180   | 0.0430      | 0.6081 | 0.7211 | 0.0439 | 0.0048   |
| EleutherAI/llemma_7b | math500 | f1            | 500 | PTrue(final_answer)        | 0.0180   | 0.0430      | 0.6062 | 0.5790 | 0.0615 | 0.1379   |
