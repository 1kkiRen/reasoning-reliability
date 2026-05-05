| Model                | Dataset     | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------- | ----------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| EleutherAI/llemma_7b | ru_omnimath | f1            | 1000 | Perplexity                 | 0.0020   | 0.0158      | 0.2563 | 0.7928 | 0.0050 | -0.1839  |
| EleutherAI/llemma_7b | ru_omnimath | f1            | 1000 | MaximumSequenceProbability | 0.0020   | 0.0158      | 0.2552 | 0.7935 | 0.0049 | -0.1843  |
| EleutherAI/llemma_7b | ru_omnimath | f1            | 1000 | AttentionScore (layer=0)   | 0.0020   | 0.0158      | 0.5132 | 0.2919 | 0.0250 | 0.1565   |
| EleutherAI/llemma_7b | ru_omnimath | f1            | 1000 | PTrue(final_answer)        | 0.0020   | 0.0158      | 0.6996 | 0.7460 | 0.0210 | 0.0886   |
