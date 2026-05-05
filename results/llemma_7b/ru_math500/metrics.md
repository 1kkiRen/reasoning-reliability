| Model                | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| EleutherAI/llemma_7b | ru_math500 | f1            | 500 | Perplexity                 | 0.0260   | 0.0803      | 0.4328 | 0.7336 | 0.0559 | -0.1255  |
| EleutherAI/llemma_7b | ru_math500 | f1            | 500 | MaximumSequenceProbability | 0.0260   | 0.0803      | 0.4328 | 0.7336 | 0.0559 | -0.1255  |
| EleutherAI/llemma_7b | ru_math500 | f1            | 500 | AttentionScore (layer=0)   | 0.0260   | 0.0803      | 0.4460 | 0.6921 | 0.0729 | -0.0365  |
| EleutherAI/llemma_7b | ru_math500 | f1            | 500 | PTrue(final_answer)        | 0.0260   | 0.0803      | 0.5787 | 0.6605 | 0.1050 | 0.1314   |
