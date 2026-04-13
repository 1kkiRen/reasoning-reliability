| Model                | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| EleutherAI/llemma_7b | ru_math500 | f1            | 500 | Perplexity                 | 0.0300   | 0.0887      | 0.3415 | 0.7018 | 0.0521 | -0.1801  |
| EleutherAI/llemma_7b | ru_math500 | f1            | 500 | MaximumSequenceProbability | 0.0300   | 0.0887      | 0.3415 | 0.7018 | 0.0521 | -0.1801  |
| EleutherAI/llemma_7b | ru_math500 | f1            | 500 | AttentionScore (layer=0)   | 0.0300   | 0.0887      | 0.6031 | 0.6491 | 0.1102 | 0.1048   |
| EleutherAI/llemma_7b | ru_math500 | f1            | 500 | PTrue(final_answer)        | 0.0300   | 0.0887      | 0.5330 | 0.6592 | 0.0969 | 0.0395   |
