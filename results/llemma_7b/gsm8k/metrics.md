| Model                | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| EleutherAI/llemma_7b | gsm8k   | f1            | 1319 | Perplexity                 | 0.0061   | 0.0073      | 0.3234 | 0.7179 | 0.0038 | -0.0990  |
| EleutherAI/llemma_7b | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.0061   | 0.0073      | 0.3234 | 0.7179 | 0.0038 | -0.0990  |
| EleutherAI/llemma_7b | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.0061   | 0.0073      | 0.5930 | 0.7932 | 0.0089 | 0.0428   |
| EleutherAI/llemma_7b | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.0061   | 0.0073      | 0.6381 | 0.5573 | 0.0092 | 0.0521   |
