| Model                | Dataset  | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------- | -------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| EleutherAI/llemma_7b | ru_gsm8k | f1            | 1319 | Perplexity                 | 0.0599   | 0.0685      | 0.4673 | 0.6648 | 0.0480 | -0.1121  |
| EleutherAI/llemma_7b | ru_gsm8k | f1            | 1319 | MaximumSequenceProbability | 0.0599   | 0.0685      | 0.4673 | 0.6648 | 0.0480 | -0.1121  |
| EleutherAI/llemma_7b | ru_gsm8k | f1            | 1319 | AttentionScore (layer=0)   | 0.0599   | 0.0685      | 0.5698 | 0.6586 | 0.0965 | 0.1541   |
| EleutherAI/llemma_7b | ru_gsm8k | f1            | 1319 | PTrue(final_answer)        | 0.0599   | 0.0685      | 0.6228 | 0.5574 | 0.0927 | 0.1329   |
