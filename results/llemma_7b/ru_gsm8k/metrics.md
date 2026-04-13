| Model                | Dataset  | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------- | -------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| EleutherAI/llemma_7b | ru_gsm8k | f1            | 1319 | Perplexity                 | 0.0652   | 0.0733      | 0.4503 | 0.6694 | 0.0484 | -0.1320  |
| EleutherAI/llemma_7b | ru_gsm8k | f1            | 1319 | MaximumSequenceProbability | 0.0652   | 0.0733      | 0.4503 | 0.6694 | 0.0484 | -0.1320  |
| EleutherAI/llemma_7b | ru_gsm8k | f1            | 1319 | AttentionScore (layer=0)   | 0.0652   | 0.0733      | 0.5863 | 0.6370 | 0.1072 | 0.1770   |
| EleutherAI/llemma_7b | ru_gsm8k | f1            | 1319 | PTrue(final_answer)        | 0.0652   | 0.0733      | 0.6294 | 0.5548 | 0.1030 | 0.1546   |
