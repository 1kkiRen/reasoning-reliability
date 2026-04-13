| Model                | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| EleutherAI/llemma_7b | gsm8k   | f1            | 1319 | Perplexity                 | 0.0174   | 0.0223      | 0.3528 | 0.6807 | 0.0111 | -0.1341  |
| EleutherAI/llemma_7b | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.0174   | 0.0223      | 0.3528 | 0.6807 | 0.0111 | -0.1341  |
| EleutherAI/llemma_7b | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.0174   | 0.0223      | 0.6533 | 0.8047 | 0.0324 | 0.1194   |
| EleutherAI/llemma_7b | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.0174   | 0.0223      | 0.6354 | 0.5337 | 0.0312 | 0.1052   |
