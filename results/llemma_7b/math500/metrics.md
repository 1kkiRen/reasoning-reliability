| Model                | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| EleutherAI/llemma_7b | math500 | f1            | 500 | Perplexity                 | 0.0080   | 0.0272      | 0.2566 | 0.7947 | 0.0113 | -0.1679  |
| EleutherAI/llemma_7b | math500 | f1            | 500 | MaximumSequenceProbability | 0.0080   | 0.0272      | 0.2566 | 0.7947 | 0.0113 | -0.1679  |
| EleutherAI/llemma_7b | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.0080   | 0.0272      | 0.6701 | 0.7422 | 0.0395 | 0.1303   |
| EleutherAI/llemma_7b | math500 | f1            | 500 | PTrue(final_answer)        | 0.0080   | 0.0272      | 0.5151 | 0.5950 | 0.0273 | 0.0012   |
