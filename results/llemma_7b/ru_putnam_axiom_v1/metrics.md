| Model                | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------- | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| EleutherAI/llemma_7b | ru_putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.0019   | 0.0176      | 0.3589 | 0.7237 | 0.0093 | -0.1261  |
| EleutherAI/llemma_7b | ru_putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.0019   | 0.0176      | 0.3589 | 0.7237 | 0.0093 | -0.1261  |
| EleutherAI/llemma_7b | ru_putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.0019   | 0.0176      | 0.5418 | 0.7286 | 0.0214 | 0.0580   |
| EleutherAI/llemma_7b | ru_putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.0019   | 0.0176      | 0.6038 | 0.4673 | 0.0250 | 0.1127   |
