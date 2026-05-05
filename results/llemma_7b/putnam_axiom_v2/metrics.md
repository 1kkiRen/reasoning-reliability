| Model                | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------- | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| EleutherAI/llemma_7b | putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.0000   | 0.0037      | 0.0422 | 0.8748 | 0.0012 | -0.1520  |
| EleutherAI/llemma_7b | putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.0000   | 0.0037      | 0.0422 | 0.8748 | 0.0012 | -0.1520  |
| EleutherAI/llemma_7b | putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.0000   | 0.0037      | 0.9539 | 0.7477 | 0.0105 | 0.2334   |
| EleutherAI/llemma_7b | putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.0000   | 0.0037      | 0.9501 | 0.5155 | 0.0136 | 0.3610   |
