| Model                | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------- | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| EleutherAI/llemma_7b | putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.0000   | 0.0083      | 0.3137 | 0.8183 | 0.0038 | -0.1341  |
| EleutherAI/llemma_7b | putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.0000   | 0.0083      | 0.3137 | 0.8183 | 0.0038 | -0.1341  |
| EleutherAI/llemma_7b | putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.0000   | 0.0083      | 0.6361 | 0.7436 | 0.0113 | 0.0453   |
| EleutherAI/llemma_7b | putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.0000   | 0.0083      | 0.6014 | 0.5804 | 0.0145 | 0.1215   |
