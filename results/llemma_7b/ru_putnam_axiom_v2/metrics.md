| Model                | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------- | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| EleutherAI/llemma_7b | ru_putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.0019   | 0.0138      | 0.5072 | 0.7390 | 0.0112 | -0.0511  |
| EleutherAI/llemma_7b | ru_putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.0019   | 0.0138      | 0.5072 | 0.7390 | 0.0112 | -0.0511  |
| EleutherAI/llemma_7b | ru_putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.0019   | 0.0138      | 0.4418 | 0.7794 | 0.0135 | -0.0077  |
| EleutherAI/llemma_7b | ru_putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.0019   | 0.0138      | 0.7930 | 0.4801 | 0.0236 | 0.1830   |
