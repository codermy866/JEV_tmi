# Structured sensitivity under sparse cervical OCT sampling

## Methods

We represented each patient by twelve sites with ten adjacent OCT scans per site. A shared projection mapped each frozen frame embedding to 256 features. Scalar responses and attention logits defined a weighted OCT score added to a clinical and colposcopic logit. The reference penalized within-site dispersion of the derivative with respect to attention logits. We tested its normalization by total derivative energy and a differentiable simplex optimization layer. The latter used KL divergence from softmax plus a quadratic penalty constructed from standardized response deviations and the covariance of simulated inclusion masks. Twelve mirror steps were unrolled during inference and training. When combined with normalized sensitivity, differentiation included the dependence of the covariance-weighted cost on the reference score.

## Experiments

We evaluated 984 patients including 303 CIN2+ cases across five previously studied centers. For each held center, training scores for the auxiliary modalities were cross-fitted within the remaining centers. Models used AdamW for 20 epochs with batches of 64, a learning rate of 0.00012 and weight decay of 0.02. We averaged seeds 17, 29 and 43 within centers and weighted centers equally. We resampled patients within center and outcome 10,000 times with common indices across methods and seeds, applying Holm correction within prespecified comparison families. Source-side screening rotated the four training centers. Inference with missing scans used only the observed responses and covariance submatrices at the original indices.

## Results and limitations

The reference achieved AUROC 0.8462 (95% CI 0.8091–0.8804). The combined model achieved 0.8172, a decrease of 0.0290 (95% CI 0.0093–0.0500). The factorial interaction was small and uncertain. Post-hoc repetition over 32 five-frame masks yielded decision flip rates of 0.78% for the reference and 2.01% for the combined model. These experiments concern simulated subsampling. Neither clinical repeatability nor lesion-level preservation was established.
