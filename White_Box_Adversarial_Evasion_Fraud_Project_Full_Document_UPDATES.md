# White-Box Adversarial Evasion Fraud Project - Update Notes

Use this addendum when regenerating `White_Box_Adversarial_Evasion_Fraud_Project_Full_Document.pdf`.

## New additions since the mid-semester version

- Transfer attack matrix across the baseline, adversarial, and gradient-regularized models.
- Shadow-model black-box attack: train a lightweight substitute model on a subset of the data, generate adversarial examples on the substitute, and evaluate transfer on the target model.
- Cleaner Streamlit UI with grouped controls, sample summary panel, section dividers, and separate tabs for transfer and shadow analysis.

## Report sections to update

- Executive summary: mention transfer and shadow-model black-box evaluation.
- System architecture: add a black-box evaluation layer.
- Experimental framework: add transfer heatmaps and shadow-model comparison tables.
- Dashboard description: describe the new black-box tabs and cleaner layout.
- Future scope: include shadow-model attacks alongside transferability and black-box attacks.

## Suggested wording for future scope

- Black-box attacks and transferability across models.
- Shadow-model attacks and substitute-model transfer analysis.
- Certified robustness, randomized smoothing, real-time API deployment, and extension to intrusion detection systems.
