"""Fitting-only interventions; labels and unweighted evaluation stay unchanged."""
import numpy as np

if __package__:
    from .cv_core import evaluate_at_threshold, threshold_at_fpr
else:
    from cv_core import evaluate_at_threshold, threshold_at_fpr


def fit_weights(labels, synthetic, training, model_config):
    labels = np.asarray(labels)
    synthetic = np.asarray(synthetic, dtype=bool)
    if labels.shape != synthetic.shape or not np.isin(labels, [0, 1]).all():
        raise ValueError('fit weights require aligned binary stored labels')
    policy = training.get('fit_error_weight', 1.0)
    silver_weight = float(training.get('synthetic_weight', 1.0))
    real = ~synthetic
    n_correct = int(np.sum(real & (labels == 1)))
    n_error = int(np.sum(real & (labels == 0)))
    if policy == 'balanced':
        if not n_correct or not n_error:
            raise ValueError('balanced weighting requires both real fitting classes')
        error_weight = n_correct / n_error
    else:
        error_weight = float(policy)
    if not np.isfinite([error_weight, silver_weight]).all() or min(error_weight, silver_weight) <= 0:
        raise ValueError('fitting weights must be finite and positive')
    changed = error_weight != 1 or silver_weight != 1
    params = model_config.get('params', {})
    if (policy != 1 or silver_weight != 1) and (model_config['type'] != 'lightgbm' or params.get('is_unbalance', False)
                    or float(params.get('scale_pos_weight', 1)) != 1):
        raise ValueError('explicit fitting weights require LightGBM without implicit class weighting')
    weights = np.where(labels == 0, error_weight, 1.0) * np.where(synthetic, silver_weight, 1.0)
    return (weights if changed else None), {
        'policy': policy, 'error_weight': error_weight, 'synthetic_weight': silver_weight,
        'weight_estimation': 'real_fitting_rows_only',
        'n_real_fit_correct': n_correct, 'n_real_fit_error': n_error,
        'n_synthetic_fit': int(synthetic.sum()),
        'early_stopping_weighted': False, 'calibration_weighted': False, 'test_weighted': False,
    }


def early_stopping_evaluator(name):
    """The validation threshold below is diagnostic, never a deployment threshold."""
    if name in (None, 'configured', 'auc'):
        return None
    if name != 'fnr_at_fpr5':
        raise ValueError(f'unknown early_stopping_metric: {name}')

    def evaluate(trust_score, dataset):
        labels = dataset.get_label()
        threshold = threshold_at_fpr(labels, trust_score, .05)
        point = evaluate_at_threshold(labels, trust_score, threshold)
        return 'validation_fnr_at_fpr5', point['fnr'], False

    return evaluate
