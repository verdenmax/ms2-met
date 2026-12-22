"""Score unlabeled engine identifications with a frozen CV LightGBM ensemble.

Run ``python tools/score_identifications.py --help``; see
docs/identification-scoring.md for the reporting and threshold contracts.
"""
from __future__ import annotations

import argparse
import configparser
import hashlib
import json
import os
from pathlib import Path
import sys
import uuid

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.extraction_integrity import reject_partial_extraction
from tools.spec_trainer.src.cohort import cohort_checks
from tools.spec_trainer.src.feature_groups import MS2_PREDICTED_FEATURES
from tools.spec_trainer.src.prediction_protocol import check_prediction, legacy_ppred, read_prediction
from workflows.prediction_config import prediction_contract
from tools.spec_trainer.src.cv_core import (
    METRIC_SEMANTICS_VERSION, evaluate_at_threshold, evaluate_ranking,
)


def _fingerprint(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'path': str(path), 'sha256': digest.hexdigest()}


def _check_output_paths(args):
    """Reject aliases too: publishing must never overwrite an input artifact."""
    inputs = [args.features, args.training_summary, args.extraction_config, args.report,
              args.legacy_ppred_ini]
    outputs = ['scored_identifications.csv', 'scoring_summary.json',
               'scoring_summary.json.PARTIAL_INCOMPLETE']
    if args.extraction_config:
        outputs += ['features.csv', 'extraction.ini',
                    'engine_identifications.csv',
                    'features.csv.modified_psm_audit.json',
                    'features.csv.extraction_audit.json', 'features.csv.PARTIAL_INCOMPLETE']
    input_paths = {path.resolve() for path in inputs if path is not None}
    for name in outputs:
        path = args.output_dir / name
        if path.resolve() in input_paths:
            raise ValueError(f'Output would overwrite an input artifact: {path}')


def _publish_scores(rows, report, output_dir):
    """Keep the run marker until both outputs have been replaced successfully."""
    token = uuid.uuid4().hex
    csv_tmp = output_dir / f'.scored_identifications.{token}.csv.tmp'
    json_tmp = output_dir / f'.scoring_summary.{token}.json.tmp'
    try:
        rows.to_csv(csv_tmp, index=False)
        report.setdefault('provenance', {})['scored_identifications'] = {
            'path': str((output_dir / 'scored_identifications.csv').resolve()),
            'sha256': _fingerprint(csv_tmp)['sha256'],
        }
        summary_text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
        json_tmp.write_text(summary_text)
        os.replace(csv_tmp, output_dir / 'scored_identifications.csv')
        os.replace(json_tmp, output_dir / 'scoring_summary.json')
        (output_dir / 'scoring_summary.json.PARTIAL_INCOMPLETE').unlink()
    finally:
        csv_tmp.unlink(missing_ok=True)
        json_tmp.unlink(missing_ok=True)


def load_ensemble(summary_path):
    """Load only current training artifacts, paired with their own OOF cutoffs."""
    import lightgbm as lgb

    summary_path = Path(summary_path).resolve()
    summary = json.loads(summary_path.read_text())
    if (summary.get('metric_semantics') != METRIC_SEMANTICS_VERSION
            or summary.get('positive_class') != 'incorrect_identification'):
        raise ValueError('Legacy training summary: rerun the current CV pipeline')
    folds = summary.get('train_fold_metrics', summary.get('fold_metrics', []))
    paths = summary.get('model_paths', [])
    if not paths or len(paths) != len(folds):
        raise ValueError('Missing or inconsistent model_paths/fold_metrics')
    members, features, seen, seen_folds = [], None, set(), set()
    for model_path, fold in zip(paths, folds):
        if fold['fold'] in seen_folds:
            raise ValueError('Duplicate fold identity')
        seen_folds.add(fold['fold'])
        path = Path(model_path).expanduser()
        if not path.is_absolute():
            # Training writes paths relative to the project working directory.
            candidates = [ROOT / path, summary_path.parent / path]
            existing = {p.resolve() for p in candidates if p.is_file()}
            if len(existing) != 1:
                raise ValueError(f'Missing or ambiguous model path: {model_path}')
            path = existing.pop()
        if path.resolve() in seen:
            raise ValueError('Duplicate ensemble member')
        seen.add(path.resolve())
        if not path.name.endswith(f'.fold{fold["fold"]}.txt'):
            raise ValueError(f'Model/fold identity mismatch: {path}')
        booster = lgb.Booster(model_file=str(path))
        names = list(booster.feature_name())
        if features is not None and names != features:
            raise ValueError('Ensemble members have different feature schemas')
        features = names
        points = fold.get('calibration_operating_points', {})
        if not points:
            raise ValueError('Member lacks outer-OOF calibration; rerun training')
        for key, point in points.items():
            threshold = point.get('error_threshold')
            target = point.get('target_fpr')
            if (point.get('metric_semantics') != METRIC_SEMANTICS_VERSION
                    or point.get('positive_class') != 'incorrect_identification'
                    or point.get('threshold_source') != 'this_model_outer_oof_fold'
                    or not isinstance(threshold, (int, float))
                    or isinstance(threshold, bool)
                    or not np.isfinite(threshold)
                    # Canonical calibration may place its all-negative cutoff
                    # one representable float above 1 to reject a boundary tie.
                    or not 0 <= threshold <= np.nextafter(1.0, np.inf)
                    or not isinstance(target, (int, float))
                    or isinstance(target, bool)
                    or not np.isfinite(target) or not 0 <= target < 1):
                raise ValueError('Invalid per-member outer-OOF calibration')
            if key != f'fpr_{int(round(target * 100))}':
                raise ValueError('Operating point name disagrees with target_fpr')
        members.append((booster, points, _fingerprint(path)))
    keys = set(members[0][1])
    if any(set(points) != keys for _, points, _ in members):
        raise ValueError('Members have inconsistent operating points')
    if features != summary.get('experiment', {}).get('feature_cols'):
        raise ValueError('Model feature names disagree with training summary')
    forbidden = {'label', 'label_type', 'protein_names', 'sequence', 'raw_title1'}
    if forbidden.intersection(features):
        raise ValueError('Model contains identity/label columns as features')
    for key in keys:
        targets = {points[key]['target_fpr'] for _, points, _ in members}
        if len(targets) != 1:
            raise ValueError(f'Inconsistent target_fpr for {key}')
    return features, members


def score_identifications(frame, features, members, *, nominal_fdr=0.01,
                          truth_column=None, cohort="none", cohort_rules=None):
    """Return annotated rows and descriptive reports; never infer ground truth."""
    if not 0 < nominal_fdr < 1:
        raise ValueError('nominal_fdr must be in (0, 1)')
    required = set(features) | {'q_value'}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    if truth_column in features:
        raise ValueError('Independent truth column must not be a model feature')
    generated = {'score_status', 'trust_score', 'error_score',
                 'metric_semantics', 'positive_class'}
    for key in members[0][1]:
        generated.update({f'{key}_error_vote_fraction', f'{key}_suspicious'})
    if truth_column in generated:
        raise ValueError('Independent truth column conflicts with generated output')
    q = pd.to_numeric(frame.q_value, errors='raise')
    if not np.isfinite(q).all() or not q.between(0, 1).all():
        raise ValueError('q_value must be finite and in [0, 1]')
    output = frame.copy().reset_index(drop=True)
    output['score_status'] = np.where(q.to_numpy() <= nominal_fdr,
                                      'scored', 'outside_engine_cutoff')
    if 'heavy_out_of_range' in output:
        heavy = pd.to_numeric(output.heavy_out_of_range, errors='raise')
        if not heavy.isin([0, 1]).all():
            raise ValueError('heavy_out_of_range must contain 0 or 1')
        output.loc[(heavy == 1) & (output.score_status == 'scored'),
                   'score_status'] = 'heavy_out_of_range'
    for column, _, passed in cohort_checks(output, cohort, recorded_rules=cohort_rules):
        output.loc[~passed & output.score_status.eq('scored'),
                   'score_status'] = f'ineligible_{column}'
    selected = output.score_status == 'scored'
    X = output.loc[selected, features].apply(pd.to_numeric, errors='raise')
    if np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError('Infinite model features')
    # NaN is retained: LightGBM uses its learned missing-value branches.
    scores = []
    for booster, _, _ in members:
        values = (np.asarray(booster.predict(X, validate_features=True))
                  if len(X) else np.empty(0))
        if values.shape != (len(X),) or not np.isfinite(values).all() or (
                (values < 0) | (values > 1)).any():
            raise ValueError('Model must produce binary trust scores in [0, 1]')
        scores.append(values)
    scores = np.vstack(scores)
    output['trust_score'] = np.nan
    output['error_score'] = np.nan
    output.loc[selected, 'trust_score'] = scores.mean(axis=0)
    output.loc[selected, 'error_score'] = 1 - scores.mean(axis=0)
    report = {
        'metric_semantics': METRIC_SEMANTICS_VERSION,
        'positive_class': 'incorrect_identification',
        'model_features': list(features),
        'cohort': cohort,
        'nominal_fdr': nominal_fdr,
        'count_unit': 'input identification row (no peptide/protein aggregation)',
        'n_input_rows': len(output),
        'n_engine_retained': int((q <= nominal_fdr).sum()),
        'n_engine_retained_in_feature_table': int((q <= nominal_fdr).sum()),
        'n_scored': int(selected.sum()),
        'n_unscored_engine_retained': int(((q <= nominal_fdr).to_numpy() & ~selected).sum()),
        'score_status_counts': output.score_status.value_counts().to_dict(),
        'interpretation': (
            'Suspicious fraction is a model flag rate, not measured FDR. '
            'Trust/error scores are not calibrated PEPs or q-values. '
            'Member FPR calibration does not guarantee ensemble or external FPR.'),
        'operating_points': {},
    }
    if truth_column:
        if truth_column not in output:
            raise ValueError(f'Missing independent truth column: {truth_column}')
        truth = pd.to_numeric(output.loc[selected, truth_column], errors='raise')
        if not truth.isin([0, 1]).all():
            raise ValueError('Independent truth must be 1=correct, 0=error')
        if truth.nunique() == 2:
            report['independent_truth_ranking'] = evaluate_ranking(
                truth.to_numpy(), scores.mean(axis=0))
    for key in sorted(members[0][1]):
        thresholds = [points[key]['error_threshold'] for _, points, _ in members]
        fractions = ((1 - scores) >= np.asarray(thresholds)[:, None]).mean(axis=0)
        flagged = fractions >= 0.5  # Matches cv_train's inclusive vote rule.
        output[f'{key}_error_vote_fraction'] = np.nan
        output[f'{key}_suspicious'] = pd.Series(pd.NA, index=output.index, dtype='boolean')
        output.loc[selected, f'{key}_error_vote_fraction'] = fractions
        output.loc[selected, f'{key}_suspicious'] = flagged
        rate = float(flagged.mean()) if len(flagged) else None
        point = {
            'method': 'fold_calibrated_majority_vote',
            'threshold_source': 'each_member_outer_oof_fold',
            'member_target_fpr': members[0][1][key]['target_fpr'],
            'member_error_thresholds': thresholds,
            'vote_error_threshold': 0.5,
            'tie_policy': 'flag at half of member votes (same as cv_train)',
            'n_suspicious': int(flagged.sum()),
            'suspicious_fraction_among_scored': rate,
            'descriptive_difference_from_nominal': rate - nominal_fdr if rate is not None else None,
        }
        if 'raw_title1' in output:
            grouped = output.loc[selected].groupby('raw_title1', dropna=False)[f'{key}_suspicious']
            point['by_run'] = [
                {'run': str(run), 'n_scored': len(flags),
                 'n_suspicious': int(flags.sum()), 'suspicious_fraction': float(flags.mean())}
                for run, flags in grouped]
        if truth_column and len(X):
            point['external_ensemble'] = {
                'test_metrics': evaluate_at_threshold(
                    truth.to_numpy(), 1 - fractions, 0.5)}
        report['operating_points'][key] = point
    output['metric_semantics'] = METRIC_SEMANTICS_VERSION
    output['positive_class'] = 'incorrect_identification'
    return output, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--features', type=Path, help='Existing feature CSV (q_value required)')
    source.add_argument('--extraction-config', type=Path, help='Existing raw/labeling/speclib INI')
    parser.add_argument('--engine', choices=['diann', 'pfind'])
    parser.add_argument('--report', type=Path, help='DIA-NN parquet or pFind .qry.res file/directory')
    parser.add_argument('--legacy-ppred-ini', type=Path,
                        help="Declare original pPred settings for pre-audit artifacts")
    parser.add_argument('--training-summary', type=Path, required=True)
    parser.add_argument('--nominal-fdr', type=float, default=0.01)
    parser.add_argument('--truth-column', help='Explicit independent truth, stored 1=correct/0=error')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    if not 0 < args.nominal_fdr < 1:
        parser.error('--nominal-fdr must be in (0, 1)')
    if args.extraction_config and not (args.engine and args.report):
        parser.error('--extraction-config requires --engine and --report')
    if args.features and (args.engine or args.report):
        parser.error('--engine/--report are used only with --extraction-config')
    _check_output_paths(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'scoring_summary.json.PARTIAL_INCOMPLETE').write_text(
        'Scoring run is incomplete; do not consume outputs from this directory.\n')
    features, members = load_ensemble(args.training_summary)
    experiment = json.loads(args.training_summary.read_text())['experiment']
    trained_prediction = experiment.get('prediction')
    legacy = legacy_ppred(args.legacy_ppred_ini)
    train_cohort = experiment.get('train_cohort') or {}
    if trained_prediction and 'cohort' not in experiment and 'name' not in train_cohort:
        raise ValueError("Prediction-dependent training summary lacks cohort settings")
    cohort = experiment.get('cohort', train_cohort.get('name', 'none'))
    if train_cohort.get('name', cohort) != cohort:
        raise ValueError('Training summary contains conflicting cohort names')
    provenance = {'training_summary': _fingerprint(args.training_summary),
                  'models': [info for _, _, info in members]}
    if args.legacy_ppred_ini:
        provenance['legacy_ppred_ini'] = _fingerprint(args.legacy_ppred_ini)
    if args.extraction_config:
        from workflows.pair_flow import PairFlow
        from manager.light_result_manager import LightResultManager
        config = configparser.ConfigParser()
        if not config.read(args.extraction_config):
            raise ValueError(f'Cannot read {args.extraction_config}')
        if not args.report.exists():
            raise ValueError(f'Report does not exist: {args.report}')
        for section in ['input', 'general']:
            if not config.has_section(section):
                config.add_section(section)
        config['input'].update({
            'light_result_file': str(args.report.resolve()),
            'search_engine_type': '1' if args.engine == 'diann' else '3',
            'pfind_qvalue_threshold': str(args.nominal_fdr),
        })
        args.features = args.output_dir.resolve() / 'features.csv'
        config['general'].update({
            'inference_mode': 'true', 'feature_type': '0',
            'filter_heavy_out_of_range': 'false',
            'result_file': str(args.features),
        })
        # Preserve the accepted candidate universe before chemical filtering.
        # Membership comparisons must not silently lose unsupported peptides.
        check_prediction(features, trained_prediction, prediction_contract(config), legacy=legacy)
        source = LightResultManager(config=config).get_light_result_object(str(args.report))
        manifest = pd.DataFrame([
            {'sequence': p._sequence, 'charge': p._charge,
             'modifications': json.dumps(p._modify), 'raw_title1': p._raw_title,
             'rt': float(p._rt), 'precursor_mz': float(p._precursor_mz),
             'q_value': p._q_value}
            for p in source.psm_info
        ], columns=['sequence', 'charge', 'modifications', 'raw_title1',
                    'rt', 'precursor_mz', 'q_value'])
        manifest_path = args.output_dir / 'engine_identifications.csv'
        manifest.to_csv(manifest_path, index=False)
        provenance['engine_identifications'] = _fingerprint(manifest_path)
        with (args.output_dir / 'extraction.ini').open('w') as handle:
            config.write(handle)
        physical_settings = {section: dict(config[section]) for section in config.sections()}
        for section, key in [('input', 'light_result_file'), ('input', 'search_engine_type'),
                             ('general', 'result_file')]:
            physical_settings.get(section, {}).pop(key, None)
        provenance['extraction_protocol_sha256'] = hashlib.sha256(
            json.dumps(physical_settings, sort_keys=True).encode()).hexdigest()
        PairFlow('identification_scoring', config,
                 str(args.output_dir.resolve() / 'workspace')).run()
        provenance['engine'] = args.engine
        provenance['search_report_path'] = str(args.report.resolve())
        provenance['extraction_config'] = _fingerprint(args.output_dir / 'extraction.ini')
    reject_partial_extraction(args.features)
    if MS2_PREDICTED_FEATURES.intersection(features):
        check_prediction(features, trained_prediction, read_prediction(args.features), legacy=legacy)
    frame = pd.read_csv(args.features, converters={'sequence': str, 'raw_title1': str})
    rows, report = score_identifications(frame, features, members,
        nominal_fdr=args.nominal_fdr, truth_column=args.truth_column,
        cohort=cohort, cohort_rules=train_cohort.get("rules"))
    provenance['features'] = _fingerprint(args.features)
    report['provenance'] = provenance
    for suffix, key in [('.modified_psm_audit.json', 'chemistry_audit'),
                        ('.extraction_audit.json', 'extraction_audit')]:
        path = Path(str(args.features) + suffix)
        if path.exists():
            report[key] = json.loads(path.read_text())
    if args.extraction_config:
        chemistry = report['chemistry_audit']
        if chemistry['n_input_psms'] != len(manifest):
            raise ValueError('Engine manifest/chemistry accounting mismatch')
        if chemistry['n_output_psms'] != len(frame):
            raise ValueError('Extraction/chemistry accounting mismatch')
        report['n_engine_retained'] = chemistry['n_input_psms']
        report['n_unscored_engine_retained'] = (
            report['n_engine_retained'] - report['n_scored'])
        report['n_not_extracted_chemistry'] = chemistry['n_dropped_psms']
    _publish_scores(rows, report, args.output_dir)
    print(f'Scored {report["n_scored"]}/{report["n_engine_retained"]} engine-retained rows')
    for key, point in report['operating_points'].items():
        print(f'{key}: suspicious={point["n_suspicious"]}, '
              f'fraction={point["suspicious_fraction_among_scored"]}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
