"""Export a per-identification table while retaining prediction provenance."""
import json
import os

import pandas as pd

from artifact_identity import sha256_file
from tools.spec_trainer.src.prediction_protocol import read_prediction


def export_scoring_input(job):
    features = job/'features.csv'
    prediction = read_prediction(features)
    sources = pd.read_csv(job/'source_rows.csv', keep_default_na=False)
    # Every original row gets a final status, including rows not scoreable.
    dropped = {r['experiment_sample_id'] for r in json.loads((job/'heavy_range_filter_audit.json').read_text())['dropped']}
    planned = sources.status.eq('planned')
    sources.loc[planned & sources.experiment_sample_id.isin(dropped), 'status'] = 'heavy_out_of_range'
    sources.loc[planned & ~sources.experiment_sample_id.isin(dropped), 'status'] = 'features_available'
    sources.to_csv(job/'identification_status.csv', index=False)
    selected = sources.loc[sources.status.eq('features_available'),
        ['experiment_sample_id', 'source_row_id', 'source_engine', 'source_row_index', 'source_q_value']]
    output = job/'scoring_input.csv'; temporary = output.with_suffix('.tmp')
    temporary.unlink(missing_ok=True); first = True; count = 0
    for frame in pd.read_csv(job/'features.csv', chunksize=4096, float_precision='round_trip'):
        merged = selected.merge(frame, on='experiment_sample_id', how='inner', validate='many_to_one')
        merged['q_value'] = merged.pop('source_q_value')
        merged.to_csv(temporary, index=False, mode='w' if first else 'a', header=first)
        first = False; count += len(merged)
    if first:
        empty = selected.merge(pd.read_csv(job/'features.csv', nrows=0),
                               on='experiment_sample_id', validate='many_to_one')
        empty['q_value'] = empty.pop('source_q_value')
        empty.to_csv(temporary, index=False)
    if count != len(selected):
        raise ValueError('source identification rows lost during score-table export')
    digest = sha256_file(temporary)
    audit = output.with_suffix('.csv.extraction_audit.json')
    metadata = {
        'schema': 'scoring_input_v1', 'status': 'complete',
        'prediction': prediction, 'n_output': count, 'csv_sha256': digest,
        'source_features_sha256': sha256_file(features),
    }
    audit_tmp = audit.with_suffix('.json.tmp')
    audit_tmp.write_text(json.dumps(metadata, indent=2) + '\n')
    marker = output.with_suffix('.csv.PARTIAL_INCOMPLETE')
    marker.write_text('Scoring input publication incomplete\n')
    os.replace(temporary, output)
    os.replace(audit_tmp, audit)
    marker.unlink()
    return {'n_scoring_rows': count, 'scoring_input_sha256': digest,
            'scoring_audit_sha256': sha256_file(audit),
            'identification_status_sha256': sha256_file(job/'identification_status.csv'),
            'all_source_statuses': sources.status.value_counts().to_dict()}
