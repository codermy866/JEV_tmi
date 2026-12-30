"""Check historical manifests locally. Only print aggregate counts."""
import json
import hashlib
from pathlib import Path
import os
import pandas as pd


def main():
    root = Path(os.environ['JEV_DATA_ROOT'])
    lock = json.loads((root/'197_rime_jev_20261012/INPUT_LOCK.json').read_text())
    raw = Path(lock['cohort_path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == lock['cohort_sha256']
    rows = json.loads(raw)
    keys = {str(r['key']) for r in rows}
    assert len(keys) == len(rows) == 984 and sum(r['y'] for r in rows) == 303
    stage, = root.glob('196_*')
    audit = json.loads((stage/'DATA_AUDIT.json').read_text())
    assert audit['global_registry_patient_ids_unique'] and audit['patient_keys_unique']
    assert audit['cross_patient_shared_paths'] == audit['cross_patient_shared_image_hashes'] == 0
    print('Registry and image collision checks passed in the archived audit.')
    manifest, = root.glob('167_*/PRIVATE_MATCHED_COLPO.json')
    historical = set(json.loads(manifest.read_text()))
    print('Stage 167 total, overlapping keys', len(historical), len(keys & historical))
    reports = []
    for stage in ('144', '147'):
        report, = root.glob(stage + '_*/COHORT_AUDIT.csv')
        t = pd.read_csv(report).sort_values('center').reset_index(drop=True)
        reports.append(t)
        print(stage, 'total, twelve sites', t.N.sum(), t.complete12_N.sum())
    pd.testing.assert_frame_equal(*reports)


if __name__ == '__main__':
    main()
