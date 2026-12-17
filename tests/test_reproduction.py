import json
from pathlib import Path
import shutil
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reproduce as r


def test_reference_table_matches_published_results():
    rows, _ = r.collect()
    published = r.read(r.PROJECT/'results/metrics_summary.json')
    assert len(rows) == len(published) == 12
    by_key = {(x['method'], x['task']): x for x in published}
    for row in rows:
        expected = by_key[row['method'], row['task']]
        for field in ['success_rate', 'ci_lo', 'ci_hi', 'nfe_mean', 'capped_fraction',
                      'policy_latency_ms', 'policy_latency_p95_ms']:
            assert row[field] == pytest.approx(expected[field], abs=1e-12)
        assert row['episodes'] == 30


def test_duplicate_episode_is_rejected(tmp_path):
    spec = r.CONFIG['variants']['fm-p2-k1']
    source = r.PROJECT/'results/raw/runs/fm-p2'/('eval-test-'+spec['label'])
    dest = tmp_path/'evaluations/fm-p2-k1'
    shutil.copytree(source, dest)
    bench = r.read(dest/'warmed_benchmark.json')
    bench['checkpoint_sha256'] = r.read(dest/'identity.json')['checkpoint_sha256']
    bench['sampler'] = r.read(dest/'identity.json')['sampler']
    r.write(dest/'warmed_benchmark.json', bench)
    path = dest/'episodes.jsonl'
    with path.open('a') as f:
        f.write(path.read_text().splitlines()[0]+'\n')
    with pytest.raises(ValueError, match='duplicate'):
        r.collect(tmp_path)


def test_archive_mismatch_does_not_extract(tmp_path):
    archive = tmp_path/'wrong.tar.gz'
    archive.write_bytes(b'not the reference archive')
    destination = tmp_path/'restored'
    with pytest.raises(ValueError, match='SHA-256'):
        r.restore(archive, destination)
    assert not destination.exists()


def test_table_rejects_benchmark_from_another_checkpoint(tmp_path):
    source = r.PROJECT/'results/raw/runs/fm-p2/eval-test-fm-k1'
    dest = tmp_path/'evaluations/fm-p2-k1'
    shutil.copytree(source, dest)
    # Historical timing has no current-checkpoint provenance.
    with pytest.raises(ValueError, match='checkpoints differ'):
        r.collect(tmp_path)


def test_table_rejects_benchmark_with_a_different_solver(tmp_path):
    source = r.PROJECT/'results/raw/runs/fm-p2/eval-test-fm-k1'
    dest = tmp_path/'evaluations/fm-p2-k1'
    shutil.copytree(source, dest)
    bench = r.read(dest/'warmed_benchmark.json')
    identity = r.read(dest/'identity.json')
    bench['checkpoint_sha256'] = identity['checkpoint_sha256']
    bench['sampler'] = dict(identity['sampler'], steps=6)
    r.write(dest/'warmed_benchmark.json', bench)
    with pytest.raises(ValueError, match='samplers differ'):
        r.collect(tmp_path)
