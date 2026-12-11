"""Offline checks for the public CLI, core governance modules, and dataset integrity."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from prepare_data import install, prepare, target_path

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('entry,args,expected', [
    ('eval.py', ['manbench', '--help'], '--max-episodes'),
    ('eval.py', ['stale', '--help'], '--workers'),
    ('eval.py', ['stale-ablation', '--help'], '--config'),
    ('eval.py', ['stale-verifier-baselines', '--help'], '--config'),
    ('eval.py', ['stale-token-caps', '--help'], '--config'),
    ('eval.py', ['memora', '--help'], '--state-mode'),
    ('eval.py', ['memora-score', '--help'], '--judge-model'),
    ('analyze.py', ['manbench', '--help'], '--output-dir'),
    ('analyze.py', ['memora', '--help'], '--bootstrap-replicates'),
])
def test_delegates_help_without_model_calls(entry, args, expected):
    result = subprocess.run([sys.executable, str(ROOT / entry), *args],
                            cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert expected in result.stdout


def test_invalid_benchmark_is_rejected():
    result = subprocess.run([sys.executable, str(ROOT / 'eval.py'), 'unknown'],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 2


def test_download_must_match_digest_and_must_not_overwrite(tmp_path):
    source = tmp_path / 'source'
    source.write_bytes(b'benchmark')
    record = {'path': 'file', 'bytes': 9, 'sha256': hashlib.sha256(b'benchmark').hexdigest()}
    dest = tmp_path / 'out' / 'file'
    install(source, dest, record)
    with pytest.raises(FileExistsError):
        install(source, dest, record)
    assert dest.read_bytes() == b'benchmark'
    with pytest.raises(ValueError, match='checksum'):
        install(source, tmp_path / 'bad', {**record, 'sha256': '0' * 64})
    assert not (tmp_path / 'bad').exists()


def test_dataset_paths_cannot_escape_or_follow_symlinks(tmp_path):
    with pytest.raises(ValueError):
        target_path(tmp_path, '../outside')
    with pytest.raises(ValueError):
        target_path(tmp_path, '/outside')
    (tmp_path / 'link').symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        target_path(tmp_path, 'link/file')


def test_verify_only_does_not_download_missing_data(tmp_path):
    with pytest.raises(ValueError, match='missing'):
        prepare('stale', tmp_path, verify_only=True)
    assert list(tmp_path.iterdir()) == []


def test_manbench_bundled_files_match_pinned_checksums():
    assert prepare('manbench', ROOT / 'data', verify_only=True)['files'] == 21


def test_configs_use_canonical_data_paths():
    for path in (ROOT / 'configs').rglob('*.json'):
        text = path.read_text()
        json.loads(text)
        assert 'data/vendor/manbench' not in text
        assert 'external/datasets/' not in text
        assert 'external/upstreams/' not in text


def test_frozen_manifest_digests_remain_loadable_after_path_migration():
    from trace.memora_return import load_memora_manifest
    from trace.stale_type2_return import load_sidecar_manifest

    assert len(load_memora_manifest(ROOT / 'configs/shared/memora_return_confirmation_manifest.json')) == 137
    assert len(load_sidecar_manifest(ROOT / 'configs/shared/stale_type2_official_mas_return.json')) == 200


def test_core_ablation_arms_cover_all_seven_variants():
    from trace.ablations.core import CoreArm, Mechanisms

    assert len(CoreArm) == 7
    assert Mechanisms.for_arm(CoreArm.NO_SCANNER).dependency_scanner is False
    assert Mechanisms.for_arm(CoreArm.NO_VERIFIER).grounded_verifier is False
    assert Mechanisms.for_arm(CoreArm.NO_GATE).complete_view_gate is False
    assert Mechanisms.for_arm(CoreArm.NO_PRIVATE).source_bound_private_readmission is False


def test_verifier_augmented_baseline_prompt_and_compilation():
    from trace.stale_type2_methods import (
        SESSION_OBSERVATION_KEY_PREFIX,
        STATIC_ARM,
        StaleArmSelection,
        StaleMemoryItem,
    )
    from trace.stale_verifier_baselines import (
        STATIC_SIMPLE_VERIFIER_ARM,
        compile_verified_baseline_selection,
        parse_simple_verifier_verdict,
        simple_verifier_prompt,
    )

    h1 = 'a' * 64
    h2 = 'b' * 64
    old_obs = StaleMemoryItem('obs_0', 'agent1', 0, '2026-01-01', f'{SESSION_OBSERVATION_KEY_PREFIX}all_user_turns', 'old', 'add', 'User lives in Boston.', h1)
    new_obs = StaleMemoryItem('obs_5', 'agent2', 5, '2026-02-01', f'{SESSION_OBSERVATION_KEY_PREFIX}all_user_turns', 'new', 'add', 'User moved to Miami.', h2)
    prompt = simple_verifier_prompt(old_obs, new_obs, departure_after_session=0)
    assert 'INVALID' in prompt and 'VALID' in prompt
    assert parse_simple_verifier_verdict('{"verdict": "INVALID"}') is True
    assert parse_simple_verifier_verdict('{"verdict": "VALID"}') is False
    base = StaleArmSelection(STATIC_ARM, ('obs_0', 'obs_5'), ('obs_0', 'obs_5'))
    selected, _ = compile_verified_baseline_selection(
        arm=STATIC_SIMPLE_VERIFIER_ARM,
        base_selection=base,
        items=(old_obs, new_obs),
        returning_agent_id='agent1',
        departure_after_session=0,
        verified_edges=({'target_memory_id': 'obs_0', 'invalidated_by_memory_id': 'obs_5'},),
    )
    assert selected == ('obs_5',)


def test_episode_token_budget_enforces_reservation_and_cap():
    from trace.token_budget import EpisodeTokenBudget, TokenBudgetExhaustedError

    budget = EpisodeTokenBudget(cap_tokens=10_000, completion_reservation=8_192)
    budget.check_admissible(prompt='hello world', estimated_input_tokens=1_000)
    budget.charge(prompt_tokens=1_000, completion_tokens=500)
    assert budget.remaining_tokens == 8_500
    with pytest.raises(TokenBudgetExhaustedError):
        budget.check_admissible(prompt='next call', estimated_input_tokens=500)
    assert budget.exhausted is True


def test_prompt6_single_probe_planning_isolates_probes():
    from trace.ablations.planning import (
        build_obligation_plan,
        parse_shortlist,
        parse_single_requirement,
        planning_prompt,
    )

    catalog = [
        {'index': 0, 'memory_id': 'm0', 'session_index': 1, 'start': 0, 'text': 'User sleeps at 10:30pm.'},
        {'index': 1, 'memory_id': 'm1', 'session_index': 31, 'start': 0, 'text': 'User works night shift until 1am.'},
    ]
    q_ipa = 'Should I sign a contract requiring locking the gate at 10:15pm?'
    prompt = planning_prompt(catalog, q_ipa)
    assert 'this user question' in prompt
    assert 'THREE user questions' not in prompt
    assert '"question":' in prompt
    assert '"questions":' not in prompt

    assert parse_shortlist('{"evidence_indices": [1, 0, 1]}', catalog) == [1, 0]
    obl = parse_single_requirement('{"evidence_groups": [[1]]}', catalog, q_ipa, 2)
    plan = build_obligation_plan([obl])
    assert plan['obligations'][0]['id'] == 'q2'
    assert plan['obligations'][0]['dependencies'][0]['supports'][0]['memory_id'] == 'm1'


def test_cvg_bounded_completion_and_governed_main_view():
    from trace.ablations.core import CoreArm
    from trace.ablations.stale import Budgets, compile_arm, compile_stale_governed_view
    from trace.stale_type2_methods import SESSION_OBSERVATION_KEY_PREFIX, StaleMemoryItem

    h1 = 'a' * 64
    h2 = 'b' * 64
    old_item = StaleMemoryItem('obs_0', 'agent1', 0, '2026-01-01', f'{SESSION_OBSERVATION_KEY_PREFIX}0', 'old', 'add', 'User sleeps at 10:30pm.', h1)
    new_item = StaleMemoryItem('obs_5', 'agent2', 5, '2026-02-01', f'{SESSION_OBSERVATION_KEY_PREFIX}5', 'new', 'add', 'User works night shift until 1am.', h2)
    incomplete_plan = {
        'obligations': [
            {
                'id': 'q0',
                'description': 'Should I lock the gate at 10:15pm?',
                'dependencies': [{'id': 'q0_dep0', 'description': 'schedule', 'critical': True, 'supports': []}],
            }
        ]
    }
    recovered_plan = {
        'obligations': [
            {
                'id': 'q0',
                'description': 'Should I lock the gate at 10:15pm?',
                'dependencies': [
                    {
                        'id': 'q0_dep0',
                        'description': 'schedule',
                        'critical': True,
                        'supports': [{'memory_id': 'obs_5', 'quote': new_item.evidence_quote, 'span_start': 0}],
                    }
                ],
            }
        ]
    }
    prepared = {
        'uid': 'u1',
        'departure_after_session': 0,
        'items': [old_item.record(), new_item.record()],
        'plan': incomplete_plan,
        'explicit_invalidations': {},
        'implicit_invalidations': {'obs_0': 'obs_5'},
        'relevance_scores': {'obs_0': 0.9, 'obs_5': 0.8},
    }
    key = b'k' * 32
    queries = ('q0', 'q1', 'q2')

    # Full TRACE: CVG triggers bounded completion over verified sources and admits recovered view.
    trace_view = compile_arm(
        prepared,
        CoreArm.TRACE,
        Budgets(),
        key=key,
        queries=queries,
        cvg_complete_plan=lambda plan, eligible, unavail: (recovered_plan, None),
    )
    assert trace_view['cvg_triggered'] is True
    assert trace_view['cvg_remediated'] is True
    assert trace_view['cvg_fail_closed'] is False
    assert trace_view['public_source_ids'] == ['obs_5']

    # Full TRACE without recovery available: fails closed to RESET.
    fail_closed_view = compile_arm(prepared, CoreArm.TRACE, Budgets(), key=key, queries=queries)
    assert fail_closed_view['cvg_triggered'] is True
    assert fail_closed_view['cvg_fail_closed'] is True
    assert fail_closed_view['content']['workstate'] == []

    # w/o CVG: bypasses gate & completion, releases incomplete view directly.
    no_gate_view = compile_arm(
        prepared,
        CoreArm.NO_GATE,
        Budgets(),
        key=key,
        queries=queries,
        cvg_complete_plan=lambda plan, eligible, unavail: (recovered_plan, None),
    )
    assert no_gate_view['cvg_triggered'] is False
    assert no_gate_view['cvg_remediated'] is False
    assert no_gate_view['public_source_ids'] == []

    # Main STALE governed view keeps all active retrieved items and excludes superseded ones.
    governed = compile_stale_governed_view(
        uid='u1',
        items=(old_item, new_item),
        retrieved=(new_item,),
        invalid={'obs_0': 'obs_5'},
        queries=queries,
        departure_after_session=0,
    )
    assert [m.memory_id for m in governed['admitted_items']] == ['obs_5']
    assert governed['admission']['accepted'] is True


def test_canonical_model_configs_align_with_paper_table3():
    import json
    import tempfile
    from trace.providers import _resolve_generation_request_lock_path

    qwen_stale = json.loads((ROOT / 'configs/models/qwen35_122b_a10b/stale_type2.json').read_text())
    ex = qwen_stale['execution']
    assert ex['fork_arms'] == ['static_no_churn', 'restore_old', 'reset', 'memstrata', 'memtx', 'trace']
    assert ex['extraction_chunk_max_chars'] == 24000
    assert ex['extraction_max_tokens'] == 4096
    assert ex['governance_max_tokens'] == 8192
    assert ex['answer_max_tokens'] == 4096
    assert ex['judge_max_tokens'] == 3072
    assert ex['trace_dependency_mode'] == 'session_observation_two_stage_scan_v2'

    for model_dir in ('qwen35_122b_a10b', 'gemini_3_flash', 'deepseek_v4_flash_0731'):
        mb = json.loads((ROOT / f'configs/models/{model_dir}/manbench.json').read_text())
        assert mb['execution']['fork_arms'] == ['static', 'restore_old', 'reset', 'memstrata', 'memtx', 'trace']
        assert 'request_lock_path' not in mb['model']

    resolved = _resolve_generation_request_lock_path('/nonexistent_lock_dir_xyz/test.lock')
    assert resolved == str(Path(tempfile.gettempdir()) / 'test.lock')

