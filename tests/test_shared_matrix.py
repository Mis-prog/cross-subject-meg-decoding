"""Scientific invariants and a synthetic end-to-end exp10 run (no MEG downloads)."""
import copy
import json
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from scripts.exp10_shared_matrix import run_experiment as exp10
from scripts.exp10_shared_matrix.recordings import RecordingStore
from scripts.exp10_shared_matrix.subject_layer import SharedSubjectLayer
from experiments.exp12_paired_shared_matrix.scripts import run_experiment as exp12


@pytest.fixture
def protocol():
    return exp10.read_json(exp10.PROTOCOL)


@pytest.mark.parametrize('layout', ['detached', 'loose', 'packed', 'worktree'])
def test_git_head_without_git_binary(tmp_path, monkeypatch, layout):
    monkeypatch.setenv('PATH', str(tmp_path / 'no-executables'))
    checkout = tmp_path / 'lisa'
    checkout.mkdir()
    git_dir = checkout / '.git'
    refs = git_dir
    if layout == 'worktree':
        refs = tmp_path / 'metadata'
        git_dir = refs / 'worktrees' / 'worker'
        git_dir.mkdir(parents=True)
        (checkout / '.git').write_text('gitdir: ../metadata/worktrees/worker\n')
        (git_dir / 'commondir').write_text('../..\n')
    else:
        git_dir.mkdir()
    revision = 'ab' * 20
    if layout == 'detached':
        (git_dir / 'HEAD').write_text(f'{revision}\n')
    else:
        (git_dir / 'HEAD').write_text('ref: refs/heads/main\n')
        if layout == 'loose':
            branch = refs / 'refs/heads/main'
            branch.parent.mkdir(parents=True)
            branch.write_text(f'{revision}\n')
        else:
            (refs / 'packed-refs').write_text(f'# pack-refs with: peeled\n{revision} refs/heads/main\n')
    assert exp10.git_head(checkout) == revision


def test_folds_are_disjoint_and_cover_every_test_subject_once(protocol):
    specs = list(exp10.tasks(protocol).values())
    assert len(specs) == 27
    for spec in specs:
        train, val, test = [set(spec[k]) for k in ['train_subjects', 'val_subjects', 'test_subjects']]
        assert len(train) == 21 and len(val) == len(test) == 3
        assert not train & val and not train & test and not val & test
        assert train | val | test == set(range(1, 28))
    for variant in protocol['variants']:
        assert sorted(s for spec in specs if spec['variant'] == variant for s in spec['test_subjects']) == list(range(1, 28))
    broken = copy.deepcopy(protocol)
    broken['split']['folds'][1][0] = broken['split']['folds'][0][0]
    with pytest.raises(ValueError, match='partition'):
        exp10.tasks(broken)


def test_exp12_folds_cover_every_subject_in_all_three_roles():
    protocol = exp10.read_json(exp12.PROTOCOL)
    specs = exp12.tasks(protocol)
    assert set(specs) == {f'{variant}_f{fold}_s42' for fold in range(6)
                          for variant in ('individual', 'switch_p0p9')}
    for fold in range(6):
        individual = specs[f'individual_f{fold}_s42']
        switching = specs[f'switch_p0p9_f{fold}_s42']
        for role in ('train_subjects', 'val_subjects', 'test_subjects'):
            assert individual[role] == switching[role]
        assert len(individual['train_subjects']) == 18
    for role, repeats in [('train_subjects', 4), ('val_subjects', 1), ('test_subjects', 1)]:
        subjects = [subject for spec in specs.values() if spec['variant'] == 'individual' for subject in spec[role]]
        assert sorted(subjects) == sorted(list(range(1, 28)) * repeats)


def test_exp12_summary_counts_only_completed_pairs(tmp_path):
    protocol = exp10.read_json(exp12.PROTOCOL)
    pending = {}
    for name, spec in exp12.tasks(protocol).items():
        run = tmp_path / 'runs' / name
        run.mkdir(parents=True)
        checkpoint = run / 'best.pt'
        checkpoint.write_text(name)
        exp10.write_json(run / 'manifest.json', dict(protocol=protocol, task=spec, settings={}, source={}))
        exp10.write_json(run / 'done.json', dict(val_top10=0.5, val_top1=0.1))
        evaluation = tmp_path / 'eval' / name
        evaluation.mkdir(parents=True)
        top10 = 0.75 if spec['variant'] == 'switch' else 0.5
        pd.DataFrame(dict(subject_id=spec['test_subjects'], top1=0.25, top10=top10, mean_rank=5.0)).to_csv(
            evaluation / 'subjects.csv', index=False)
        done = {'checkpoint_sha256': exp10.sha256(checkpoint)}
        if spec['fold'] != 0 and spec['variant'] == 'switch':
            pending[evaluation / 'done.json'] = done
        else:
            exp10.write_json(evaluation / 'done.json', done)

    summary = tmp_path / 'summary'
    partial = exp12.summarize(protocol, tmp_path)
    assert set(partial.subject_id) == set(protocol['split']['folds'][0])
    coverage = exp10.read_json(summary / 'coverage.json')
    assert coverage['completed_fold_seeds'] == [[0, 42]] and not coverage['complete']

    for path, done in pending.items():
        exp10.write_json(path, done)
    full = exp12.summarize(protocol, tmp_path)
    assert len(full) == 54 and set(full.subject_id) == set(range(1, 28))
    assert exp10.read_json(summary / 'coverage.json')['complete']
    comparisons = pd.read_csv(summary / 'comparisons.csv')
    assert comparisons['comparison'].tolist() == ['switch-individual']
    assert comparisons['subjects'].tolist() == [27]
    assert comparisons['top10_delta'].tolist() == pytest.approx([0.25])


def test_split_excludes_held_out_people_and_audio(protocol):
    spec = next(iter(exp10.tasks(protocol).values()))
    frame = pd.DataFrame([dict(subject_id=s, story_id=story, sound_id=sound, wav_index=w)
                          for s in range(1, 28) for story, sound, w in [(0, 0, 0), (3, 4, 1)]])
    train, val = exp10.split_rows(frame, spec, [3, 4])
    assert set(train.subject_id) == set(spec['train_subjects'])
    assert set(val.subject_id) == set(spec['val_subjects'])
    assert set(train.wav_index) == {0} and set(val.wav_index) == {1}


@pytest.mark.parametrize('p', [0.0, 1.0])
def test_endpoint_routes_and_gradients(p):
    initial = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4)
    layer = SharedSubjectLayer(initial, [0, 2], p)
    x = torch.randn(3, 4, 5)
    subjects = torch.tensor([0, 2, 0])
    actual = layer(x, subjects)
    expected = torch.bmm(initial[subjects], x) if p == 1 else layer.shared @ x
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    if p == 1:
        assert layer.shared.grad is None
        assert torch.count_nonzero(layer.A.grad[1]) == 0
        assert torch.count_nonzero(layer.A.grad[[0, 2]]) > 0
    else:
        assert layer.A.grad is None
        assert torch.count_nonzero(layer.shared.grad) > 0
    assert layer.route_counts.tolist() == ([3, 0] if p == 1 else [0, 3])


def test_independent_routing_and_deterministic_unseen_evaluation():
    layer = SharedSubjectLayer(torch.ones(3, 2, 4), [0, 2], 0.5)
    with torch.no_grad():
        layer.shared.fill_(2)
    x = torch.ones(1000, 4, 3)
    subjects = torch.zeros(1000, dtype=torch.long)
    torch.manual_seed(42)
    first = layer(x, subjects)
    torch.manual_seed(42)
    second = layer(x, subjects)
    torch.testing.assert_close(first, second)
    values = first[:, 0, 0]
    assert set(values.tolist()) == {4.0, 8.0}  # per-example routing, not one route for the batch
    assert 400 < int((values == 4).sum()) < 600
    first.sum().backward()
    personal_count = int((values == 4).sum())
    torch.testing.assert_close(layer.A.grad[0], torch.full((2, 4), personal_count * 3.0))
    torch.testing.assert_close(layer.shared.grad, torch.full((2, 4), (1000 - personal_count) * 3.0))
    assert torch.count_nonzero(layer.A.grad[1:]) == 0
    with pytest.raises(ValueError, match='held-out'):
        layer(torch.ones(1, 4, 3), torch.tensor([1]))
    layer.eval()
    held_out = torch.ones(2, 4, 3)
    expected = layer.shared @ held_out
    torch.testing.assert_close(layer(held_out, torch.tensor([1, 1])), expected)
    torch.testing.assert_close(layer(held_out, torch.tensor([0, 2])), expected)
    clone = SharedSubjectLayer(torch.zeros(3, 2, 4), [0, 2], 0.5)
    clone.load_state_dict(layer.state_dict())
    clone.eval()
    torch.testing.assert_close(clone(held_out, torch.tensor([1, 1])), expected)


def test_mean_never_uses_untrained_slots():
    initial = torch.tensor([[[2.]], [[10000.]], [[4.]]])
    layer = SharedSubjectLayer(initial, [0, 2], 1, mean_at_eval=True).eval()
    torch.testing.assert_close(layer(torch.ones(1, 1, 2), torch.tensor([1])), torch.full((1, 1, 2), 3.))


@pytest.mark.parametrize('p', [-1, 2, float('nan')])
def test_invalid_probability(p):
    with pytest.raises(ValueError, match='p_personal'):
        SharedSubjectLayer(torch.ones(3, 2, 4), [0], p)


def test_recording_store_spawn_and_reopen(tmp_path):
    path = tmp_path / 'meg.npz'
    np.savez(path, first=np.arange(12).reshape(3, 4))
    store = RecordingStore(path)
    np.testing.assert_array_equal(store['first'], np.arange(12).reshape(3, 4))
    clone = pickle.loads(pickle.dumps(store))
    assert clone._archive is None and not clone._cache
    np.testing.assert_array_equal(clone['first'], store['first'])
    store.close()
    clone.close()


def test_probability_selection_uses_only_validation(tmp_path, protocol):
    protocol['routing']['p_personal'] = [0.5, 0.9]
    for name, spec in exp10.tasks(protocol).items():
        if spec['fold'] != 0:
            continue
        run = tmp_path / 'runs' / name
        run.mkdir(parents=True)
        exp10.write_json(run / 'done.json', dict(val_top10=0.5, val_top1=0.1))
    names = exp10.select_tasks(protocol, tmp_path, {0})
    assert set(names) == {'individual_f0_s42', 'shared_only_f0_s42', 'switch_p0p5_f0_s42'}
    # No test directory exists; exact ties choose the smaller p specified by the protocol.
    assert not (tmp_path / 'eval').exists()


def test_rank_rows_supports_global_validation_ids():
    class IdentityModel(torch.nn.Module):
        def forward(self, xs):
            return xs[0], xs[0]

    hidden = np.eye(12, dtype=np.float32)[:, None, :]
    recordings = {'subject01_session0_story3': hidden[5].T}
    rows = pd.DataFrame([dict(subject_id=1, session_id=0, story_id=3, sound_id=4,
                              wav_index=5, meg100_start=0, meg100_stop=1)])
    ranks = exp10.rank_rows(IdentityModel(), rows, hidden, np.arange(2, 12), recordings,
                            dict(meg_sr=100, meg_offset=0), 'cpu', 1)
    assert ranks['rank'].tolist() == [0]
    assert ranks.top1_wav_index.tolist() == [5]


@pytest.mark.skipif(not (ROOT / 'code/LISA/data/preprocessed/coords').exists(), reason='LISA assets missing')
def test_synthetic_server_pipeline(tmp_path, protocol):
    from test_full_lisa_smoke import make_canon

    canon, out = tmp_path / 'canon', tmp_path / 'out'
    make_canon(canon)
    protocol['data'].update(subjects=[1, 2, 3, 4], validation_candidates=12, test_candidates=12)
    protocol['split']['folds'] = [[2], [3], [1, 4]]
    protocol['training']['lisa_args'] += ['--n-channels-attention', '8', '--n-spatial-harmonics', '2',
                                        '--n-channels-unmix', '4', '--n-channels-block', '4',
                                        '--n-temporal-module-blocks', '1']
    path = tmp_path / 'protocol.json'
    path.write_text(json.dumps(protocol))
    runner = ROOT / 'code/scripts/exp10_shared_matrix/run_experiment.py'
    common = ['--protocol', str(path), '--canon', str(canon), '--out', str(out), '--device', 'cpu',
              '--threads', '1', '--nepoch', '1', '--batch-size', '8', '--eval-batch-size', '8']
    upstream_hash = exp10.sha256(ROOT / 'code/LISA/src/lisa/model/nn_modules.py')
    for command, options in [('train', ['--all', '--fold', '0']), ('eval', ['--all', '--fold', '0']),
                              ('summarize', []), ('train', ['--all', '--fold', '0'])]:
        result = subprocess.run([sys.executable, str(runner), command, *common, *options],
                                cwd=tmp_path, capture_output=True, text=True, timeout=180)
        assert result.returncode == 0, result.stdout + result.stderr
    assert exp10.sha256(ROOT / 'code/LISA/src/lisa/model/nn_modules.py') == upstream_hash
    for name, spec in exp10.tasks(protocol).items():
        if spec['fold'] != 0:
            continue
        run = out / 'runs' / name
        validation = pd.read_csv(run / 'validation.csv.gz')
        test = pd.read_csv(out / 'eval' / name / 'windows.csv.gz')
        assert set(validation.subject_id) == {3}
        assert set(test.subject_id) == {2}
        assert len(test) == 24 and test['rank'].between(0, 11).all()
        assert set(test.wav_index) == set(range(12))
        checkpoint = torch.load(run / 'best.pt', weights_only=False)
        original = checkpoint['model_state_dict']['spatial_module.subject_layer.A'][1].clone()
        from scripts.exp10_shared_matrix.model import build_model
        model = build_model(exp10.read_json(run / 'config.json'), spec, run / 'best.pt').eval()
        # Held-out individual slots have zero influence on new-subject predictions.
        x, subjects = torch.randn(2, 208, 300), torch.tensor([1, 1])
        with torch.no_grad():
            expected = model((x, subjects))[1]
            model.spatial_module.subject_layer.A[1].fill_(10000)
            actual = model((x, subjects))[1]
        torch.testing.assert_close(actual, expected)
        assert torch.isfinite(original).all()
    summary = pd.read_csv(out / 'summary/summary.csv')
    assert set(summary.variant) == {'individual', 'shared_only', 'switch'}
    assert not exp10.read_json(out / 'summary/coverage.json')['complete']
    # Reusing a completed directory with changed training settings is refused.
    changed = subprocess.run([sys.executable, str(runner), 'train', *common, '--nepoch', '2',
                              '--task', 'switch_p0p9_f0_s42'], capture_output=True, text=True, timeout=30)
    assert changed.returncode != 0 and 'provenance/settings changed' in changed.stderr


def test_gradient_reversal_flips_encoder_gradient_only():
    from scripts.exp10_shared_matrix.model import SubjectAdversary

    torch.manual_seed(0)
    head = SubjectAdversary(3, 4, 10.0)
    z = torch.randn(5, 3, 7)
    targets = torch.tensor([0, 1, 2, 3, 0])
    grads, weight_grads = {}, {}
    for strength in (0.0, 0.5, 1.0):
        head.zero_grad()
        source = z.clone().requires_grad_()
        logits = head(source, strength)
        assert logits.shape == (5, 4)
        torch.nn.functional.cross_entropy(logits, targets).backward()
        grads[strength], weight_grads[strength] = source.grad.clone(), head.weight.grad.clone()
    assert torch.count_nonzero(grads[0.0]) == 0
    torch.testing.assert_close(grads[1.0], 2 * grads[0.5])
    # Same classifier without the reversal: the encoder gradient is minus strength times it.
    plain_source = z.clone().requires_grad_()
    plain_logits = head.scale * torch.nn.functional.linear(
        head.features(plain_source), torch.nn.functional.normalize(head.weight, dim=1))
    plain = torch.autograd.grad(torch.nn.functional.cross_entropy(plain_logits, targets),
                                plain_source)[0]
    assert torch.count_nonzero(plain) > 0
    torch.testing.assert_close(grads[0.5], -0.5 * plain)
    torch.testing.assert_close(grads[1.0], -plain)
    torch.testing.assert_close(weight_grads[0.0], weight_grads[0.5])
    torch.testing.assert_close(weight_grads[0.5], weight_grads[1.0])


def test_subject_adversary_ignores_scale_and_bounds_logits():
    from scripts.exp10_shared_matrix.model import SubjectAdversary

    torch.manual_seed(0)
    head = SubjectAdversary(3, 4, 10.0)
    z = torch.randn(6, 3, 9)
    logits = head(z, 0.5)
    torch.testing.assert_close(head(100 * z, 0.5), logits)
    torch.testing.assert_close(head(0.01 * z, 0.5), logits)
    assert logits.abs().max() <= 10 + 1e-5
    with torch.no_grad():
        head.weight.mul_(7)
    torch.testing.assert_close(head(z, 0.5), logits)
    with pytest.raises(ValueError, match='scale'):
        SubjectAdversary(3, 4, 0)


def test_adversarial_step_caps_reversed_gradient_per_group():
    from scripts.exp10_shared_matrix.model import GradientReversal

    torch.manual_seed(0)
    x, labels = torch.randn(8, 3), torch.arange(8) % 2
    enc, head = torch.nn.Linear(3, 2, bias=False), torch.nn.Linear(2, 2, bias=False)
    weight = list(enc.parameters())

    def forwards(strength, scale):
        features = enc(x)
        task = torch.nn.functional.mse_loss(features, torch.zeros_like(features))
        adversary = scale * torch.nn.functional.cross_entropy(head(GradientReversal.apply(features, strength)),
                                                             labels)
        return task, adversary

    def reset():
        enc.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)

    # Strong adversary: the reversed gradient is capped at the task gradient norm of the group.
    reset()
    task, adversary = forwards(1.0, 50.0)
    raw, capped = exp10.adversarial_step([weight], adversary, task)
    task_ref, adversary_ref = forwards(1.0, 50.0)
    g_task = torch.autograd.grad(task_ref, weight, retain_graph=True)[0]
    g_adv = torch.autograd.grad(adversary_ref, weight)[0]
    assert g_adv.norm() > 5 * g_task.norm() and raw == pytest.approx(g_adv.norm() / g_task.norm()) \
        and capped == pytest.approx(1.0)
    torch.testing.assert_close(enc.weight.grad, g_task + g_adv * (g_task.norm() / g_adv.norm()))
    # The classifier keeps its normal gradient from the adversary loss alone.
    torch.testing.assert_close(head.weight.grad, torch.autograd.grad(forwards(1.0, 50.0)[1], head.weight)[0])

    # Weak adversary passes unchanged.
    reset()
    task, adversary = forwards(1.0, 1e-4)
    raw, capped = exp10.adversarial_step([weight], adversary, task)
    task_ref, adversary_ref = forwards(1.0, 1e-4)
    g_task = torch.autograd.grad(task_ref, weight, retain_graph=True)[0]
    g_adv = torch.autograd.grad(adversary_ref, weight)[0]
    assert raw < 1 and capped == pytest.approx(raw)
    torch.testing.assert_close(enc.weight.grad, g_task + g_adv)

    # Zero reversal strength reproduces the plain task step.
    reset()
    task, adversary = forwards(0.0, 50.0)
    assert exp10.adversarial_step([weight], adversary, task) == (0.0, 0.0)
    torch.testing.assert_close(enc.weight.grad, torch.autograd.grad(forwards(0.0, 50.0)[0], weight)[0])

    # Groups are capped independently: the strong one is cut, the weak one passes unchanged.
    enc2 = torch.nn.Linear(3, 2, bias=False)
    groups = [weight, list(enc2.parameters())]

    def two_groups(strength):
        a, b = enc(x), enc2(x)
        task = torch.nn.functional.mse_loss(a, torch.zeros_like(a)) + torch.nn.functional.mse_loss(b, torch.zeros_like(b))
        adversary = 50 * torch.nn.functional.cross_entropy(head(GradientReversal.apply(a, strength)), labels) \
            + 1e-4 * torch.nn.functional.cross_entropy(head(GradientReversal.apply(b, strength)), labels)
        return task, adversary

    reset()
    enc2.zero_grad(set_to_none=True)
    task, adversary = two_groups(1.0)
    raw, capped = exp10.adversarial_step(groups, adversary, task)
    task_ref, adversary_ref = two_groups(1.0)
    g_task = [torch.autograd.grad(task_ref, group, retain_graph=True)[0] for group in groups]
    g_adv = [torch.autograd.grad(adversary_ref, group, retain_graph=(i == 0))[0] for i, group in enumerate(groups)]
    assert g_adv[0].norm() > 5 * g_task[0].norm() and g_adv[1].norm() < g_task[1].norm()
    torch.testing.assert_close(enc.weight.grad, g_task[0] + g_adv[0] * (g_task[0].norm() / g_adv[0].norm()))
    torch.testing.assert_close(enc2.weight.grad, g_task[1] + g_adv[1])
    total = g_task[0].norm() + g_task[1].norm()
    assert raw == pytest.approx(float((g_adv[0].norm() + g_adv[1].norm()) / total))
    assert capped == pytest.approx(float((g_task[0].norm() + g_adv[1].norm()) / total))


def test_subject_adversary_tasks_and_validation(protocol):
    plain = exp10.tasks(protocol)
    assert not any('grl' in name for name in plain)
    assert all('grl_lambda' not in spec for spec in plain.values())
    protocol['training']['subject_adversary'] = dict(grl_lambda=[0, 0.1], ramp_epochs=2, classifier_scale=10)
    adversarial = exp10.tasks(protocol)
    # Configured lambdas replace the plain tasks: grl0 is the matched control.
    expected = {f'{n.rsplit("_f", 1)[0]}_grl{tag}_f{n.rsplit("_f", 1)[1]}'
                for n in plain for tag in ('0', '0p1')}
    assert set(adversarial) == expected and not set(adversarial) & set(plain)
    spec = adversarial['shared_only_grl0p1_f0_s42']
    assert spec['grl_lambda'] == 0.1 and spec['grl_ramp_epochs'] == 2 and spec['p_personal'] == 0
    assert spec['adv_scale'] == 10
    assert spec['train_subjects'] == plain['shared_only_f0_s42']['train_subjects']
    assert exp10.grl_strength(dict(grl_lambda=0.6, grl_ramp_epochs=3), 0) == pytest.approx(0.2)
    assert exp10.grl_strength(dict(grl_lambda=0.6, grl_ramp_epochs=3), 2) == pytest.approx(0.6)
    assert exp10.grl_strength(dict(grl_lambda=0.6, grl_ramp_epochs=3), 7) == pytest.approx(0.6)
    assert exp10.grl_strength(dict(grl_lambda=0.6, grl_ramp_epochs=0), 0) == pytest.approx(0.6)
    for bad in [dict(grl_lambda=-1), dict(grl_lambda=float('nan')), dict(grl_lambda=[0.1, 0.1]),
                dict(grl_lambda=[True]), dict(grl_lambda=0.1), dict(grl_lambda=[0.1], ramp_epochs=-1),
                dict(grl_lambda=[0.1], ramp_epochs=1.5), dict(grl_lambda=[0.1], ramp_epochs=2),
                dict(grl_lambda=[0.1], ramp_epochs=2, classifier_scale=0),
                dict(grl_lambda=[0.1], ramp_epochs=2, classifier_scale=-1),
                dict(grl_lambda=[0.1], ramp_epochs=2, classifier_scale=float('nan')),
                dict(grl_lambda=[0.1], ramp_epochs=2, classifier_scale=True)]:
        protocol['training']['subject_adversary'] = bad
        with pytest.raises(ValueError, match='subject_adversary'):
            exp10.tasks(protocol)


@pytest.mark.skipif(not (ROOT / 'code/LISA/data/preprocessed/coords').exists(), reason='LISA assets missing')
def test_synthetic_training_with_subject_adversary(tmp_path, protocol):
    from test_full_lisa_smoke import make_canon
    from scripts.exp10_shared_matrix.model import build_model

    canon, out = tmp_path / 'canon', tmp_path / 'out'
    make_canon(canon)
    protocol['data'].update(subjects=[1, 2, 3, 4], validation_candidates=12, test_candidates=12)
    protocol['split']['folds'] = [[2], [3], [1, 4]]
    protocol['training'].update(nepoch=2, batch_size=8, eval_batch_size=8, workers=0,
                                subject_adversary=dict(grl_lambda=[0.5], ramp_epochs=2, classifier_scale=10))
    protocol['training']['lisa_args'] += ['--n-channels-attention', '8', '--n-spatial-harmonics', '2',
                                         '--n-channels-unmix', '4', '--n-channels-block', '4',
                                         '--n-temporal-module-blocks', '1']
    torch.set_num_threads(1)
    spec = exp10.tasks(protocol)['shared_only_grl0p5_f0_s42']
    exp10.train_task('shared_only_grl0p5_f0_s42', spec, protocol, canon, out, 'cpu',
                     dict(nepoch=2, batch_size=8, eval_batch_size=8, workers=0))
    run = out / 'runs/shared_only_grl0p5_f0_s42'
    metrics = pd.read_csv(run / 'metrics.csv')
    assert metrics.grl_strength.tolist() == pytest.approx([0.25, 0.5])
    assert metrics.adv_loss.notna().all() and metrics.adv_acc.between(0, 1).all()
    assert metrics.adv_grad_raw.notna().all() and metrics.adv_grad_capped.between(0, 1).all()
    assert (metrics.subject_matrix_norm > 0).all()
    checkpoint = torch.load(run / 'best.pt', weights_only=False)
    assert 'spatial_module.subject_layer.A' in checkpoint['model_state_dict']
    model = build_model(exp10.read_json(run / 'config.json'), spec, run / 'best.pt').eval()
    assert not any('SubjectAdversary' in type(m).__name__ for m in model.modules())
    exp10.evaluate_task('shared_only_grl0p5_f0_s42', spec, protocol, canon, out, 'cpu', 8)
    assert (out / 'eval/shared_only_grl0p5_f0_s42/subjects.csv').exists()


EXP14 = ROOT / 'experiments/exp14_subject_adversary'


def test_exp14_protocol_tasks_follow_exp13_folds():
    protocol = exp10.read_json(EXP14 / 'protocol_v2.json')
    reference = exp10.read_json(ROOT / 'experiments/exp13_shared_only/protocol.json')
    assert protocol['split'] == reference['split'] and protocol['seeds'] == reference['seeds']
    assert {k: v for k, v in protocol['data'].items() if k != 'preprocessing'} == \
        {k: v for k, v in reference['data'].items() if k != 'preprocessing'}
    all_tasks = exp10.tasks(protocol)
    assert set(protocol['requested_variants']) == {'individual', 'shared_only'}
    # The protocol must still declare all three variants; only the requested ones are run.
    assert {n for n, s in all_tasks.items() if s['fold'] == 0} == {
        f'{v}_grl{l}_f0_s42' for v in ['individual', 'shared_only', 'switch_p0p9'] for l in ['0', '0p1']}
    for name, spec in all_tasks.items():
        base = name.split('_grl')[0]
        assert spec['variant'] == ('switch' if base.startswith('switch') else base)
        assert spec['p_personal'] == {'individual': 1, 'shared_only': 0, 'switch_p0p9': 0.9}[base]
        assert spec['grl_lambda'] == (0.1 if name.split('_grl')[1].startswith('0p1') else 0)
        assert spec['grl_ramp_epochs'] == 2 and spec['adv_scale'] == protocol['training']['subject_adversary']['classifier_scale']
    assert {s['fold'] for s in all_tasks.values()} == set(range(6))


def test_exp14_paired_comparison_on_known_deltas(tmp_path):
    protocol = exp10.read_json(EXP14 / 'protocol_v2.json')
    specs = exp10.tasks(protocol)
    rng, base = np.random.default_rng(0), {}
    roots = {'exp14': tmp_path / 'exp14', 'exp12': tmp_path / 'exp12', 'exp13': tmp_path / 'exp13'}
    # The individual conditions lack fold 2: their comparisons must report fold 0 only.
    layout = {'exp14': [('individual_grl0', [0]), ('individual_grl0p1', [0]), ('shared_only_grl0', [0, 2]),
                        ('shared_only_grl0p1', [0, 2])],
              'exp12': [('individual', [0, 1, 2])], 'exp13': [('shared_only', [0, 1, 2])]}

    def value(series, condition, key):
        shift = {'exp12:individual': -0.5, 'exp13:shared_only': 0.25}.get(f'{series}:{condition}')
        column = int(condition.startswith('shared_only'))
        result = base.setdefault(key, rng.uniform(0.2, 0.5, 2))[column]
        if condition.endswith('_grl0p1'):
            result += {0: 2.0, 1: -1.0}[column] / 100
        return result + (shift or 0) / 100

    reference_specs = exp10.tasks(exp10.read_json(ROOT / 'experiments/exp13_shared_only/protocol.json'))
    for name, entries in layout.items():
        for condition, folds in entries:
            for fold in folds:
                task = f'{condition}_f{fold}_s42'
                pool = specs if name == 'exp14' else reference_specs
                target = roots[name] / 'eval' / task
                target.mkdir(parents=True)
                rows = [dict(subject_id=s, top1=v / 5, top10=v, mean_rank=50, windows=1005)
                        for s in sorted(pool[task]['test_subjects']) for v in [value(name, condition, (s, fold))]]
                pd.DataFrame(rows).to_csv(target / 'subjects.csv', index=False)
                exp10.write_json(target / 'done.json', dict(task=specs.get(task, {}), checkpoint_sha256='x'))
    script = EXP14 / 'scripts/paired_comparison.py'
    result = subprocess.run([sys.executable, str(script), '--protocol', str(EXP14 / 'protocol_v2.json'),
                             '--out', str(roots['exp14']), '--reference', f"exp12={roots['exp12']}",
                             '--reference', f"exp13={roots['exp13']}", '--results', str(tmp_path / 'results')],
                            cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    text = (tmp_path / 'results/paired_comparisons.md').read_text().splitlines()[2:]
    got = {cells[0]: cells for cells in ([c.strip() for c in line.strip('|').split('|')] for line in text)}
    assert {cells[0]: cells[1] for cells in got.values()} == {
        'individual_grl0p1 - individual_grl0': 'primary', 'shared_only_grl0p1 - shared_only_grl0': 'secondary',
        'individual_grl0 - exp12:individual': 'reference', 'shared_only_grl0 - exp13:shared_only': 'reference'}
    expected = {'individual_grl0p1 - individual_grl0': (2.0, [0]), 'shared_only_grl0p1 - shared_only_grl0': (-1.0, [0, 2]),
                'individual_grl0 - exp12:individual': (0.5, [0]), 'shared_only_grl0 - exp13:shared_only': (-0.25, [0, 2])}
    for name, (delta, folds) in expected.items():
        cells = got[name]
        assert float(cells[4]) == pytest.approx(delta, abs=0.011)  # mean_delta_pp, printed with two decimals
        condition = name.split(' - ')[0].split(':')[-1]
        subjects = sum(len(specs[f'{condition}_f{f}_s42']['test_subjects']) for f in folds)
        assert int(cells[2]) == subjects and int(cells[7]) == (subjects if delta > 0 else 0)
        assert cells[3] == repr(folds)
    assert (tmp_path / 'results/paired_top10_per_subject.md').exists()
