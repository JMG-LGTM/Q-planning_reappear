"""Episode-token decoding and task table checks for the LIBERO-X multi-task suite."""
from types import SimpleNamespace

import pytest

liberox_tasks = pytest.importorskip("scene24_qplanning.liberox_tasks")


def _cfg(seed=0):
    protocol = dict(num_initial_states=10, eval_seed_start=0, upstream_train_seed_offset=1_000_000,
                    train_seed_base=3000, train_round_stride=1000, first_collection_round=1)
    return SimpleNamespace(seed=seed, bc=SimpleNamespace(extra={"episode_protocol": protocol}),
                           eval=SimpleNamespace(start_seed=0, episodes_per_task=100),
                           self_improve=SimpleNamespace(train_episodes_per_task=100))


@pytest.mark.parametrize("task", [0, 7, 14])
def test_evaluation_tokens_cover_seed_0_9_by_init_0_9(task):
    cfg = _cfg()
    pairs = [liberox_tasks.episode_seed_pair(cfg, task * 100 + k, task) for k in range(100)]
    assert pairs == [(s, i) for s in range(10) for i in range(10)]


@pytest.mark.parametrize("task", [0, 7, 14])
@pytest.mark.parametrize("iteration,first", [(0, 4000), (1, 5000), (2, 6000)])
def test_collection_tokens_follow_round_seeds(task, iteration, first):
    cfg = _cfg()
    # self_improve.collect: seed + iteration * n * len([suite]) + 1_000_000 + task * n + j
    tokens = [cfg.seed + iteration * 100 + 1_000_000 + task * 100 + j for j in range(100)]
    pairs = [liberox_tasks.episode_seed_pair(cfg, t, task) for t in tokens]
    assert pairs == [(first + j, j % 10) for j in range(100)]


def test_tokens_of_another_task_are_rejected():
    cfg = _cfg()
    with pytest.raises(ValueError):
        liberox_tasks.episode_seed_pair(cfg, 3 * 100 + 5, 4)
    with pytest.raises(ValueError):
        liberox_tasks.episode_seed_pair(cfg, 1_000_000 + 3 * 100 + 5, 4)


def test_task_table_is_fixed():
    specs = liberox_tasks.load_task_table()
    assert len(specs) == 15
    assert specs[10].task_id.startswith("LEVEL1::EXTENSION_KITCHEN_SCENE24_")
    assert specs[14].init_sha256.startswith("d82e384b")
    assert len({s.tag for s in specs}) == 15


def test_task_selection(monkeypatch):
    specs = liberox_tasks.load_task_table()
    monkeypatch.setenv("LIBEROX_TASKS", "1,11")
    assert [s.index for s in liberox_tasks.selected_tasks(specs)] == [0, 10]
    monkeypatch.setenv("LIBEROX_TASKS", "16")
    with pytest.raises(ValueError):
        liberox_tasks.selected_tasks(specs)


def test_seedless_autoreset_is_valid_for_every_task():
    cfg = _cfg()
    assert {liberox_tasks.episode_seed_pair(cfg, None, task) for task in range(15)} == {(0, 0)}


def test_env_type_does_not_trigger_lerobot_libero_processing():
    # lerobot.envs.factory.make_env_pre_post_processors matches "libero" in env_cfg.type.
    env_cfg = liberox_tasks.LiberoX15Suite.build_config(
        SimpleNamespace(benchmark=SimpleNamespace(episode_length=1200, observation_height=256,
                                                  observation_width=256)), "liberox_15")
    assert "libero" not in env_cfg.type
