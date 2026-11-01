"""单教师 Rotation 策略蒸馏入口。


.venv/bin/python -m experiments.genesis.wheel_leg_infantry.tasks.rotation.distillation \
  -e rotation_distillation --terrain fort --difficulty 1 \
  --teacher-checkpoint logs/rotation_fort/version_0002/model_5999.pt
"""

import argparse
from copy import deepcopy
from pathlib import Path

import genesis as gs

from ...core.distillation_train_config import get_train_cfg
from ...core.randomization_config import add_randomization_arguments, apply_randomization_arguments
from ...terrains import TERRAIN_PRESETS, default_terrain_cfg
from ...terrains.curriculum import terrain_course_configs
from ...terrains.registry import level_catalog
from ...tools.run_utils import (
    create_or_broadcast_run_dir,
    init_distributed,
    save_run_artifacts,
    skip_duplicate_process_group_init,
)
from .config import get_cfgs
from .env import RotateEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", default="rotation_distillation")
    parser.add_argument("-B", "--num_envs", type=int, default=256)
    parser.add_argument("--max_iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--terrain", choices=TERRAIN_PRESETS, default="fort")
    parser.add_argument("--difficulty", type=int, default=1)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--log-root", default="logs")
    parser.add_argument("-v", "--vis", action="store_true")
    add_randomization_arguments(parser, evaluation=False)
    args = parser.parse_args()

    if args.num_envs < 1 or args.max_iterations < 1 or args.difficulty < 0:
        parser.error("num_envs and max_iterations must be positive; difficulty must be nonnegative")
    teacher_checkpoint = args.teacher_checkpoint.expanduser().resolve()
    if not teacher_checkpoint.is_file():
        parser.error(f"Teacher checkpoint does not exist: {teacher_checkpoint}")

    from rsl_rl.runners import DistillationRunner

    dist_info = init_distributed()
    env_cfg, obs_cfg, reward_cfg, command_cfg, curriculum_cfg = get_cfgs()
    train_cfg = get_train_cfg(args.exp_name)

    env_cfg.pop("terrain_weights", None) #因为是单教师所以固定地形，这里就先直接pop了
    env_cfg.pop("terrain_variants", None)
    for stage in curriculum_cfg.get("stages", []):
        targets = stage.get("targets", {})
        targets.pop("terrain_weights", None)
        targets.pop("terrain_variants", None)
    env_cfg["terrain"] = default_terrain_cfg(args.terrain)
    env_cfg["terrain"]["difficulty"] = args.difficulty
    env_cfg["terrain"]["level_catalog"] = level_catalog()
    terrain_course_configs(env_cfg["terrain"], curriculum_cfg)
    apply_randomization_arguments(env_cfg, obs_cfg, args)

    run_dir = create_or_broadcast_run_dir(args.log_root, args.exp_name, dist_info)
    train_cfg["run_name"] = f"{args.exp_name}/{run_dir.name}"
    configs = {
        "env_cfg": env_cfg,
        "obs_cfg": obs_cfg,
        "reward_cfg": reward_cfg,
        "command_cfg": command_cfg,
        "curriculum_cfg": curriculum_cfg,
        "train_cfg": train_cfg,
        "teacher_checkpoint": str(teacher_checkpoint),
    }
    if not dist_info["is_distributed"] or dist_info["global_rank"] == 0:
        save_run_artifacts(run_dir, configs, vars(args))

    gs.init(backend=gs.gpu, precision="32", logging_level="warning", seed=args.seed, performance_mode=True)
    env = RotateEnv(
        num_envs=args.num_envs,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        curriculum_cfg=curriculum_cfg,
        steps_per_iteration=train_cfg["num_steps_per_env"],
        show_viewer=args.vis,
    )
    with skip_duplicate_process_group_init():
        runner = DistillationRunner(env, deepcopy(train_cfg), str(run_dir), device=dist_info["device"])
    runner.load(
        str(teacher_checkpoint),
        load_cfg={"teacher": True, "iteration": False},
        strict=True,
        map_location=dist_info["device"],
    )
    print(f"[distillation] teacher: {teacher_checkpoint}; student run: {run_dir}")
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main()
