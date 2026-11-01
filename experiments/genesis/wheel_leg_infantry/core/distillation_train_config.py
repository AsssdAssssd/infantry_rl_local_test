"""Rotation 单教师蒸馏的 RSL-RL 配置。"""


def get_train_cfg(exp_name: str) -> dict:
    return {
        "algorithm": {
            "class_name": "Distillation",
            "learning_rate": 3e-4,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 1,
            "loss_type": "mse",
            "gradient_length": 1,
        },
        "teacher": {
            "class_name": "MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "distribution_cfg": {
                "class_name": "BetaDistribution",
                "action_range": (-1.0, 1.0),
            },
        },
        "student": {
            "class_name": "MLPModel",
            "hidden_dims": [256, 128],
            "activation": "elu",
            "distribution_cfg": {
                "class_name": "BetaDistribution",
                "action_range": (-1.0, 1.0),
            },
        },
        "obs_groups": {
            "teacher": ["policy"],
            "student": ["policy"],
        },
        "num_steps_per_env": 24,
        "save_interval": 100,
        "run_name": exp_name,
        "logger": "tensorboard",
    }
