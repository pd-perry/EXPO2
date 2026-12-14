from ml_collections.config_dict import config_dict

from configs import expo_config


def get_config():
    config = expo_config.get_config()
    config.model_cls = "EXPO2Learner"
    config.E = 1
    config.num_edit_policies = 3
    config.edit_action_scales = (0.05, 0.05, 0.05)
    config.selection_mode = "own_reuse"
    config.rollout_num_min_qs = config_dict.placeholder(int)  # Defaults to num_min_qs.
    for name in ("temp_lr", "init_temperature", "target_entropy", "backup_entropy", "entropy_scale", "edit_action_scale"):
        del config[name]
    return config
