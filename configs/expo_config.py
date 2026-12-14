import ml_collections
from ml_collections.config_dict import config_dict


def get_config():
    config = ml_collections.ConfigDict()

    config.critic_lr = 3e-4
    config.hidden_dims = (256, 256, 256)
    config.discount = 0.99
    config.tau = 0.005
    config.temp_lr = 3e-4
    config.init_temperature = 1.0
    config.target_entropy = config_dict.placeholder(float)
    config.backup_entropy = True
    config.critic_weight_decay = config_dict.placeholder(float)


    config.model_cls = "EXPOLearner"


    config.num_qs = 10
    config.num_min_qs = 2
    config.critic_layer_norm=True

    config.adjust_target_entropy = False

    config.N = 32
    config.edit_utd_ratio = 1
    config.entropy_scale = 1.0
    config.edit_action_scale = 1.0
    config.actor_drop = 0.0
    config.d_actor_drop = 0.0
    config.actor_lr = 3e-4
    config.actor_hidden_dim = 256
    config.actor_num_blocks = 3
    config.base_policy_type = "ddpm"  # "ddpm" or "ocbench_fbc".
    config.decay_steps = int(3e6)
    config.actor_dataset_weight = 1.0
    config.batch_split = 1
    config.T = 10

    return config
