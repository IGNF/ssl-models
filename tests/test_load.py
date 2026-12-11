import pytest
import torch
from hydra import compose, initialize
from hydra_zen import store
from omegaconf import OmegaConf
from pytorch_lightning import Trainer

from ssl_models.conf import register_configs
from ssl_models.conf.augment import DINOv3AugmentConfig, ViewConfig
from ssl_models.conf.loss import DINOv3LossConfig
from ssl_models.conf.model import DINOv3Config, MAEConfig
from ssl_models.conf.utils import load_config
from ssl_models.train.lit_dino import LitDINOv3
from ssl_models.train.lit_mae import LitMAE
from ssl_models.train.load import build_module


@pytest.mark.parametrize(
    "model, module_class",
    [
        (MAEConfig(model_size="tiny"), LitMAE),
        (
            DINOv3Config(
                model_size="tiny",
                augment=DINOv3AugmentConfig(
                    local_view=ViewConfig(num_views=2, size_ratio=0.4375),
                ),
                loss=DINOv3LossConfig(
                    dino_prototypes=128,
                    ibot_prototypes=128,
                    head_hidden_dim=64,
                    head_bottleneck_dim=32,
                ),
            ),
            LitDINOv3,
        ),
    ],
)
def test_build_and_reload_module(model, module_class, dataset_treesat, tmp_path):
    module = build_module(model, dataset_treesat)
    assert type(module) is module_class

    ckpt_path = tmp_path / "module.ckpt"
    trainer = Trainer(logger=False, enable_checkpointing=False, accelerator="cpu")
    trainer.strategy.connect(module)
    trainer.save_checkpoint(ckpt_path)

    reloaded = build_module(model, dataset_treesat, ckpt_path=ckpt_path)
    assert type(reloaded) is module_class
    state_dict, reloaded_state_dict = module.state_dict(), reloaded.state_dict()
    assert state_dict.keys() == reloaded_state_dict.keys()
    for key, value in state_dict.items():
        assert torch.equal(value, reloaded_state_dict[key]), key


def test_load_config_roundtrip(tmp_path):
    """Configs reloaded from the resolved yaml of a run, with their overrides."""
    register_configs()
    store.add_to_hydra_store(overwrite_ok=True)
    with initialize(version_base="1.3", config_path=None):
        cfg = compose(
            "base_ssl_experiment",
            overrides=[
                "dataset=flair",
                "dataset.filter_inputs=[aerial,dem,s2]",
                "dataset.aerial.patch_size=32",
                "model=dino_model",
                "model.augment.local_view.num_views=4",
            ],
        )
    cfg_path = tmp_path / "config_resolved.yaml"
    OmegaConf.save(OmegaConf.masked_copy(cfg, ["dataset", "model"]), cfg_path)

    reloaded = load_config(cfg_path)
    dataset, model = reloaded["dataset"], reloaded["model"]
    assert list(dataset.inputs) == ["aerial", "dem", "s2"]
    assert dataset.inputs["aerial"].patch_size == 32
    assert isinstance(model, DINOv3Config)
    assert model.augment.local_view.num_views == 4
    assert model.augment.global_view == DINOv3AugmentConfig().global_view
