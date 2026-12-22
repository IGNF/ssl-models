"""Module for experiment runs."""

from dataclasses import asdict
from functools import partial

from clearml import Task

from ssl_models import LOGGER
from ssl_models.conf.data import DataConfig
from ssl_models.conf.dataset.utils import DatasetConfig
from ssl_models.conf.model import BaselineConfig, DINOv3Config, MAEConfig
from ssl_models.conf.opt import OptFinetuneConfig, OptPosttrainConfig, OptPretrainConfig
from ssl_models.conf.run import RunConfig
from ssl_models.conf.trainer import TrainerConfig
from ssl_models.train.data import SSLDataModule
from ssl_models.train.load import build_module
from ssl_models.train.trainer import SSLTrainer


def run_experiment(
    run: RunConfig,
    opt_pretrain: OptPretrainConfig,
    opt_finetune: OptFinetuneConfig,
    opt_posttrain: OptPosttrainConfig,
    dataset: DatasetConfig,
    data: DataConfig,
    model: MAEConfig | DINOv3Config | BaselineConfig,
    trainer: TrainerConfig,
) -> None:
    """Run experiment, with arguments set up using hydra zen.

    The phases (pretraining, finetuning, post-training) are fitted in turn, on the
    same module, those with no epoch being skipped. With a loaded checkpoint
    (`run.load_ckpt_path`), only the phases after its phase (`run.load_phase`)
    run. With a resumed fit (`run.fit_ckpt_path`), the phases run from its phase
    (`run.fit_phase`), resumed from the checkpoint.
    """
    trainer_partial = partial(SSLTrainer, run=run, **vars(trainer))
    data_partial = partial(SSLDataModule, dataset=dataset, **vars(data))

    if (
        run.use_clearml
        and trainer_partial(ssl_phase="pretrain", opt=opt_pretrain).global_rank == 0
    ):
        LOGGER.info("Set up ClearML")
        config = {
            "run": vars(run),
            "opt_pretrain": vars(opt_pretrain),
            "opt_finetune": vars(opt_finetune),
            "opt_posttrain": vars(opt_posttrain),
            "dataset": asdict(dataset),
            "data": vars(data),
            "model": asdict(model),
            "trainer": vars(trainer),
        }
        if run.clearml_offline_mode:
            Task.set_offline(offline_mode=True)
        task = Task.init(
            project_name=run.clearml_project_name,
            task_name=run.exp_name,
            tags=run.clearml_tags,
        )
        task.set_parameters_as_dict(config)

    module = build_module(model, dataset, ckpt_path=run.load_ckpt_path)

    phases = ("pretrain", "finetune", "posttrain")

    def runs(phase: str) -> bool:
        """Whether a phase runs: after the phase of the loaded checkpoint, and from
        the phase of the resumed fit."""
        idx = phases.index(phase)
        return (not run.load_ckpt_path or idx > phases.index(run.load_phase)) and (
            not run.fit_ckpt_path or idx >= phases.index(run.fit_phase)
        )

    if opt_pretrain.epochs > 0 and runs("pretrain"):
        LOGGER.info("Pretrain")
        data_pretrain = data_partial(ssl_phase="pretrain", opt=opt_pretrain)
        trainer_pretrain = trainer_partial(
            ssl_phase="pretrain",
            opt=opt_pretrain,
        )
        trainer_pretrain.fit_and_test(
            model=module,
            datamodule=data_pretrain,
            ckpt_path=run.fit_ckpt_path if run.fit_phase == "pretrain" else None,
        )

    if run.export_weights:
        LOGGER.info("Export model")
        model.export()

    if opt_finetune.epochs > 0 and runs("finetune"):
        LOGGER.info("Finetune")
        data_finetune = data_partial(ssl_phase="finetune", opt=opt_finetune)
        trainer_finetune = trainer_partial(
            ssl_phase="finetune",
            opt=opt_finetune,
        )
        trainer_finetune.fit_and_test(
            model=module,
            datamodule=data_finetune,
            ckpt_path=run.fit_ckpt_path if run.fit_phase == "finetune" else None,
        )

    if opt_posttrain.epochs > 0 and runs("posttrain"):
        LOGGER.info("Posttrain")
        data_posttrain = data_partial(ssl_phase="posttrain", opt=opt_posttrain)
        trainer_posttrain = trainer_partial(
            ssl_phase="posttrain",
            opt=opt_posttrain,
        )
        trainer_posttrain.fit_and_test(
            model=module,
            datamodule=data_posttrain,
            ckpt_path=run.fit_ckpt_path if run.fit_phase == "posttrain" else None,
        )
