"""Experiment conf."""  # noqa: EXE002

from hydra_zen import MISSING, builds, store

from ssl_models.run_experiment import run_experiment

Experiment = builds(
    run_experiment,
    populate_full_signature=True,
    hydra_defaults=[
        "_self_",
        {"run": "default_run"},
        {"opt_pretrain": "default_pretrain"},
        {"opt_finetune": "default_finetune"},
        {"opt_posttrain": "default_posttrain"},
        {"dataset": MISSING},
        {"data": "default_data"},
        {"model": MISSING},
        {"trainer": "default_trainer"},
    ],
    run=MISSING,
    opt_pretrain=MISSING,
    opt_finetune=MISSING,
    opt_posttrain=MISSING,
    dataset=MISSING,
    data=MISSING,
    model=MISSING,
    trainer=MISSING,
)
store(Experiment, name="base_ssl_experiment")
