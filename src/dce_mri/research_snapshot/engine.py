# import environment packages
from hifi_bbrg import Manager, compile
from hifi_bbrg.nn import HiFiBBrgModule
from torch.utils.data import DataLoader
from torchmanager import callbacks, TestingManager
from torchmanager.data import Dataset
from torchmanager_core import devices, torch, view
from torchmanager_core.protocols import MonitorType
from torchmanager_core.typing import cast

# import project packages
import metrics
import networks
from configs import EvalConfigs, TrainingConfigs


def eval(cfgs: EvalConfigs, testing_dataset: Dataset | DataLoader) -> dict[str, float]:
    """
    Test with `configs.TestingConfigs`

    - Parameters:
        - configs: A `configs.TestingConfigs` for testing
        - testing_dataset: A `torchmanager.data.Dataset` or `torch.utils.data.DataLoader` to test with
    - Returns: A `dict` of results with name as `str` and value as `float`
    """
    # CUDNN acceleration
    if torch.cuda.is_available():
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.deterministic = False  # allows non-deterministic but faster ops
        torch.backends.cuda.matmul.allow_tf32 = True  # allows TensorFloat32 (Ampere+ GPUs)

    # initialize metrics
    def denormalize_fn(x: torch.Tensor) -> torch.Tensor:
        return (x * 0.5 + 0.5).clamp(0, 1)
    metric_fns = {
        "lpips": metrics.MultiImagesMetric(metrics.LPIPS()),
        "psnr": metrics.MultiImagesMetric(metrics.PSNR(denormalize_fn=denormalize_fn)),
        "ssim": metrics.MultiImagesMetric(metrics.SSIM(1, denormalize_fn=denormalize_fn, pixel_range=1)),
    }

    # load checkpoint
    if cfgs.model.endswith(".model"):
        # load checkpoint
        manager = Manager.from_checkpoint(cfgs.model, map_location=devices.CPU)
        manager = cast(Manager[HiFiBBrgModule], manager)
        manager.reset()

        # set metrics
        manager.metric_fns = metric_fns
    elif cfgs.model.endswith(".pth"):
        model = cast(HiFiBBrgModule, torch.load(cfgs.model, map_location=devices.CPU))
        manager = Manager(model, metrics=metric_fns)
    elif cfgs.model == "bicubic":
        model = networks.Bicubic(cfgs.group_size)
        manager = TestingManager(model, metrics=metric_fns)

    # enables return predictions
    if isinstance(manager, Manager):
        manager.raw_model.return_prediction = not cfgs.disable_fast_sampling
        manager.loss_fn = None

        # set time steps
        if cfgs.time_steps is not None:
            manager.raw_model.time_steps = cfgs.time_steps

    # evaluation
    result = manager.test(testing_dataset, sampling_images=cfgs.disable_fast_sampling, device=cfgs.devices, use_multi_gpus=cfgs.use_multi_gpus, show_verbose=cfgs.show_verbose) if isinstance(manager, Manager) else manager.test(testing_dataset, device=cfgs.devices, use_multi_gpus=cfgs.use_multi_gpus, show_verbose=cfgs.show_verbose)
    view.logger.info(", ".join([f"{k}: {v:.4f}" for k, v in result.items()]))
    return result


def train(cfgs: TrainingConfigs, training_dataset: Dataset | DataLoader, *, validation_dataset: Dataset | DataLoader | None = None) -> HiFiBBrgModule:
    """
    Train with C2B2

    - Parameters:
        - cfgs: The training configurations in `configs.TrainingConfigs`.
        - training_dataset: The training dataset in `torchmanager.data.Dataset` or `torch.utils.data.DataLoader`.
        - validation_dataset: The validation dataset in `torchmanager.data.Dataset` or `torch.utils.data.DataLoader`.
    - Returns: The trained model in `torch.nn.Module`.
    """
    # CUDNN acceleration
    if torch.cuda.is_available():
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.deterministic = False  # allows non-deterministic but faster ops
        torch.backends.cuda.matmul.allow_tf32 = True  # allows TensorFloat32 (Ampere+ GPUs)

    # compile manager
    if cfgs.ckpt_path is None:
        # assert model and discriminator are not None
        model = networks.build(2, cfgs.group_size, time_steps=cfgs.time_steps)
        print("Compiling manager...")
        manager = compile(model, lambda_adv=cfgs.lambda_adv, lambda_fidelity=cfgs.lambda_fidelity)
    else:
        # load manager from checkpoint
        print(f"Loading manager from checkpoint {cfgs.ckpt_path}...")
        manager = cast(Manager[HiFiBBrgModule], Manager.from_checkpoint(cfgs.ckpt_path))
        manager.reset()

    # initialize callbacks
    if callbacks.Experiment is NotImplemented:
        view.warnings.warn("TensorBoard is not installed, no TensorBoard callback will be used.", RuntimeWarning)
        callbacks_list: list[callbacks.Callback] = [callbacks.LastCheckpoint(manager, cfgs.output_model)]
    else:
        experiment_callback = callbacks.Experiment(cfgs.experiment, manager, monitors={"loss": MonitorType.MIN, "diffusion_loss": MonitorType.MIN})
        callbacks_list: list[callbacks.Callback] = [experiment_callback]

    # train model
    print("Training model...")
    model = manager.fit(training_dataset, epochs=cfgs.epochs, val_dataset=validation_dataset, callbacks_list=callbacks_list, device=cfgs.devices, use_multi_gpus=cfgs.use_multi_gpus, show_verbose=cfgs.show_verbose)

    # save final model
    print(f"Saving model to {cfgs.output_model}...")
    torch.save(model, cfgs.output_model)
    return model
