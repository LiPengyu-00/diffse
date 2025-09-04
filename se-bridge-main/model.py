
import time
import warnings
import torch
torch.set_float32_matmul_precision('high')
import pytorch_lightning as pl
from backbones import BackboneRegistry
from util.inference import evaluate_model
from util.other import pad_spec
import math
from torchmetrics import MeanMetric    
import copy
import torch.nn as nn

class Consistency_BB_Model(pl.LightningModule):
    @staticmethod
    def add_argparse_args(parser):
        parser.add_argument("--lr", type=float, default=1e-4, help="The learning rate (1e-4 by default)")
        parser.add_argument("--initial_ema_decay", type=float, default=0.999, help="The parameter EMA decay constant (0.999 by default)")
        parser.add_argument("--num_eval_files", type=int, default=20, help="Number of files for speech enhancement performance evaluation during training. Pass 0 to turn off (no checkpoints based on evaluation metrics will be generated).")
        return parser
        
    def __init__(
        self,
        backbone, 
        lr=1e-4, 
        loss_type = "mse",
        initial_ema_decay= 0.9, 
        time_min: float = 0.001,
        time_max: float = 0.999,   
        num_eval_files=20, 
        data_module_cls=None,
        fixed_bins = False,
        bins_min: int = 2,
        bins_max: int = 30, 
        data_std: float = 0.5,
        bins_rho: float = 7,
        **kwargs
    ):
        """
        Create a new ScoreModel.

        Args:
            backbone: Backbone DNN that serves as a score-based model.
            sde: The SDE that defines the diffusion process.
            lr: The learning rate of the optimizer. (1e-4 by default).
            ema_decay: The decay constant of the parameter EMA (0.999 by default).
            time_min: The minimum time to practically run for to avoid issues very close to zero (1e-5 by default).
            loss_type: The type of loss to use (wrt. noise z/std). Options are 'mse' (default), 'mae'
        """
        
        super().__init__()
        # Initialize Backbone DNN
        dnn_cls = BackboneRegistry.get_by_name(backbone)
        self.dnn = dnn_cls(**kwargs)
        # self.dnn = torch.compile(dnn_cls(**kwargs))
        self.lr = lr
        self.loss_type = loss_type
        self.initial_ema_decay = initial_ema_decay
        self.ema = copy.deepcopy(self.dnn)
        self.ema.requires_grad_(False)
        # self._error_loading_ema = False
        self.num_eval_files = num_eval_files
        # self.lpips = lpips.LPIPS(net='alex').cuda()
        self._loss_tracker = MeanMetric()
        self._bins_tracker = MeanMetric()
        self._ema_decay_tracker = MeanMetric()
        self.save_hyperparameters(ignore=['no_wandb','loss_fn'])
        self.data_module = data_module_cls(**kwargs, gpu=kwargs.get('gpus', 0) > 0)
        self.data_std = data_std
        self.time_min = time_min
        self.time_max = time_max
        self.fixed_bins = fixed_bins
        self.bins_min = bins_min
        self.bins_max = bins_max
        self.bins_rho = bins_rho

    @torch.no_grad()   # 更新theta-
    def ema_update(self):
        param = [p.data for p in self.dnn.parameters()]
        param_ema = [p.data for p in self.ema.parameters()]
        # beta * v_(t-1) + (1 - beta) theta_t
        torch._foreach_mul_(param_ema, self.ema_decay)
        torch._foreach_add_(param_ema, param, alpha=1 - self.ema_decay)
        self._ema_decay_tracker(self.ema_decay)
        self.log(
            "ema_decay",
            self._ema_decay_tracker,
            on_step=True,
            on_epoch=False,
            logger=True
        )

    @property
    def ema_decay(self):
        # u(k)  
        # bins_min表示最小最小的N，self.bins表示当前离散化的步数，self.bins_max表示最大的离散化步数
        if self.fixed_bins:
            return self.initial_ema_decay
        return math.exp(self.bins_min * math.log(self.initial_ema_decay) / self.bins)

    @property
    def bins(self) -> int:
        if self.fixed_bins:
            return self.bins_max
        # N(k)
        return math.ceil(
            math.sqrt(
                self.trainer.global_step   #当前的步数
                / self.trainer.estimated_stepping_batches #训练所需要的总步数
                * (self.bins_max**2 - self.bins_min**2)
                + self.bins_min**2
            )
        )
    
    def configure_optimizers(self):
        # in consistency models
        #optimizer = torch.optim.RAdam(self.parameters(), lr=self.lr) 
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer

    def optimizer_step(self, *args, **kwargs):
        # Method overridden so that the EMA params are updated after each optimizer step
        super().optimizer_step(*args, **kwargs) #更新theta
        self.ema_update()  #更新theta-

    # on_load_checkpoint / on_save_checkpoint needed for EMA storing/loading
    # def on_load_checkpoint(self, checkpoint):
    #     ema = checkpoint.get('ema', None)
    #     if ema is not None:
    #         self.ema.load_state_dict(checkpoint['ema'])
    #     else:
    #         self._error_loading_ema = True
    #         warnings.warn("EMA state_dict not found in checkpoint!")

    # def on_save_checkpoint(self, checkpoint):
    #     checkpoint['ema'] = self.ema.state_dict()

    def train(self, mode):
        res = super().train(mode)  # call the standard `train` method with the given mode
        return res

    def eval(self):
        return self.train(False)

    def _step(self, batch, batch_idx):
        x, y = batch
        z = torch.randn_like(x)
        _bins = self.bins
        timesteps = torch.randint(0,_bins - 1, (x.shape[0],),device=x.device).long() #i，调试这里，查看确定值
        current_times = self.timesteps_to_times(timesteps, _bins)
         # t_(i+1)
        next_times = self.timesteps_to_times(timesteps + 1, _bins)
        x_current = self.time_states(x,y,z,current_times)
        x_next = self.time_states(x,y,z,next_times)
        with torch.no_grad():
            target = self._forward(
            self.ema,
            x_current,
            y,
            current_times
            )
            # assert not torch.any(torch.isnan(target))
        # consistency loss
        loss = self._loss(self(x_next, y, next_times) - target)
        # 测试lpips loss的有效性，这里我先设置N=2
        #loss = self._lpips_loss(self(x_next, y, next_times),target)
        self._loss_tracker(loss)
        self.log(
            "loss",
            self._loss_tracker,
            on_step=True,
            on_epoch=False,
            logger=True
        )

        self._bins_tracker(_bins)
        self.log(
            "bins",
            self._bins_tracker,
            on_step=True,
            on_epoch=False,
            logger=True
        )
        self.log(
            "lr",
            self.lr,
            on_step=True,
            on_epoch=False,
            logger=True
        )
        return loss
    
    # def  _lpips_loss(self,inputa,inputb):
    #     x = torch.cat((inputa.real, inputa.imag,torch.zeros_like(inputa.imag)),dim=1)
    #     y = torch.cat((inputb.real, inputb.imag,torch.zeros_like(inputb.imag)),dim=1)
    #     return self.lpips(x,y)
    
    def _loss(self, err):
        if self.loss_type == 'mse':
            losses = torch.square(err.abs())
        elif self.loss_type == 'mae':
            losses = err.abs()
        # taken from reduce_op function: sum over channels and position and mean over batch dim
        # presumably only important for absolute loss number, not for gradients
        loss = torch.mean(0.5*torch.sum(losses.reshape(losses.shape[0], -1), dim=-1))
        return loss
    
    def time_states(self, x, y,z,t):
        # mean = y * t + x * (1 - t)
        mean = self.spec_time_product(y,t) + self.spec_time_product(x,1-t)
        # var = t * torch.sqrt(2 * (1 - t)) * z   -2 (-t^2 + t^3)
        #var = self.spec_time_product(z, t * torch.sqrt(2 * (1 - t)))
        #2 (-1 + t) (-I \[Pi] (-1 + t) - t + (-1 + t) Log[-1 + t])
        # 直接去掉g(t)
        var = t * (1-t)
        #var = -2 * (t-1) * (t * torch.log(1-t) + 1j * torch.pi * (1+t))
        return mean + self.spec_time_product(z,torch.sqrt(var)) 
    
    def timesteps_to_times(self, timesteps: torch.LongTensor, bins: int):
        #这个方法是将时间点i=1,2,3,4,...,N 转变为t_i 
        return (
            (   
                self.time_min ** (1 / self.bins_rho)
                + timesteps
                / (bins - 1)
                * (
                    self.time_max ** (1 / self.bins_rho)
                    - self.time_min ** (1 / self.bins_rho)
                )
            )
            .pow(self.bins_rho)
            .clamp(0, self.time_max)
        )
    
    @staticmethod
    def spec_time_product(spec: torch.Tensor, times: torch.Tensor):
        return torch.einsum("bchw,b -> bchw", spec, times)
    
    
    def training_step(self, batch, batch_idx):
        loss = self._step(batch, batch_idx)
        self.log('train_loss', loss, on_step=True, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._step(batch, batch_idx)
        self.log('valid_loss', loss, on_step=False, on_epoch=True, sync_dist=True)
        # Evaluate speech enhancement performance
        if batch_idx == 0 and self.num_eval_files != 0:
            pesq, si_sdr, estoi = evaluate_model(self, self.num_eval_files)
            self.log('pesq', pesq, on_step=False, on_epoch=True,sync_dist=True)
            self.log('si_sdr',si_sdr, on_step=False, on_epoch=True,sync_dist=True)
            self.log('estoi', estoi, on_step=False, on_epoch=True,sync_dist=True)
        return loss
    
    
    def _forward(self,model,x,y,t):
        # x_t,y,t_current
        skip_coef = self.data_std**2 / (
            (t - self.time_min).pow(2) + self.data_std**2
        )
        out_coef = self.data_std * (t-self.time_min) / (t.pow(2) + self.data_std**2).pow(0.5)
        
        dnn_input = torch.cat([x, y], dim=1)
        
        out = model(dnn_input,t)
        out = self.spec_time_product(
            x,
            skip_coef,
        ) + self.spec_time_product(
            out,
            out_coef,
        )
        return out
    
    def forward(self,x,y,t):
        return self._forward(self.dnn,x,y,t)

    def to(self, *args, **kwargs):
        """Override PyTorch .to() to also transfer the EMA of the model weights"""
        self.ema.to(*args, **kwargs)
        return super().to(*args, **kwargs)

    def train_dataloader(self):
        return self.data_module.train_dataloader()

    def val_dataloader(self):
        return self.data_module.val_dataloader()

    def test_dataloader(self):
        return self.data_module.test_dataloader()

    def setup(self, stage=None):
        return self.data_module.setup(stage=stage)

    def to_audio(self, spec, length=None):
        return self._istft(self._backward_transform(spec), length)

    def _forward_transform(self, spec):
        return self.data_module.spec_fwd(spec)

    def _backward_transform(self, spec):
        return self.data_module.spec_back(spec)

    def _stft(self, sig):
        return self.data_module.stft(sig)

    def _istft(self, spec, length=None):
        return self.data_module.istft(spec, length)
    
    
    @torch.no_grad()
    def enhance(self, y,steps: int = 1, use_ema: bool = False):
        sr=16000
        start = time.time()
        T_orig = y.size(1) 
        norm_factor = y.abs().max().item()
        y = y / norm_factor
        Y = torch.unsqueeze(self._forward_transform(self._stft(y.cuda())), 0)
        Y = pad_spec(Y)
        t = torch.tensor([self.time_max], device=self.device)
        pred = self._forward(self.dnn,Y,Y,t)
        # 单次采样
        if steps <= 1:
            x_hat = self.to_audio(pred.squeeze(), T_orig) 
            x_hat = x_hat * norm_factor
            x_hat = x_hat.cpu().numpy()
            end = time.time()
            rtf = (end-start)/(len(x_hat)/sr)
            return x_hat,rtf
        
        # 多次采样
        _timesteps = list(
            reversed(range(0, self.bins_max, self.bins_max // steps - 1))
        )[1:]
        _timesteps = [t + self.bins_max // ((steps - 1) * 2) for t in _timesteps]
        times = self.timesteps_to_times(
            torch.tensor(_timesteps, device=self.device), bins=self.bins_max
        )
        
        x = pred
        for t in times:
            noise = torch.randn_like(pred)
            # x = x + math.sqrt(t.item() ** 2 - self.time_min**2) * noise
            x = Y * t + (1 - t) * (x - Y * self.time_min) / (1 - self.time_min) + torch.sqrt((1 - self.time_min) ** 2 * t * (1 - t) - (1 - t) ** 2 * self.time_min * (1 - self.time_min)) * noise / (1 - self.time_min)
            x = self._forward(self.model_ema if use_ema else self.dnn,x,Y,t[None])
            
        x_hat = self.to_audio(x.squeeze(), T_orig) 
        x_hat = x_hat * norm_factor
        x_hat = x_hat.cpu().numpy()
        end = time.time()
        rtf = (end-start)/(len(x_hat)/sr)
        return x_hat,rtf

