# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# This file is an extension of the reference implementation to allow
# experimentation with different weight decay application points.

from typing import Tuple, Union, Optional, Iterable, Dict, Callable, Any
from typing_extensions import TypeAlias
import torch
import torch.optim
try:
    from torch.optim.optimizer import ParamsT
except ImportError:
    ParamsT : TypeAlias = Union[Iterable[torch.Tensor], Iterable[Dict[str, Any]]]
import math

class AdamWScheduleFreeVariants(torch.optim.Optimizer):
    r"""
    Schedule-Free AdamW with Variant Weight Decay Application.

    This version allows applying weight decay on different internal sequences
    of the optimizer for research and comparison purposes.

    The optimizer requires that .train() and .eval() be called before the

    beginning of training and evaluation respectively.

    Arguments:
        params (iterable):
            Iterable of parameters to optimize or dicts defining
            parameter groups.
        lr (float):
            Learning rate parameter (default 0.0025)
        betas (Tuple[float, float], optional): coefficients used for computing
            running averages of gradient and its square (default: (0.9, 0.999)).
        eps (float):
            Term added to the denominator outside of the root operation to
            improve numerical stability. (default: 1e-8).
        weight_decay (float):
            Weight decay, i.e. a L2 penalty (default: 0).
        warmup_steps (int): Enables a linear learning rate warmup (default 0).
        decay_on (str): Specifies where to apply weight decay.
            'y': (Baseline) Apply decay on y_t.
            'z': (Control) Apply decay on z_t.
            'x': Apply decay on the averaged sequence x_t.
            'ema_z': Apply decay on an EMA of z_t.
            (default: 'y')
        ema_gamma (float): The gamma for the EMA of z when decay_on='ema_z'.
            (default: 0.99)
        r (float): Use polynomial weighting in the average
            with power r (default 0).
        weight_lr_power (float): During warmup, the weights in the average will
            be equal to lr raised to this power. Set to 0 for no weighting
            (default 2.0).
    """
    def __init__(self,
                 params: ParamsT,
                 lr: Union[float, torch.Tensor] = 0.0025,
                 betas: Tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8,
                 weight_decay: float = 0,
                 warmup_steps: int = 0,
                 decay_on: str = 'y',
                 ema_gamma: float = 0.99,
                 r: float = 0,
                 weight_lr_power: float = 2,
                 foreach: Optional[bool] = False, # Ignored
                 ):

        if decay_on not in ['y', 'z', 'x', 'ema_z']:
            raise ValueError(f"Invalid 'decay_on' value: {decay_on}")

        defaults = dict(lr=lr,
                        betas=betas,
                        eps=eps,
                        r=r,
                        k=0,
                        warmup_steps=warmup_steps,
                        train_mode=False,
                        weight_sum=0.0,
                        lr_max=-1.0,
                        scheduled_lr=0.0,
                        weight_lr_power=weight_lr_power,
                        decay_on=decay_on,
                        ema_gamma=ema_gamma,
                        weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def eval(self):
        first = True
        for group in self.param_groups:
            if group['train_mode']:
                if first:
                    print(f"Switching to eval mode. The model will use the averaged weights (x_t).")
                    first = False
                for p in group['params']:
                    state = self.state[p]
                    if 'x' in state:
                        p.copy_(state['x'])
                group['train_mode'] = False

    @torch.no_grad()
    def train(self):
        first = True
        for group in self.param_groups:
            if not group['train_mode']:
                if first:
                    print(f"Switching to train mode. The model will use the y_t sequence for training.")
                    first = False
                for p in group['params']:
                    state = self.state[p]
                    if 'y' in state:
                        p.copy_(state['y'])
                group['train_mode'] = True

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        """Performs a single optimization step."""
        if not self.param_groups[0]['train_mode']:
            raise Exception("Optimizer was not in train mode. Please call optimizer.train() before training.")

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            eps = group['eps']
            lr = max(group['lr'], eps)
            decay = group['weight_decay']
            beta1, beta2 = group['betas']
            k = group['k']
            r = group['r']
            warmup_steps = group['warmup_steps']
            weight_lr_power = group['weight_lr_power']
            decay_on = group['decay_on']
            ema_gamma = group['ema_gamma']

            if k < warmup_steps:
              sched = (k+1) / warmup_steps
            else:
              sched = 1.0

            bias_correction2 = 1 - beta2 ** (k+1)
            lr = group['lr'] * sched
            group['scheduled_lr'] = lr

            lr_max = group['lr_max'] = max(lr, group['lr_max'])

            weight = ((k+1)**r) * (lr_max**weight_lr_power)
            weight_sum = group['weight_sum'] = group['weight_sum'] + weight

            try:
                ckp1 = weight / weight_sum
            except ZeroDivisionError:
                ckp1 = 0

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad

                state = self.state[p]

                if 'z' not in state:
                    state['z'] = torch.clone(p, memory_format=torch.preserve_format)
                    state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['x'] = torch.clone(p, memory_format=torch.preserve_format)
                    state['y'] = torch.clone(p, memory_format=torch.preserve_format)
                    if decay_on == 'ema_z':
                        state['ema_z'] = torch.clone(p, memory_format=torch.preserve_format)

                exp_avg_sq = state['exp_avg_sq']
                z = state['z']
                x = state['x']
                y = state['y']

                # Update EMA of z if needed
                # Formula: ema_z = γ * ema_z + (1 - γ) * z
                if decay_on == 'ema_z':
                    ema_z = state['ema_z']
                    ema_z.mul_(ema_gamma).add_(z, alpha=1 - ema_gamma)

                # Determine the point for weight decay
                # Formula: z_{t+1} = z_t - η_t (ĝ_t + λ * decay_point)
                if decay != 0:
                    decay_point = None
                    if decay_on == 'y':
                        decay_point = y
                    elif decay_on == 'z':
                        decay_point = z
                    elif decay_on == 'x':
                        decay_point = x
                    elif decay_on == 'ema_z':
                        decay_point = state['ema_z']

                    if decay_point is not None:
                        grad.add_(decay_point, alpha=decay)

                # AdamW core update
                # Formula: z_{t+1} = z_t - η_t * ĝ_t / (sqrt(v̂_t) + eps)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                denom = exp_avg_sq.div(bias_correction2).sqrt_().add_(eps)
                
                # Note: The original AdamW formulation applies weight decay *after* the gradient update.
                # Here we add it to the gradient to be consistent with the provided formulas (z_t+1 = z_t - lr * (g_hat + lambda * decay_point)).
                # This is a common implementation choice.
                z.addcdiv_(grad, denom, value=-lr)

                # Update x (averaged z)
                # Formula: x_{t+1} = (1 - c_{t+1}) * x_t + c_{t+1} * z_{t+1}
                x.mul_(1 - ckp1).add_(z, alpha=ckp1)

                # Update y (momentum-like update)
                # Formula: y_{t+1} = β * x_{t+1} + (1 - β) * z_{t+1}
                y.copy_(x.mul(beta1).add_(z, alpha=1 - beta1))
                p.copy_(y)

            group['k'] = k + 1
        return loss
