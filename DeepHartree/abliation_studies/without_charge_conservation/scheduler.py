import torch.optim as optim

class PowerDecayScheduler(optim.lr_scheduler.LambdaLR):
    def __init__(self, optimizer, alpha=0.96, beta=1e4, warmup_steps=1000):
        def scheduler_fn(step):
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            return alpha ** ((step - warmup_steps) / beta)

        super().__init__(optimizer=optimizer, lr_lambda=scheduler_fn)
