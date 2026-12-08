import torch
from torch import nn
import numpy as np

class DiffusionModel(nn.Module):
    def __init__(
        self,
        backbonemodel,
        encoder,
        noise_scheduler,
        trajmax,
        trajmin,
        sketchprocessor=None,
        projprocessor=None,
        use_intent=False,
        intent_dim=64
    ):
        super().__init__()

        self.model = backbonemodel
        self.encoder = encoder
        self.noise_scheduler = noise_scheduler
        self.inference_model = None
        self.device = next(self.model.parameters()).device
        self.diffusion_steps = noise_scheduler.config.num_train_timesteps

        # ConditionalUnet1D 需要的总条件维度
        self.embed_dim = self.model.cond_dim

        # 是否启用语言/意图条件
        self.use_intent = use_intent
        self.intent_dim = intent_dim

        if self.use_intent:
            # path_shape: straight / diagonal / circle
            self.path_shape_emb = nn.Embedding(3, 16)

            # direction: front / front-left / front-right / circle
            self.direction_emb = nn.Embedding(4, 16)

            # altitude: level / ascend / descend
            self.altitude_emb = nn.Embedding(3, 16)

            # 三个 embedding 拼起来是 48 维，再映射成 intent_dim
            self.intent_mlp = nn.Sequential(
                nn.Linear(48, 128),
                nn.Mish(),
                nn.Linear(128, intent_dim)
            )

            # encoder 输出维度 = 总条件维度 - intent_dim - condswitch 的 1 维
            self.encoder_cond_dim = self.embed_dim - intent_dim - 1
        else:
            # 原始 SketchPlan：encoder 输出维度 = 总条件维度 - condswitch 的 1 维
            self.encoder_cond_dim = self.embed_dim - 1

        # Register buffers for constant tensors
        self.register_buffer("trajmax", trajmax.to(torch.float32))
        self.register_buffer("trajmin", trajmin.to(torch.float32))

        self.sketchprocessor = sketchprocessor
        self.projprocessor = projprocessor

    def build_intent_feature(self, path_shape_id, direction_id, altitude_id, batch_size, device):
        """
        把三个离散意图标签变成一个 intent feature。

        path_shape_id:
            straight=0, diagonal=1, circle=2

        direction_id:
            front=0, front-left=1, front-right=2, circle=3

        altitude_id:
            level=0, ascend=1, descend=2
        """
        if not self.use_intent:
            return None

        # 如果暂时没有传入，就使用默认值
        if path_shape_id is None:
            path_shape_id = torch.zeros(batch_size, dtype=torch.long, device=device)
        if direction_id is None:
            direction_id = torch.zeros(batch_size, dtype=torch.long, device=device)
        if altitude_id is None:
            altitude_id = torch.zeros(batch_size, dtype=torch.long, device=device)

        path_shape_id = path_shape_id.to(device).long()
        direction_id = direction_id.to(device).long()
        altitude_id = altitude_id.to(device).long()

        path_feat = self.path_shape_emb(path_shape_id)
        dir_feat = self.direction_emb(direction_id)
        alt_feat = self.altitude_emb(altitude_id)

        intent_raw = torch.cat([path_feat, dir_feat, alt_feat], dim=-1)
        intent_feat = self.intent_mlp(intent_raw)

        return intent_feat


    def build_global_cond(
        self,
        images,
        sketches,
        cond_values,
        path_shape_id=None,
        direction_id=None,
        altitude_id=None
    ):
        """
        构造送进 ConditionalUnet1D 的 global_cond。

        原来：
            encoder(sketch, image) + condswitch

        现在：
            encoder(sketch, image) + intent_embedding + condswitch
        """
        device = next(self.model.parameters()).device
        batch_size = len(sketches)

        encoder_feat = self.encoder(sketches, images)

        if encoder_feat.shape[-1] != self.encoder_cond_dim:
            raise RuntimeError(
                f"encoder 输出维度不对：现在是 {encoder_feat.shape[-1]}，"
                f"但期望是 {self.encoder_cond_dim}。"
            )

        if not torch.is_tensor(cond_values):
            cond_values = torch.full(
                (batch_size,),
                float(cond_values),
                dtype=torch.float32,
                device=device
            )
        else:
            cond_values = cond_values.to(device).to(torch.float32)
            if cond_values.ndim == 0:
                cond_values = cond_values.repeat(batch_size)

        cond_values = cond_values.view(batch_size, 1)

        cond_parts = [encoder_feat]

        if self.use_intent:
            intent_feat = self.build_intent_feature(
                path_shape_id,
                direction_id,
                altitude_id,
                batch_size,
                device
            )
            cond_parts.append(intent_feat)

        cond_parts.append(cond_values)

        global_cond = torch.cat(cond_parts, dim=-1)

        return global_cond
    
    def forward(
        self,
        images,
        sketches,
        guidance_scale=1.0,
        condval=0.8,
        path_shape_id=None,
        direction_id=None,
        altitude_id=None
    ):
        self.encoder.eval()
        self.inference_model.eval()
        device = next(self.model.parameters()).device # Hacky way to get device that backbone is on
        if self.sketchprocessor is not None:
            autosketch = self.sketchprocessor(sketches)
        else:
            autosketch = sketches.clone()
        with torch.no_grad():
            # initialize action from Gaussian noise
            noise = torch.randn([len(autosketch),*self.shape], device=device, dtype=torch.float32)
            ntrajs = noise

            cond_values = torch.full(
                (len(ntrajs),),
                float(condval),
                dtype=torch.float32,
                device=device
            )

            nconds = self.build_global_cond(
                images=images,
                sketches=autosketch,
                cond_values=cond_values,
                path_shape_id=path_shape_id,
                direction_id=direction_id,
                altitude_id=altitude_id
            )

            # init scheduler
            self.noise_scheduler.set_timesteps(self.diffusion_steps)
            for k in self.noise_scheduler.timesteps:
                # Cat to predict both condtioned and unconditioned noise
                tntrajs = torch.cat([ntrajs,ntrajs], dim=0)
                tnconds = torch.cat([nconds,0*nconds], dim=0)
                # predict noise
                noise_pred = self.inference_model(
                    sample=tntrajs,
                    timestep=k,
                    global_cond=tnconds)

                noise_pred_cond, noise_pred_uncond = noise_pred.chunk(2)
                noise_pred_guided = noise_pred_uncond + guidance_scale*(noise_pred_cond - noise_pred_uncond)

                # inverse diffusion step (remove noise)
                ntrajs = self.noise_scheduler.step(
                    model_output=noise_pred_guided,
                    timestep=k,
                    sample=ntrajs
                ).prev_sample
        return self.unnormaliseTraj(ntrajs)

    def stochastic_forward(self, images, sketches, guidance_scale=1.0, costgrad=None, costgrad_scale=0.0, M=2):
        self.encoder.eval()
        self.inference_model.eval()
        device = next(self.model.parameters()).device

        if self.sketchprocessor is not None:
            autosketch = self.sketchprocessor(sketches)
        else:
            autosketch = sketches.clone()

        with torch.no_grad():
            # Initialize plan τ_N ~ N(0, I)
            ntrajs = torch.randn([len(autosketch), *self.shape], device=device)

            # Conditioning
            nconds = torch.ones((len(ntrajs),self.embed_dim), dtype=torch.float32, device=device)
            nconds[:,:-1] = self.encoder(autosketch, images)
            nconds[:,-1] = 0.0

            # Setup scheduler
            self.noise_scheduler.set_timesteps(self.diffusion_steps)
            timesteps = self.noise_scheduler.timesteps

            for i, timestep in enumerate(timesteps):
                for j in range(M):
                    # ε ← π_θ(τᵢ)
                    noise_pred = self.inference_model(
                        sample=ntrajs,
                        timestep=timestep,
                        global_cond=nconds,
                    )

                    # δ ← ∇ξ(τᵢ, z)
                    if costgrad is not None:
                        fulltraj = self.unnormaliseTraj(ntrajs)
                        delta = costgrad(fulltraj, autosketch, images) * (self.trajmax - self.trajmin) # scaling correction
                    else:
                        delta = 0.0

                    # Scale alignment gradient
                    beta_i = guidance_scale
                    delta = beta_i * delta

                    # Reverse step (denoising)
                    reverse_input = noise_pred + costgrad_scale * delta
                    next_step = timestep if j < M - 1 else timesteps[i + 1] if i + 1 < len(timesteps) else timestep
                    ntrajs = self.noise_scheduler.step(
                        model_output=reverse_input,
                        timestep=timestep if j < M - 1 else next_step,
                        sample=ntrajs,
                    ).prev_sample

        return self.unnormaliseTraj(ntrajs)

    def pred_noise(
        self,
        noisy_actions,
        timesteps,
        images,
        sketches,
        condswitches,
        path_shape_id=None,
        direction_id=None,
        altitude_id=None
    ):
        # Take image, sketch and cond number and encode them.
        # 现在额外加入 path_shape / direction / altitude 作为意图条件

        if self.projprocessor is not None:
            sketches = self.projprocessor(sketches)
        else:
            sketches = sketches.clone()

        self.shape = noisy_actions[0].shape[-2:]

        nconds = self.build_global_cond(
            images=images,
            sketches=sketches,
            cond_values=condswitches,
            path_shape_id=path_shape_id,
            direction_id=direction_id,
            altitude_id=altitude_id
        )

        # 保留原来的 classifier-free guidance 逻辑：
        # condswitch 为 0 的样本，整个 condition 置零
        nconds = nconds * (condswitches != 0).to(nconds.dtype).view(-1, 1)

        noise_pred = self.model(
            noisy_actions,
            timesteps,
            global_cond=nconds
        )

        return noise_pred
    
    def freezeNonCond(self):
        self.model.freezeNonCond()
        self.encoder.freezeconv()

    def normaliseTraj(self, trajs):
        return 2*(trajs - self.trajmin)/(self.trajmax-self.trajmin) - 1

    def unnormaliseTraj(self, normtrajs):
        return self.trajmin + (normtrajs + 1) * (self.trajmax - self.trajmin) / 2
