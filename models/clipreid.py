import math
import os
import sys
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from diffusers import AutoencoderKL
from timm.models.layers import DropPath, trunc_normal_

from torchreid.models.clip.transformer import get_2d_sincos_pos_embed_rectangular
from torchreid.utils.constants import *
from .clip import clip
from .clip.model import Transformer
from .clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

_tokenizer = _Tokenizer()

# Ensure project root is in sys.path for DiT import
_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(os.path.dirname(_current_dir))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from DiT.models import DiT_XL_2


class BNClassifier(nn.Module):
    # Source: https://github.com/upgirlnana/Pytorch-Person-REID-Baseline-Bag-of-Tricks
    def __init__(self, in_dim, class_num):
        super(BNClassifier, self).__init__()
        self.in_dim = in_dim
        self.class_num = class_num

        self.bn = nn.BatchNorm1d(self.in_dim)
        self.bn.bias.requires_grad_(False)
        self.classifier = nn.Linear(self.in_dim, self.class_num, bias=False)
        self._init_params()

    def forward(self, x):
        feature = self.bn(x)
        cls_score = self.classifier(feature)
        return feature, cls_score

    def _init_params(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.001)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


########################################
#            Pooling heads             #
########################################

def init_part_attention_pooling_head(normalization, pooling, dim_reduce_output):
    if pooling == 'gap':
        return GlobalAveragePoolingHead(dim_reduce_output, normalization)
    elif pooling == 'gmp':
        return GlobalMaxPoolingHead(dim_reduce_output, normalization)
    elif pooling == 'gwap':
        return GlobalWeightedAveragePoolingHead(dim_reduce_output, normalization)
    else:
        raise ValueError(f'pooling type {pooling} not supported')


class GlobalMaskWeightedPoolingHead(nn.Module):
    def __init__(self, depth, normalization='identity'):
        super().__init__()
        if normalization == 'identity':
            self.normalization = nn.Identity()
        elif normalization == 'batch_norm_3d':
            self.normalization = nn.BatchNorm3d(depth, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        elif normalization == 'batch_norm_2d':
            self.normalization = nn.BatchNorm2d(depth, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        elif normalization == 'batch_norm_1d':
            self.normalization = nn.BatchNorm1d(depth, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        else:
            raise ValueError(f'normalization type {normalization} not supported')

    def forward(self, features, part_masks):
        part_masks = torch.unsqueeze(part_masks, 2)
        features = torch.unsqueeze(features, 1)
        parts_features = torch.mul(part_masks, features)

        N, M, _, _, _ = parts_features.size()
        parts_features = parts_features.flatten(0, 1)
        parts_features = self.normalization(parts_features)
        parts_features = self.global_pooling(parts_features)
        parts_features = parts_features.view(N, M, -1)
        return parts_features

    def _init_params(self):
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.001)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class GlobalMaxPoolingHead(GlobalMaskWeightedPoolingHead):
    global_pooling = nn.AdaptiveMaxPool2d((1, 1))


class GlobalAveragePoolingHead(GlobalMaskWeightedPoolingHead):
    global_pooling = nn.AdaptiveAvgPool2d((1, 1))


class GlobalWeightedAveragePoolingHead(GlobalMaskWeightedPoolingHead):
    def forward(self, features, part_masks):
        part_masks = torch.unsqueeze(part_masks, 2)
        features = torch.unsqueeze(features, 1)
        parts_features = torch.mul(part_masks, features)

        N, M, _, _, _ = parts_features.size()
        parts_features = parts_features.flatten(0, 1)
        parts_features = self.normalization(parts_features)
        parts_features = torch.sum(parts_features, dim=(-2, -1))
        part_masks_sum = torch.sum(part_masks.flatten(0, 1), dim=(-2, -1)).clamp(min=1e-6)
        parts_features_avg = torch.div(parts_features, part_masks_sum)
        return parts_features_avg.view(N, M, -1)


class PromptEncoderWithoutPositionemb(nn.Module):
    def __init__(
        self,
        prompt_num=17,
        transformer_width=512,
        transformer_heads=8,
        transformer_layers=1,
        embed_dim=1024,
        pretrained=None,
        **kwargs,
    ):
        super().__init__()
        self.pretrained = pretrained
        self.prompt_num = prompt_num
        self.transformer = Transformer(
            width=transformer_width,
            layers=transformer_layers,
            heads=transformer_heads,
            attn_mask=None,
        )
        self.embed_dim = embed_dim
        self.ln_final = nn.LayerNorm(transformer_width)
        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))

    def init_weights(self, pretrained=None):
        return None

    def forward(self, prompt_emb):
        B, K, _ = prompt_emb.shape
        x = prompt_emb.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x)
        return x.reshape(B, K, self.embed_dim)


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, x, mem):
        q = k = v = self.norm1(x)
        x = x + self.self_attn(q, k, v)[0]
        q = self.norm2(x)
        x = x + self.cross_attn(q, mem, mem)[0]
        x = x + self.dropout(self.mlp(self.norm3(x)))
        return x


class ContextDecoder(nn.Module):
    def __init__(
        self,
        transformer_width=256,
        transformer_heads=4,
        transformer_layers=6,
        visual_dim=1024,
        dropout=0.1,
        **kwargs,
    ):
        super().__init__()
        self.memory_proj = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Linear(visual_dim, transformer_width),
            nn.LayerNorm(transformer_width),
        )
        self.text_proj = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Linear(visual_dim, transformer_width),
        )
        self.decoder = nn.ModuleList([
            TransformerDecoderLayer(transformer_width, transformer_heads, dropout)
            for _ in range(transformer_layers)
        ])
        self.out_proj = nn.Sequential(
            nn.LayerNorm(transformer_width),
            nn.Linear(transformer_width, visual_dim),
        )
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, text, visual):
        visual = self.memory_proj(visual)
        x = self.text_proj(text)
        for layer in self.decoder:
            x = layer(x, visual)
        return self.out_proj(x)


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # Extract features from the EOT token
        x = x[
            torch.arange(x.shape[0], device=x.device),
            tokenized_prompts.argmax(dim=-1).to(x.device),
        ] @ self.text_projection
        return x


class build_transformer(nn.Module):
    def __init__(self, num_classes, camera_num=0, view_num=0, cfg=None):
        super(build_transformer, self).__init__()
        self.model_cfg = cfg.model.bpbreid
        self.model_name = cfg.model.bpbreid.backbone
        self.parts_num = self.model_cfg.masks.parts_num
        self.num_classes = num_classes
        self.upsample = self.model_cfg.upsample
        self.shared_parts_id_classifier = self.model_cfg.shared_parts_id_classifier
        self.training_binary_visibility_score = self.model_cfg.training_binary_visibility_score
        self.testing_binary_visibility_score = self.model_cfg.testing_binary_visibility_score

        if self.model_name == 'ViT-B-16':
            self.in_planes = 768
            self.in_planes_proj = 512
        elif self.model_name == 'RN50':
            self.in_planes = 2048
            self.in_planes_proj = 1024

        self.sie_coe = cfg.model.bpbreid.SIE_COE
        if self.model_name == 'ViT-B-16' and cfg.model.bpbreid.SIE_CAMERA:
            self.cam_num = camera_num
            self.view_num = view_num
            if camera_num > 1 and view_num > 1:
                self.sie_embed = nn.Parameter(torch.zeros(camera_num * view_num, 1, self.in_planes))
                trunc_normal_(self.sie_embed, std=0.02)
            elif camera_num > 1:
                self.sie_embed = nn.Parameter(torch.zeros(camera_num, 1, self.in_planes))
                trunc_normal_(self.sie_embed, std=0.02)
            elif view_num > 1:
                self.sie_embed = nn.Parameter(torch.zeros(view_num, 1, self.in_planes))
                trunc_normal_(self.sie_embed, std=0.02)

        self.prompt_encoder = PromptEncoderWithoutPositionemb(
            prompt_num=self.parts_num + 1,
            transformer_width=512,
            transformer_heads=8,
            transformer_layers=1,
            embed_dim=512,
        )
        self.context_decoder = ContextDecoder(
            transformer_width=256,
            transformer_heads=4,
            transformer_layers=3,
            visual_dim=512,
            dropout=0.1,
        )

        # Pooling layers
        self.dim_reduce_output = 512
        self.global_pooling_head = nn.AdaptiveAvgPool2d(1)
        self.foreground_attention_pooling_head = GlobalAveragePoolingHead(self.dim_reduce_output)
        self.background_attention_pooling_head = GlobalAveragePoolingHead(self.dim_reduce_output)
        self.parts_attention_pooling_head = init_part_attention_pooling_head(
            self.model_cfg.normalization, self.model_cfg.pooling, self.dim_reduce_output
        )

        # Identity classifiers
        self.global_identity_classifier = BNClassifier(self.dim_reduce_output, self.num_classes)
        self.background_identity_classifier = BNClassifier(self.dim_reduce_output, self.num_classes)
        self.foreground_identity_classifier = BNClassifier(self.dim_reduce_output, self.num_classes)
        self.concat_parts_identity_classifier = BNClassifier(
            self.parts_num * self.dim_reduce_output, self.num_classes
        )
        if self.shared_parts_id_classifier:
            self.parts_identity_classifier = BNClassifier(self.dim_reduce_output, self.num_classes)
        else:
            self.parts_identity_classifier = nn.ModuleList([
                BNClassifier(self.dim_reduce_output, self.num_classes)
                for _ in range(self.parts_num)
            ])

        # Post-pooling dimension reduction layers
        spatial_feature_size = 768
        self.global_after_pooling_dim_reduce = AfterPoolingDimReduceLayer(spatial_feature_size, self.dim_reduce_output)
        self.foreground_after_pooling_dim_reduce = AfterPoolingDimReduceLayer(spatial_feature_size, self.dim_reduce_output)
        self.background_after_pooling_dim_reduce = AfterPoolingDimReduceLayer(spatial_feature_size, self.dim_reduce_output)
        self.parts_after_pooling_dim_reduce = AfterPoolingDimReduceLayer(spatial_feature_size, self.dim_reduce_output)

        self.h_resolution = int((cfg.data.height - 16) // cfg.model.bpbreid.stride_size[0] + 1)
        self.w_resolution = int((cfg.data.width - 16) // cfg.model.bpbreid.stride_size[1] + 1)
        self.vision_stride_size = cfg.model.bpbreid.stride_size

        clip_model = load_clip_to_cpu(
            cfg, self.model_name, self.h_resolution, self.w_resolution,
            self.vision_stride_size, self.num_classes,
        )
        clip_model.to("cuda")

        self.image_encoder = clip_model.visual
        self.pose_prompt_learner = PromptLearnerPose(cfg, clip_model)
        self.text_encoder = TextEncoder(clip_model)
        scale = 768 ** -0.5
        self.visual_projector = nn.Parameter(scale * torch.randn(768, 768))

        # Diff-Feat branch initialization
        diff_cfg = cfg.model.bpbreid.diff_feat
        self.enable_diff_feat = getattr(diff_cfg, 'enable', False)
        self.use_shortcut_fused = getattr(diff_cfg, 'use_shortcut_fused', False)
        self.use_dynamic_prompt = getattr(diff_cfg, 'use_dynamic_prompt', False)
        self.pure_dit_parts = getattr(diff_cfg, 'pure_dit_parts', False)
        self.use_separate_classifier = getattr(diff_cfg, 'use_separate_classifier', False)
        print(f"[Diff-Feat] Enabled: {self.enable_diff_feat}")

        if self.enable_diff_feat:
            # 1. Load frozen FP16 VAE with slicing enabled
            sd_vae_ckpt_path = getattr(diff_cfg, 'vae_path', 'sd-vae-ft-mse')
            print(f"[Diff-Feat] Loading VAE from: {sd_vae_ckpt_path}")
            self.vae = AutoencoderKL.from_pretrained(sd_vae_ckpt_path)
            self.vae.eval()
            self.vae.to(torch.float16)
            for param in self.vae.parameters():
                param.requires_grad = False
            self.vae.enable_slicing()

            # 2. Initialize DiT-XL/2 with square input_size, then adapt for rectangular patches
            latent_h = cfg.data.height // 8
            latent_w = cfg.data.width // 8
            self.dit_encoder = DiT_XL_2(input_size=32)

            ckpt_path = getattr(diff_cfg, 'dit_ckpt_path', 'DiT/pre_train/DiT-XL-2-256x256.pt')
            if not os.path.exists(ckpt_path) and os.path.exists('DiT-XL-2-256x256.pt'):
                ckpt_path = 'DiT-XL-2-256x256.pt'

            if os.path.exists(ckpt_path):
                print(f"[Diff-Feat] Loading DiT weights from: {ckpt_path}")
                state_dict = torch.load(ckpt_path, map_location="cpu")
                if "ema" in state_dict:
                    state_dict = state_dict["ema"]
                elif "model" in state_dict:
                    state_dict = state_dict["model"]
                self.dit_encoder.load_state_dict(state_dict, strict=False)
            else:
                print(f"[Diff-Feat] Warning: DiT checkpoint not found at {ckpt_path}; using random init.")

            # 3. Adapt PatchEmbed for rectangular resolution and truncate unused blocks
            self.grid_h = latent_h // 2
            self.grid_w = latent_w // 2
            num_patches = self.grid_h * self.grid_w

            self.dit_encoder.x_embedder.img_size = (latent_h, latent_w)
            self.dit_encoder.x_embedder.grid_size = (self.grid_h, self.grid_w)
            self.dit_encoder.x_embedder.num_patches = num_patches
            self.dit_encoder.unpatchify = lambda x: x

            self.layer_index = diff_cfg.layer_index
            self.dit_encoder.blocks = self.dit_encoder.blocks[: self.layer_index + 1]

            # 4. Selective PEFT unfreezing for DiT; cast frozen weights to FP16
            self.dit_encoder.eval()
            self.unfreeze_last_Nlayer = min(
                getattr(diff_cfg, 'unfreeze_last_Nlayer', 0), self.layer_index + 1
            )
            unfreeze_start_idx = (self.layer_index + 1) - self.unfreeze_last_Nlayer

            for name, param in self.dit_encoder.named_parameters():
                is_trainable = False
                if "blocks." in name:
                    block_idx = int(name.split("blocks.")[1].split(".")[0])
                    if block_idx >= unfreeze_start_idx:
                        is_trainable = True
                elif "adaLN_modulation" in name or "norm" in name:
                    is_trainable = True
                elif "proj" in name:
                    is_trainable = True
                elif "pos_embed" in name or "x_embedder" in name:
                    is_trainable = True

                param.requires_grad = is_trainable
                if not is_trainable:
                    param.data = param.data.half()

            if self.unfreeze_last_Nlayer > 0:
                self.dit_encoder.blocks[-self.unfreeze_last_Nlayer:].train()

            # 5. Replace square pos_embed with rectangular 2D sin-cos pos_embed
            self.dit_encoder.pos_embed = nn.Parameter(
                torch.zeros(1, num_patches, 1152), requires_grad=True
            )
            pos_embed_rect = get_2d_sincos_pos_embed_rectangular(1152, self.grid_h, self.grid_w)
            self.dit_encoder.pos_embed.data.copy_(torch.from_numpy(pos_embed_rect).float().unsqueeze(0))

            # 6. Feature projections and linear noise schedule
            self.dit_proj_768 = nn.Sequential(nn.LayerNorm(1152), nn.Linear(1152, 768, bias=False))
            self.dit_proj_512 = nn.Sequential(nn.LayerNorm(1152), nn.Linear(1152, 512, bias=False))
            trunc_normal_(self.dit_proj_768[1].weight, std=0.02)
            trunc_normal_(self.dit_proj_512[1].weight, std=0.02)

            self.t_diff = diff_cfg.timestep
            betas = torch.linspace(0.0001, 0.02, 1000, dtype=torch.float64)
            alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
            self.alpha_t = torch.sqrt(alphas_cumprod[self.t_diff]).float().item()
            self.sigma_t = torch.sqrt(1.0 - alphas_cumprod[self.t_diff]).float().item()
            print(f"[Diff-Feat] t={self.t_diff}, alpha_t={self.alpha_t:.5f}, sigma_t={self.sigma_t:.5f}")

            if self.use_separate_classifier:
                self.dit_global_classifier = BNClassifier(512, self.num_classes)
                self.dit_background_classifier = BNClassifier(512, self.num_classes)
                self.dit_foreground_classifier = BNClassifier(512, self.num_classes)
                self.dit_concat_parts_classifier = BNClassifier(self.parts_num * 512, self.num_classes)
                if self.shared_parts_id_classifier:
                    self.dit_parts_classifier = BNClassifier(512, self.num_classes)
                else:
                    self.dit_parts_classifier = nn.ModuleList([
                        BNClassifier(512, self.num_classes) for _ in range(self.parts_num)
                    ])

            # 7. Cross-modal fusion modules
            self.dit_context_decoder = ContextDecoder(
                transformer_width=256, transformer_heads=4, transformer_layers=1,
                visual_dim=512, dropout=0.1,
            )
            self.gamma_parts = nn.Parameter(torch.zeros(1))

            self.fusion_attn_768 = nn.MultiheadAttention(embed_dim=768, num_heads=8, batch_first=True)
            self.fusion_attn_512 = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
            self.fusion_attn_global = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
            self.gamma_768 = nn.Parameter(torch.zeros(1))
            self.gamma_512 = nn.Parameter(torch.zeros(1))
            self.gamma_global = nn.Parameter(torch.zeros(1))

            self.deep_fusion_net = CascadedBiFusionNetwork(
                num_layers=diff_cfg.shortcut_num_layers,
                embed_dim=512,
                strategy_a_alt=diff_cfg.shortcut_strategy_a_alt,
                strategy_b_drop=diff_cfg.shortcut_strategy_b_drop,
                strategy_c_late=diff_cfg.shortcut_strategy_c_late,
                expand_ratio=diff_cfg.shortcut_expand_ratio,
                use_checkpoint=getattr(diff_cfg, 'use_checkpoint', False),
            )
            self.deep_fusion_net_768 = CascadedBiFusionNetwork(
                num_layers=diff_cfg.shortcut_num_layers,
                embed_dim=768,
                strategy_a_alt=diff_cfg.shortcut_strategy_a_alt,
                strategy_b_drop=diff_cfg.shortcut_strategy_b_drop,
                strategy_c_late=diff_cfg.shortcut_strategy_c_late,
                expand_ratio=diff_cfg.shortcut_expand_ratio,
                use_checkpoint=getattr(diff_cfg, 'use_checkpoint', False),
            )

        # Part visibility scorer (IAI)
        iai_in_dim = 1024 if (self.enable_diff_feat and self.use_separate_classifier) else 512
        self.IAI = nn.ModuleList([nn.Linear(iai_in_dim, 1) for _ in range(self.parts_num)])
        for m in self.IAI:
            nn.init.normal_(m.weight, std=0.001)
            nn.init.constant_(m.bias, 0)

        # Ablation switches for fused vs. pure CLIP features
        self.use_fused_for_context = getattr(diff_cfg, 'use_fused_for_context', False)
        self.use_fused_for_pooling = getattr(diff_cfg, 'use_fused_for_pooling', False)
        self.use_fused_for_mask = getattr(diff_cfg, 'use_fused_for_mask', True)

    def forward(self, x=None, cam_label=None, view_label=None, external_parts_masks=None):
        if self.model_name == 'RN50':
            image_features_last, image_features, image_features_proj = self.image_encoder(x)
            img_feature_last = F.avg_pool2d(image_features_last, image_features_last.shape[2:4]).view(x.shape[0], -1)
            img_feature = F.avg_pool2d(image_features, image_features.shape[2:4]).view(x.shape[0], -1)
            img_feature_proj = image_features_proj[0]

        elif self.model_name == 'ViT-B-16':
            if hasattr(self, 'sie_embed'):
                if cam_label is not None and view_label is not None and self.cam_num > 0 and self.view_num > 0:
                    cv_embed = self.sie_coe * self.sie_embed[cam_label * self.view_num + view_label]
                elif cam_label is not None and self.cam_num > 0:
                    cv_embed = self.sie_coe * self.sie_embed[cam_label]
                elif view_label is not None and self.view_num > 0:
                    cv_embed = self.sie_coe * self.sie_embed[view_label]
                else:
                    cv_embed = None
                if cv_embed is not None:
                    cv_embed = cv_embed.squeeze(1)
            else:
                cv_embed = None

            image_features_last, image_features, image_features_proj = self.image_encoder(x, cv_embed)
            spatial_features = (image_features @ self.visual_projector)[:, 1:, :]
            spatial_image_features_proj = image_features_proj[:, 1:, :]
            N, _, _ = spatial_features.shape

            # Backup pure CLIP features before fusion
            pure_spatial_clip_features = spatial_features.clone()
            pure_spatial_image_features_proj = spatial_image_features_proj.clone()
            global_embeddings = image_features_proj[:, 0]

            # Diff-Feat feature extraction and fusion
            if getattr(self, 'enable_diff_feat', False):
                mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
                x_vae = ((x * std + mean) * 2.0 - 1.0).half()

                with torch.cuda.amp.autocast(enabled=True):
                    with torch.no_grad():
                        latents = self.vae.encode(x_vae).latent_dist.sample().mul_(0.18215)
                        noise = torch.randn_like(latents)
                        noisy_latents = self.alpha_t * latents + self.sigma_t * noise
                        t_tensor = torch.full((N,), self.t_diff, device=x.device, dtype=torch.long)
                        y_null = torch.full((N,), 1000, device=x.device)

                    _, activations = self.dit_encoder(noisy_latents, t_tensor, y_null, ret_activation=True)
                    dit_feat = torch.nan_to_num(
                        activations[f'layer-{self.layer_index}'], nan=0.0, posinf=0.0, neginf=0.0
                    )

                del latents, noise, noisy_latents, x_vae, activations
                torch.cuda.empty_cache()

                dit_feat = dit_feat.type_as(spatial_features)
                proj_dit_768 = self.dit_proj_768(dit_feat)
                proj_dit_512 = self.dit_proj_512(dit_feat)

                # Align DiT spatial resolution to ViT grid if mismatched
                B_d, N_d, _ = proj_dit_512.shape
                target_N = self.h_resolution * self.w_resolution
                if N_d != target_N:
                    W_d = int(math.sqrt(N_d / 2.0))
                    H_d = int(N_d / W_d)

                    def align_resolution(feat, target_H, target_W):
                        C = feat.shape[-1]
                        feat_2d = feat.transpose(1, 2).view(B_d, C, H_d, W_d)
                        feat_aligned = F.interpolate(
                            feat_2d, size=(target_H, target_W), mode='bicubic', align_corners=False
                        )
                        return feat_aligned.flatten(2).transpose(1, 2)

                    proj_dit_768 = align_resolution(proj_dit_768, self.h_resolution, self.w_resolution)
                    proj_dit_512 = align_resolution(proj_dit_512, self.h_resolution, self.w_resolution)

                self._proj_dit_512_cache = proj_dit_512
                self._dit_global_cache = proj_dit_512.mean(dim=1)

                if getattr(self, 'use_shortcut_fused', False):
                    spatial_features = self.deep_fusion_net_768(
                        vit_feat=spatial_features,
                        dit_feat=proj_dit_768,
                        H=self.h_resolution,
                        W=self.w_resolution,
                    )
                    spatial_image_features_proj = self.deep_fusion_net(
                        vit_feat=spatial_image_features_proj,
                        dit_feat=proj_dit_512,
                        H=self.h_resolution,
                        W=self.w_resolution,
                    )
                    attn_out_global, _ = self.fusion_attn_global(
                        query=global_embeddings.unsqueeze(1),
                        key=proj_dit_512,
                        value=proj_dit_512,
                    )
                    global_embeddings = global_embeddings + self.gamma_global * attn_out_global.squeeze(1)

            # Dynamic or static pose prompt generation
            if getattr(self, 'enable_diff_feat', False) and getattr(self, 'use_dynamic_prompt', False):
                dit_global = proj_dit_512.mean(dim=1)
                pose_prompts = self.pose_prompt_learner(dit_global)  # [N, K, L, D]
                _, K, L, D = pose_prompts.shape
                pose_prompts_flat = pose_prompts.view(N * K, L, D)
                tokenized_flat = (
                    self.pose_prompt_learner.tokenized_prompts
                    .unsqueeze(0)
                    .expand(N, -1, -1)
                    .reshape(N * K, -1)
                )
                prompt_embs = self.text_encoder(pose_prompts_flat, tokenized_flat).view(N, K, 512)
            else:
                pose_prompts = self.pose_prompt_learner()
                if pose_prompts.dim() == 4:
                    pose_prompts = pose_prompts.squeeze(0)
                prompt_embs = self.text_encoder(pose_prompts, self.pose_prompt_learner.tokenized_prompts)
                prompt_embs = prompt_embs.unsqueeze(0).expand(N, -1, -1)

            prompt_embs = self.prompt_encoder(prompt_embs)
            ctx_vis_feat = spatial_image_features_proj if self.use_fused_for_context else pure_spatial_image_features_proj
            prompt_embs = self.context_decoder(prompt_embs, ctx_vis_feat)
            norm_prompt_embs = prompt_embs / prompt_embs.norm(dim=-1, keepdim=True)

            # Pixel-level part classification scores
            mask_vis_feat = (
                spatial_image_features_proj
                if getattr(self, 'use_fused_for_mask', True)
                else pure_spatial_image_features_proj
            )
            norm_image_features_proj = mask_vis_feat / mask_vis_feat.norm(dim=-1, keepdim=True)

            pixels_cls_scores = (
                torch.matmul(norm_image_features_proj, norm_prompt_embs.permute(0, 2, 1)) * 5
            ).permute(0, 2, 1).reshape(N, self.parts_num + 1, self.h_resolution, self.w_resolution)

            upsample_pixels_cls_scores = F.interpolate(
                pixels_cls_scores, [64, 32], mode='bilinear', align_corners=True
            )
            pixels_parts_probabilities = F.softmax(pixels_cls_scores, dim=1)

            # Occlusion-aware part pooling on DiT features
            if getattr(self, 'enable_diff_feat', False) and getattr(self, 'pure_dit_parts', False):
                dit_prompt_embs = self.dit_context_decoder(prompt_embs, proj_dit_512)
                norm_dit_prompt = dit_prompt_embs / dit_prompt_embs.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                norm_dit_visual = proj_dit_512 / proj_dit_512.norm(dim=-1, keepdim=True).clamp(min=1e-12)

                dit_cls_scores = (
                    torch.matmul(norm_dit_visual, norm_dit_prompt.permute(0, 2, 1)) * 5
                ).permute(0, 2, 1).reshape(N, self.parts_num + 1, self.h_resolution, self.w_resolution)

                dit_probabilities = F.softmax(dit_cls_scores, dim=1)
                dit_parts_masks = dit_probabilities[:, 1:]
                dit_spatial = proj_dit_512.permute(0, 2, 1).reshape(N, -1, self.h_resolution, self.w_resolution)
                self._pure_dit_parts = self.parts_attention_pooling_head(dit_spatial, dit_parts_masks)

        background_masks = pixels_parts_probabilities[:, 0]
        parts_masks = pixels_parts_probabilities[:, 1:]
        foreground_masks = parts_masks.max(dim=1)[0]
        global_masks = torch.ones_like(foreground_masks)

        # Part visibility scores
        if (self.training and self.training_binary_visibility_score) or (
            not self.training and self.testing_binary_visibility_score
        ):
            pixels_parts_predictions = pixels_parts_probabilities.argmax(dim=1)
            pixels_parts_predictions_one_hot = F.one_hot(
                pixels_parts_predictions, self.parts_num + 1
            ).permute(0, 3, 1, 2)
            parts_visibility = pixels_parts_predictions_one_hot.amax(dim=(2, 3)).to(torch.bool)
        else:
            parts_visibility = pixels_parts_probabilities.amax(dim=(2, 3))

        background_visibility = parts_visibility[:, 0]
        foreground_visibility = parts_visibility.amax(dim=1)
        parts_visibility = parts_visibility[:, 1:]
        concat_parts_visibility = foreground_visibility
        global_visibility = torch.ones_like(foreground_visibility)

        # Part & foreground/background attention pooling
        pool_vis_feat = spatial_features if self.use_fused_for_pooling else pure_spatial_clip_features
        pool_vis_feat = pool_vis_feat.permute(0, 2, 1).reshape(N, -1, self.h_resolution, self.w_resolution)

        foreground_embeddings = self.foreground_attention_pooling_head(
            pool_vis_feat, foreground_masks.unsqueeze(1)
        ).flatten(1, 2)
        background_embeddings = self.background_attention_pooling_head(
            pool_vis_feat, background_masks.unsqueeze(1)
        ).flatten(1, 2)
        parts_embeddings = self.parts_attention_pooling_head(pool_vis_feat, parts_masks)

        foreground_embeddings = self.foreground_after_pooling_dim_reduce(foreground_embeddings)
        background_embeddings = self.background_after_pooling_dim_reduce(background_embeddings)
        parts_embeddings = self.parts_after_pooling_dim_reduce(parts_embeddings)

        if getattr(self, 'enable_diff_feat', False) and getattr(self, 'pure_dit_parts', False):
            parts_embeddings = parts_embeddings + self.gamma_parts * self._pure_dit_parts

        concat_parts_embeddings = parts_embeddings.flatten(1, 2)

        # Identity classification
        bn_global_embeddings, global_cls_score = self.global_identity_classifier(global_embeddings)
        bn_background_embeddings, background_cls_score = self.background_identity_classifier(background_embeddings)
        bn_foreground_embeddings, foreground_cls_score = self.foreground_identity_classifier(foreground_embeddings)
        bn_concat_parts_embeddings, concat_parts_cls_score = self.concat_parts_identity_classifier(concat_parts_embeddings)
        bn_parts_embeddings, parts_cls_score = self.parts_identity_classification(
            self.dim_reduce_output, N, parts_embeddings
        )

        # Optional separate DiT classifier branch
        if getattr(self, 'enable_diff_feat', False) and getattr(self, 'use_separate_classifier', False):
            proj_dit = self._proj_dit_512_cache
            dit_global = self._dit_global_cache

            masks_flat = pixels_parts_probabilities.flatten(2)
            masks_norm = masks_flat / masks_flat.sum(dim=2, keepdim=True).clamp(min=1e-6)
            dit_pooled = torch.matmul(masks_norm.detach(), proj_dit)
            dit_bg = dit_pooled[:, 0]
            dit_parts = dit_pooled[:, 1:]

            fg_mask_flat = foreground_masks.flatten(1)
            fg_mask_norm = fg_mask_flat / fg_mask_flat.sum(dim=1, keepdim=True).clamp(min=1e-6)
            dit_fg = torch.bmm(fg_mask_norm.unsqueeze(1).detach(), proj_dit).squeeze(1)

            bn_dit_global, dit_global_score = self.dit_global_classifier(dit_global)
            bn_dit_bg, dit_bg_score = self.dit_background_classifier(dit_bg)
            bn_dit_fg, dit_fg_score = self.dit_foreground_classifier(dit_fg)
            bn_dit_concat, dit_concat_score = self.dit_concat_parts_classifier(dit_parts.flatten(1, 2))

            if self.shared_parts_id_classifier:
                bn_d_p, d_score = self.dit_parts_classifier(dit_parts.flatten(0, 1))
                bn_dit_parts = bn_d_p.view([N, self.parts_num, self.dim_reduce_output])
                dit_parts_score = d_score.view([N, self.parts_num, -1])
            else:
                s_list, e_list = [], []
                for i, cls_layer in enumerate(self.dit_parts_classifier):
                    b_e, s = cls_layer(dit_parts[:, i])
                    s_list.append(s.unsqueeze(1))
                    e_list.append(b_e.unsqueeze(1))
                dit_parts_score = torch.cat(s_list, 1)
                bn_dit_parts = torch.cat(e_list, 1)

            global_cls_score = global_cls_score + dit_global_score
            background_cls_score = background_cls_score + dit_bg_score
            foreground_cls_score = foreground_cls_score + dit_fg_score
            concat_parts_cls_score = concat_parts_cls_score + dit_concat_score
            parts_cls_score = parts_cls_score + dit_parts_score

            global_embeddings = torch.cat([global_embeddings, dit_global], dim=1)
            background_embeddings = torch.cat([background_embeddings, dit_bg], dim=1)
            foreground_embeddings = torch.cat([foreground_embeddings, dit_fg], dim=1)
            concat_parts_embeddings = torch.cat([concat_parts_embeddings, dit_parts.flatten(1, 2)], dim=1)
            parts_embeddings = torch.cat([parts_embeddings, dit_parts], dim=2)

            bn_global_embeddings = torch.cat([bn_global_embeddings, bn_dit_global], dim=1)
            bn_background_embeddings = torch.cat([bn_background_embeddings, bn_dit_bg], dim=1)
            bn_foreground_embeddings = torch.cat([bn_foreground_embeddings, bn_dit_fg], dim=1)
            bn_concat_parts_embeddings = torch.cat([bn_concat_parts_embeddings, bn_dit_concat], dim=1)
            bn_parts_embeddings = torch.cat([bn_parts_embeddings, bn_dit_parts], dim=2)

        parts_visibility_dai = torch.sigmoid(
            torch.cat([item(parts_embeddings[:, i]) for i, item in enumerate(self.IAI)], dim=1)
        )
        parts_visibility_DAI = torch.softmax(parts_visibility_dai / 0.1, dim=1)

        embeddings = {
            GLOBAL: global_embeddings,
            BACKGROUND: background_embeddings,
            FOREGROUND: foreground_embeddings,
            CONCAT_PARTS: concat_parts_embeddings,
            PARTS: parts_embeddings,
            BN_GLOBAL: bn_global_embeddings,
            BN_BACKGROUND: bn_background_embeddings,
            BN_FOREGROUND: bn_foreground_embeddings,
            BN_CONCAT_PARTS: bn_concat_parts_embeddings,
            BN_PARTS: bn_parts_embeddings,
            EX_PARTS: concat_parts_embeddings,
        }

        visibility_scores = {
            GLOBAL: global_visibility,
            BACKGROUND: background_visibility,
            FOREGROUND: foreground_visibility,
            CONCAT_PARTS: concat_parts_visibility,
            PARTS: parts_visibility,
            EX_PARTS: torch.cat([background_visibility.unsqueeze(1), parts_visibility], dim=1),
            DAI: parts_visibility_DAI,
        }

        id_cls_scores = {
            GLOBAL: global_cls_score,
            BACKGROUND: background_cls_score,
            FOREGROUND: foreground_cls_score,
            CONCAT_PARTS: concat_parts_cls_score,
            PARTS: parts_cls_score,
        }

        masks = {
            GLOBAL: global_masks,
            BACKGROUND: background_masks,
            FOREGROUND: foreground_masks,
            CONCAT_PARTS: foreground_masks,
            PARTS: parts_masks,
        }

        # Compose 10-channel attention scores: [background, foreground, parts...]
        bg_prob = pixels_parts_probabilities[:, 0:1]
        parts_prob = pixels_parts_probabilities[:, 1:]
        fg_prob = 1.0 - bg_prob
        attn_scores_10 = torch.cat([bg_prob, fg_prob, parts_prob], dim=1)
        attn_scores_10 = attn_scores_10 / (attn_scores_10.sum(dim=1, keepdim=True) + 1e-8)

        if not self.training and getattr(self.model_cfg, 'vis_mask', False):
            masks['raw_prob_maps'] = pixels_parts_probabilities

        out_cls_scores = upsample_pixels_cls_scores if self.upsample else pixels_cls_scores
        return embeddings, visibility_scores, id_cls_scores, [attn_scores_10, out_cls_scores], spatial_features, masks

    def parts_identity_classification(self, D, N, parts_embeddings):
        if self.shared_parts_id_classifier:
            parts_embeddings = parts_embeddings.flatten(0, 1)
            bn_part_embeddings, part_cls_score = self.parts_identity_classifier(parts_embeddings)
            bn_part_embeddings = bn_part_embeddings.view([N, self.parts_num, D])
            part_cls_score = part_cls_score.view([N, self.parts_num, -1])
        else:
            scores, embeddings = [], []
            for i, classifier in enumerate(self.parts_identity_classifier):
                bn_part_embeddings, part_cls_score = classifier(parts_embeddings[:, i])
                scores.append(part_cls_score.unsqueeze(1))
                embeddings.append(bn_part_embeddings.unsqueeze(1))
            part_cls_score = torch.cat(scores, 1)
            bn_part_embeddings = torch.cat(embeddings, 1)
        return bn_part_embeddings, part_cls_score

    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print(f'Loading pretrained model from {trained_path}')

    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path)
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print(f'Loading pretrained model for finetuning from {model_path}')


def clipreid(num_classes, loss='part_based', pretrained=True, config=None, **kwargs):
    return build_transformer(num_classes, camera_num=kwargs['camera_num'], cfg=config)


def load_clip_to_cpu(cfg, backbone_name, h_resolution, w_resolution, vision_stride_size, num_classes):
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    return clip.build_model(state_dict or model.state_dict(), h_resolution, w_resolution, vision_stride_size)


class PromptLearner(nn.Module):
    def __init__(self, num_class, dtype, token_embedding):
        super().__init__()
        ctx_init = "A photo of a X X X X person.".replace("_", " ")
        ctx_dim = 512
        n_ctx = 4

        tokenized_prompts = clip.tokenize(ctx_init).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)
        self.tokenized_prompts = tokenized_prompts

        n_cls_ctx = 4
        cls_vectors = torch.empty(num_class, n_cls_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(cls_vectors, std=0.02)
        self.cls_ctx = nn.Parameter(cls_vectors)

        self.register_buffer("token_prefix", embedding[:, : n_ctx + 1, :])
        self.register_buffer("token_suffix", embedding[:, n_ctx + 1 + n_cls_ctx :, :])
        self.num_class = num_class
        self.n_cls_ctx = n_cls_ctx

    def forward(self, label=None):
        if label is None:
            prefix = self.token_prefix[:, :2, :]
            suffix = self.token_suffix
            stuff = self.token_suffix[:, -1, :].expand(7, -1).unsqueeze(0)
            return torch.cat([prefix, suffix, stuff], dim=1)

        cls_ctx = self.cls_ctx[label]
        b = label.shape[0]
        prefix = self.token_prefix.expand(b, -1, -1)
        suffix = self.token_suffix.expand(b, -1, -1)
        return torch.cat([prefix, cls_ctx, suffix], dim=1)


class Agg_PromptLearner(nn.Module):
    def __init__(self, num_class, dataset_name, dtype, token_embedding):
        super().__init__()
        ctx_init = "A photo of a vehicle." if dataset_name in ("VehicleID", "veri") else "A photo of a person."
        ctx_init = ctx_init.replace("_", " ")
        tokenized_prompts = clip.tokenize(ctx_init).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)
        self.tokenized_prompts = tokenized_prompts
        self.embedding = embedding

    def forward(self):
        return self.embedding


class ConditionalPromptLearner(nn.Module):
    def __init__(self, num_class, dataset_name, dtype, token_embedding):
        super().__init__()
        ctx_init = (
            "A photo of a X X X X vehicle."
            if dataset_name in ("VehicleID", "veri")
            else "A photo of a X X X X person."
        ).replace("_", " ")

        ctx_dim = 512
        n_ctx = 4
        tokenized_prompts = clip.tokenize(ctx_init).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)
        self.tokenized_prompts = tokenized_prompts

        n_cls_ctx = 4
        self.meta_net = nn.Sequential(OrderedDict([
            ("linear1", nn.Linear(768, 768 // 16)),
            ("relu", nn.ReLU(inplace=True)),
            ("linear2", nn.Linear(768 // 16, ctx_dim * n_cls_ctx)),
        ]))
        self.register_buffer("token_prefix", embedding[:, : n_ctx + 1, :])
        self.register_buffer("token_suffix", embedding[:, n_ctx + 1 + n_cls_ctx :, :])
        self.num_class = num_class
        self.n_cls_ctx = n_cls_ctx

    def forward(self, img):
        cls_ctx = self.meta_net[img].reshape(img.shape[0], -1, 512)
        b = img.shape[0]
        prefix = self.token_prefix.expand(b, -1, -1)
        suffix = self.token_suffix.expand(b, -1, -1)
        return torch.cat([prefix, cls_ctx, suffix], dim=1)


class PromptLearnerPose(nn.Module):
    def __init__(self, cfg, clip_model):
        super().__init__()
        if cfg.model.bpbreid.masks.preprocess == 'eight':
            posenames = [
                'background', 'head', 'left_arm', 'right_arm',
                'torso', 'left_leg', 'right_leg', 'left_feet', 'right_feet',
            ]
        elif cfg.model.bpbreid.masks.preprocess == 'five_v':
            posenames = ['background', 'head', 'upper_arms_torso', 'lower_arms_torso', 'legs', 'feet']

        n_cls = len(posenames)
        n_ctx = cfg.TRAINER.COOP.N_CTX
        ctx_init = cfg.TRAINER.COOP.CTX_INIT
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]

        if ctx_init:
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            if cfg.TRAINER.COOP.CSC:
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype)
            else:
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        self.ctx = nn.Parameter(ctx_vectors)

        posenames = [name.replace("_", " ") for name in posenames]
        name_lens = [len(_tokenizer.encode(name)) for name in posenames]
        prompts = [prompt_prefix + " " + name + "." for name in posenames]

        tokenized_prompts = torch.cat([clip.tokenize(p).cuda() for p in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts
        self.name_lens = name_lens
        self.class_token_position = cfg.TRAINER.COOP.CLASS_TOKEN_POSITION

        # Lightweight Meta-Net for dynamic DiT-conditioned prompt shifts (zero-initialized)
        self.meta_net = nn.Sequential(
            nn.Linear(512, 512 // 16),
            nn.ReLU(inplace=True),
            nn.Linear(512 // 16, self.n_ctx * ctx_dim),
        )
        nn.init.constant_(self.meta_net[-1].weight, 0)
        nn.init.constant_(self.meta_net[-1].bias, 0)

    def forward(self, dit_global_feat=None):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        if dit_global_feat is not None:
            B = dit_global_feat.shape[0]
            shift = self.meta_net(dit_global_feat).view(B, self.n_ctx, 512)
            ctx = ctx.unsqueeze(0) + shift.unsqueeze(1)
        else:
            ctx = ctx.unsqueeze(0)

        prefix = self.token_prefix.unsqueeze(0).expand(ctx.shape[0], -1, -1, -1)
        suffix = self.token_suffix.unsqueeze(0).expand(ctx.shape[0], -1, -1, -1)
        return torch.cat([prefix, ctx, suffix], dim=2)


class AfterPoolingDimReduceLayer(nn.Module):
    def __init__(self, input_dim, output_dim, dropout_p=None):
        super(AfterPoolingDimReduceLayer, self).__init__()
        layers = [
            nn.Linear(input_dim, output_dim, bias=True),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(inplace=True),
        ]
        if dropout_p is not None:
            layers.append(nn.Dropout(p=dropout_p))

        self.layers = nn.Sequential(*layers)
        self._init_params()

    def forward(self, x):
        if x.dim() == 3:
            N, K, _ = x.size()
            x = self.layers(x.flatten(0, 1))
            return x.view(N, K, -1)
        return self.layers(x)

    def _init_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


def create_checkpoint_fn(block_instance, h_val, w_val, skip_val):
    """Factory function to bind loop variables safely for gradient checkpointing."""
    def custom_forward(v, d):
        return block_instance(v, d, H=h_val, W=w_val, skip_comm=skip_val)
    return custom_forward


class InvertedModalityShuffleBlock(nn.Module):
    """Inverted bottleneck block with cross-modal channel shuffle and 2D depthwise conv."""

    def __init__(self, embed_dim=512, expand_ratio=2, drop_path=0.0):
        super().__init__()
        hidden_dim = int(embed_dim * expand_ratio)

        self.norm_v = nn.LayerNorm(embed_dim)
        self.norm_d = nn.LayerNorm(embed_dim)

        self.expand_v = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.expand_d = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.act_expand = nn.GELU()

        self.dwconv_v = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=False)
        self.dwconv_d = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=False)

        self.norm_dw_v = nn.LayerNorm(hidden_dim)
        self.norm_dw_d = nn.LayerNorm(hidden_dim)
        self.act_dw = nn.GELU()

        self.project_v = nn.Linear(hidden_dim, embed_dim, bias=False)
        self.project_d = nn.Linear(hidden_dim, embed_dim, bias=False)

        self.se_v = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4, bias=False),
            nn.GELU(),
            nn.Linear(embed_dim // 4, embed_dim, bias=False),
            nn.Sigmoid(),
        )
        self.se_d = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4, bias=False),
            nn.GELU(),
            nn.Linear(embed_dim // 4, embed_dim, bias=False),
            nn.Sigmoid(),
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, vit_feat, dit_feat, H, W, skip_comm=False):
        B, L, _ = vit_feat.shape
        assert L == H * W, f"Sequence length {L} does not match H({H}) * W({W})"

        v_h = self.act_expand(self.expand_v(self.norm_v(vit_feat)))
        d_h = self.act_expand(self.expand_d(self.norm_d(dit_feat)))

        # Cross-modal channel shuffle
        if not skip_comm:
            v_h1, v_h2 = v_h.chunk(2, dim=-1)
            d_h1, d_h2 = d_h.chunk(2, dim=-1)
            v_mixed = torch.cat([v_h1, d_h2], dim=-1)
            d_mixed = torch.cat([d_h1, v_h2], dim=-1)
        else:
            v_mixed, d_mixed = v_h, d_h

        # 2D spatial mixing
        v_mixed_2d = self.dwconv_v(v_mixed.permute(0, 2, 1).reshape(B, -1, H, W))
        v_mixed = self.act_dw(self.norm_dw_v(v_mixed_2d.flatten(2).permute(0, 2, 1)))

        d_mixed_2d = self.dwconv_d(d_mixed.permute(0, 2, 1).reshape(B, -1, H, W))
        d_mixed = self.act_dw(self.norm_dw_d(d_mixed_2d.flatten(2).permute(0, 2, 1)))

        # Bottleneck projection and SE gating
        v_out = self.project_v(v_mixed)
        d_out = self.project_d(d_mixed)

        v_out = v_out * self.se_v(v_out.mean(dim=1, keepdim=True))
        d_out = d_out * self.se_d(d_out.mean(dim=1, keepdim=True))

        final_vit = vit_feat + self.drop_path(v_out)
        final_dit = dit_feat + self.drop_path(d_out)
        return final_vit, final_dit


class CascadedBiFusionNetwork(nn.Module):
    """Cascaded bidirectional fusion network with optional gradient checkpointing."""

    def __init__(
        self,
        num_layers=3,
        embed_dim=512,
        strategy_a_alt=False,
        strategy_b_drop=0.1,
        strategy_c_late=0,
        expand_ratio=2,
        use_checkpoint=False,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.strategy_a_alt = strategy_a_alt
        self.strategy_c_late = strategy_c_late
        self.use_checkpoint = use_checkpoint

        dpr = [x.item() for x in torch.linspace(0, strategy_b_drop, num_layers)]
        self.blocks = nn.ModuleList([
            InvertedModalityShuffleBlock(embed_dim=embed_dim, expand_ratio=expand_ratio, drop_path=dpr[i])
            for i in range(num_layers)
        ])

    def forward(self, vit_feat, dit_feat, H, W):
        curr_vit, curr_dit = vit_feat, dit_feat

        # Dynamically align DiT feature map to ViT spatial grid if resolutions differ
        B, N_d, C_d = curr_dit.shape
        if N_d != (H * W):
            W_d = int(math.sqrt(N_d / 2.0))
            H_d = int(N_d / W_d)
            curr_dit_spatial = curr_dit.transpose(1, 2).view(B, C_d, H_d, W_d)
            curr_dit_aligned = F.interpolate(
                curr_dit_spatial, size=(H, W), mode='bicubic', align_corners=False
            )
            curr_dit = curr_dit_aligned.flatten(2).transpose(1, 2)

        for i, block in enumerate(self.blocks):
            skip_comm = (i < self.strategy_c_late) or (self.strategy_a_alt and (i % 2 != 0))
            if self.training and curr_vit.requires_grad and self.use_checkpoint:
                ckpt_fn = create_checkpoint_fn(block, H, W, skip_comm)
                curr_vit, curr_dit = checkpoint.checkpoint(ckpt_fn, curr_vit, curr_dit)
            else:
                curr_vit, curr_dit = block(curr_vit, curr_dit, H=H, W=W, skip_comm=skip_comm)

        return curr_vit
