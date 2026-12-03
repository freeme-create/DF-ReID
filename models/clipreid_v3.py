import torch
import torch.nn as nn
import numpy as np
from .clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from .clip.model import Transformer
_tokenizer = _Tokenizer()
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from collections import OrderedDict
import torch.nn.functional as F
# from visualizer import get_local
from torchreid.utils.constants import *
from diffusers import AutoencoderKL
# from DiT.models import DiT_XL_2 # 假设你将 DiT 代码放在此路径
# ==============================================================
# 终极暴力寻址：直接在 profd.py 内部强行将 ProFD_v2 根目录加入系统路径
# ==============================================================
import sys
import os
import torch.utils.checkpoint as checkpoint
import functools  # 🚀 必须在文件顶部或此处引入
# __file__ 是当前 profd.py 的路径 (.../ProFD_v2/torchreid/models/profd.py)
_current_dir = os.path.dirname(os.path.abspath(__file__))      # 退到 models/ 目录
_torchreid_dir = os.path.dirname(_current_dir)                 # 退到 torchreid/ 目录
_project_root = os.path.dirname(_torchreid_dir)                # 退到 ProFD_v2/ 根目录

if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# 寻址完毕，直接导入（哪怕在天涯海角也能找到）
from DiT.models import DiT_XL_2
# ==============================================================
from torchreid.models.clip.transformer import get_2d_sincos_pos_embed_rectangular
class BNClassifier(nn.Module):
    # Source: https://github.com/upgirlnana/Pytorch-Person-REID-Baseline-Bag-of-Tricks
    def __init__(self, in_dim, class_num):
        super(BNClassifier, self).__init__()

        self.in_dim = in_dim
        self.class_num = class_num

        self.bn = nn.BatchNorm1d(self.in_dim)
        self.bn.bias.requires_grad_(False)  # BoF: this doesn't have a big impact on perf according to author on github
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
                nn.init.normal_(m.weight, 0, 0.001)  # ResNet = 0.01, Bof and ISP-reid = 0.001
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


########################################
#            Pooling heads             #
########################################

def init_part_attention_pooling_head(normalization, pooling, dim_reduce_output):
    if pooling == 'gap':
        parts_attention_pooling_head = GlobalAveragePoolingHead(dim_reduce_output, normalization)
    elif pooling == 'gmp':
        parts_attention_pooling_head = GlobalMaxPoolingHead(dim_reduce_output, normalization)
    elif pooling == 'gwap':
        parts_attention_pooling_head = GlobalWeightedAveragePoolingHead(dim_reduce_output, normalization)
    else:
        raise ValueError('pooling type {} not supported'.format(pooling))
    return parts_attention_pooling_head


class GlobalMaskWeightedPoolingHead(nn.Module):
    def __init__(self, depth, normalization='identity'):
        super().__init__()
        if normalization == 'identity':
            self.normalization = nn.Identity()
        elif normalization == 'batch_norm_3d':
            self.normalization = torch.nn.BatchNorm3d(depth, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        elif normalization == 'batch_norm_2d':
            self.normalization = torch.nn.BatchNorm2d(depth, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        elif normalization == 'batch_norm_1d':
            self.normalization = torch.nn.BatchNorm1d(depth, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        else:
            raise ValueError('normalization type {} not supported'.format(normalization))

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
            if isinstance(m, nn.BatchNorm1d) or isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.001)  # ResNet = 0.01, Bof and ISP-reid = 0.001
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
        part_masks_sum = torch.sum(part_masks.flatten(0, 1), dim=(-2, -1))
        part_masks_sum = torch.clamp(part_masks_sum, min=1e-6)
        parts_features_avg = torch.div(parts_features, part_masks_sum)
        parts_features = parts_features_avg.view(N, M, -1)
        return parts_features

class PromptEncoderWithoutPositionemb(nn.Module):
    def __init__(self, prompt_num=17,
                 transformer_width=512,
                 transformer_heads=8,
                 transformer_layers=1,
                 embed_dim=1024,
                 pretrained=None, **kwargs):
        super().__init__()

        self.pretrained = pretrained

        self.prompt_num = prompt_num

        self.transformer = Transformer(
            width=transformer_width,
            layers=transformer_layers,
            heads=transformer_heads,
            attn_mask=None
        )

        self.embed_dim = embed_dim

        # self.positional_embedding = nn.Parameter(torch.empty(self.prompt_num, transformer_width))
        self.ln_final = nn.LayerNorm(transformer_width)
        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))

    def init_weights(self, pretrained=None):
        return None

    def forward(self, prompt_emb):
        B, K, C = prompt_emb.shape

        x = prompt_emb
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x)
        x = x.reshape(B, K, self.embed_dim)
        return x

class TransformerDecoderLayer(nn.Module):
    def __init__(
            self,
            d_model,
            nhead,
            dropout=0.1,
    ):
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
            nn.Linear(d_model * 4, d_model)
        )

    def forward(self, x, mem):
        q = k = v = self.norm1(x)
        x = x + self.self_attn(q, k, v)[0]
        q = self.norm2(x)
        x = x + self.cross_attn(q, mem, mem)[0]
        x = x + self.dropout(self.mlp(self.norm3(x)))
        return x


class ContextDecoder(nn.Module):
    def __init__(self,
                 transformer_width=256,
                 transformer_heads=4,
                 transformer_layers=6,
                 visual_dim=1024,
                 dropout=0.1,
                 **kwargs):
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
            TransformerDecoderLayer(transformer_width, transformer_heads, dropout) for _ in range(transformer_layers)
        ])

        self.out_proj = nn.Sequential(
            nn.LayerNorm(transformer_width),
            nn.Linear(transformer_width, visual_dim)
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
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

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0], device=x.device), tokenized_prompts.argmax(dim=-1).to(x.device)] @ self.text_projection
        return x



class build_transformer(nn.Module):
    def __init__(self, num_classes,camera_num=0,view_num=0, cfg= None):
        super(build_transformer, self).__init__()
        self.model_cfg = cfg.model.bpbreid
        self.model_name = cfg.model.bpbreid.backbone
        self.parts_num = self.model_cfg.masks.parts_num
        self.num_classes = num_classes
        self.upsample = self.model_cfg.upsample
        # use shared weights/parameters between each part branch for the identity classifier
        self.shared_parts_id_classifier = self.model_cfg.shared_parts_id_classifier
        # use continuous or binary visibility scores at train time:
        self.training_binary_visibility_score = self.model_cfg.training_binary_visibility_score
        # use continuous or binary visibility scores at test time:
        self.testing_binary_visibility_score = self.model_cfg.testing_binary_visibility_score

        if self.model_name == 'ViT-B-16':
            self.in_planes = 768
            self.in_planes_proj = 512
        elif self.model_name == 'RN50':
            self.in_planes = 2048
            self.in_planes_proj = 1024
        self.num_classes = num_classes
        self.sie_coe = cfg.model.bpbreid.SIE_COE

        if self.model_name == 'ViT-B-16' and cfg.model.bpbreid.SIE_CAMERA:
            self.cam_num = camera_num
            self.view_num = view_num
            if camera_num>0 or view_num>0:
                print('camera_num: {}, view_num: {}'.format(camera_num, view_num))
            if camera_num > 1 and view_num > 1:
                self.sie_embed = nn.Parameter(torch.zeros(camera_num * view_num, 1, self.in_planes))
                trunc_normal_(self.sie_embed, std=.02)
                print('camera number is : {} and viewpoint number is : {}'.format(camera_num, view_num))
                print('using SIE_Lambda is : {}'.format(self.sie_coe))
            elif camera_num > 1:
                self.sie_embed = nn.Parameter(torch.zeros(camera_num, 1, self.in_planes))
                trunc_normal_(self.sie_embed, std=.02)
                print('camera number is : {}'.format(camera_num))
                print('using SIE_Lambda is : {}'.format(self.sie_coe))
            elif view_num > 1:
                self.sie_embed = nn.Parameter(torch.zeros(view_num, 1, self.in_planes))
                trunc_normal_(self.sie_embed, std=.02)
                print('viewpoint number is : {}'.format(view_num))
                print('using SIE_Lambda is : {}'.format(self.sie_coe))


        self.prompt_encoder = PromptEncoderWithoutPositionemb(prompt_num=self.parts_num + 1, transformer_width=512,
                                                              transformer_heads=8, transformer_layers=1, embed_dim=512)
        self.context_decoder = ContextDecoder(transformer_width=256, transformer_heads=4, transformer_layers=3,
                                              visual_dim=512, dropout=0.1)

        # Init pooling layers
        self.dim_reduce_output=512
        self.global_pooling_head = nn.AdaptiveAvgPool2d(1)
        self.foreground_attention_pooling_head = GlobalAveragePoolingHead(self.dim_reduce_output)
        self.background_attention_pooling_head = GlobalAveragePoolingHead(self.dim_reduce_output)
        self.parts_attention_pooling_head = init_part_attention_pooling_head(self.model_cfg.normalization,
                                                                             self.model_cfg.pooling,
                                                                             self.dim_reduce_output)
        # Init id classifier
        self.global_identity_classifier = BNClassifier(self.dim_reduce_output, self.num_classes)
        self.background_identity_classifier = BNClassifier(self.dim_reduce_output, self.num_classes)
        self.foreground_identity_classifier = BNClassifier(self.dim_reduce_output, self.num_classes)
        self.concat_parts_identity_classifier = BNClassifier(self.parts_num * self.dim_reduce_output, self.num_classes)
        if self.shared_parts_id_classifier:
            # the same identity classifier weights are used for each part branch
            self.parts_identity_classifier = BNClassifier(self.dim_reduce_output, self.num_classes)
        else:
            # each part branch has its own identity classifier
            self.parts_identity_classifier = nn.ModuleList(
                [
                    BNClassifier(self.dim_reduce_output, self.num_classes)
                    for _ in range(self.parts_num)
                ]
            )
        #after pooling dim reduce layer
        spatial_feature_size = 768
        self.global_after_pooling_dim_reduce = AfterPoolingDimReduceLayer(spatial_feature_size, self.dim_reduce_output)
        self.foreground_after_pooling_dim_reduce = AfterPoolingDimReduceLayer(spatial_feature_size, self.dim_reduce_output)
        self.background_after_pooling_dim_reduce = AfterPoolingDimReduceLayer(spatial_feature_size, self.dim_reduce_output)
        self.parts_after_pooling_dim_reduce = AfterPoolingDimReduceLayer(spatial_feature_size, self.dim_reduce_output)

        self.h_resolution = int((cfg.data.height - 16) // cfg.model.bpbreid.stride_size[0] + 1)
        self.w_resolution = int((cfg.data.width - 16) // cfg.model.bpbreid.stride_size[1] + 1)
        self.vision_stride_size = cfg.model.bpbreid.stride_size
        clip_model = load_clip_to_cpu(cfg, self.model_name, self.h_resolution, self.w_resolution,
                                      self.vision_stride_size, self.num_classes)
        clip_model.to("cuda")

        self.image_encoder = clip_model.visual

        self.pose_prompt_learner = PromptLearnerPose(cfg, clip_model)
        self.text_encoder = TextEncoder(clip_model)
        scale = 768 ** -0.5
        self.visual_projector = nn.Parameter(scale * torch.randn(768, 768))

        # ==========================================
        # Diff-Feat 模块初始化 (端到端双模型联合特征器)
        # ==========================================
        # 1. 读取总开关 (兼容未配置该参数的情况)
        self.enable_diff_feat = getattr(cfg.model.bpbreid.diff_feat, 'enable', False)
        self.use_shortcut_fused=getattr(cfg.model.bpbreid.diff_feat, 'use_shortcut_fused', False)
        self.use_dynamic_prompt=getattr(cfg.model.bpbreid.diff_feat, 'use_dynamic_prompt', False)
        self.pure_dit_parts = getattr(cfg.model.bpbreid.diff_feat, 'pure_dit_parts', False)
        # 👇 [就是缺了这一行！请务必补上！] 2. 读取独立分类器开关
        self.use_separate_classifier = getattr(cfg.model.bpbreid.diff_feat, 'use_separate_classifier', False)
        print(f"🌟 [Diff-Feat] 增强模块全局状态: {'🟢 ON' if self.enable_diff_feat else '🔴 OFF'}")

        if self.enable_diff_feat:
            # 1. 挂载稳定性极佳的 SOTA VAE 并彻底冻结
            # 可能的路径列表（按优先级）
            possible_paths = [
                "/home/Xiexiaohao/Py_Project/sd-vae-ft-mse",
                "/home/xxh/Py_Project/sd-vae-ft-mse",
                "sd-vae-ft-mse",  # 当前工作目录
            ]

            sd_vae_ckpt_path = ''
            for path in possible_paths:
                if os.path.exists(path):
                    sd_vae_ckpt_path = path
                    print(f"✅ 找到 sd_vae 权重，正在加载 {sd_vae_ckpt_path} ...")
                    break
            self.vae = AutoencoderKL.from_pretrained(sd_vae_ckpt_path)

            self.vae.eval()
            self.vae.to(torch.float16)  # 👈 加上这行，直接把 VAE 显存砍半！
            for param in self.vae.parameters():
                param.requires_grad = False
            # 🚀 救命修复 2：开启 VAE 切片机制，显存峰值直线下降，性能 0 损失！
            self.vae.enable_slicing()
            # # 2. 挂载 DiT-XL/2 (后续可开放 Layer 11/12 参数进行联合微调)
            # self.dit_encoder = DiT_XL_2(pretrained=True)
            # # 3. 计算矩形分辨率下的 Patch 维度并重置 DiT 位置编码
            # # 假设原始图像为 256x128
            # # VAE 下采样倍率为 8 -> Latent 为 32x16
            # # DiT Patch size 为 2 -> Token 序列维度为 16x8 (即 grid_h=16, grid_w=8)
            # self.grid_h = cfg.data.height // 16
            # self.grid_w = cfg.data.width // 16
            # num_patches = self.grid_h * self.grid_w
            # # 覆盖原有的正方形 pos_embed
            # self.dit_encoder.pos_embed = nn.Parameter(
            #     torch.zeros(1, num_patches, 1152), requires_grad=False
            # )
            # pos_embed_rect = get_2d_sincos_pos_embed_rectangular(1152, self.grid_h, self.grid_w)
            # self.dit_encoder.pos_embed.data.copy_(torch.from_numpy(pos_embed_rect).float().unsqueeze(0))

            # # ==========================================
            # # 1. 实例化 DiT (去掉导致报错的 pretrained 参数)
            # # ==========================================
            # self.dit_encoder = DiT_XL_2()
            #
            # # ==========================================
            # # 2. 宽容加载官方权重 (解决随机初始化问题)
            # # ==========================================
            # ckpt_path = "/home/Xiexiaohao/Py_Project/ProFD_v2/DiT/pre_train/DiT-XL-2-256x256.pt"
            # if os.path.exists(ckpt_path):
            #     print(f"✅ 找到 DiT 权重，正在加载 {ckpt_path} ...")
            #     # 官方权重带有 ema，我们使用 ema 权重
            #     state_dict = torch.load(ckpt_path, map_location="cpu")
            #     if "ema" in state_dict:
            #         state_dict = state_dict["ema"]
            #     elif "model" in state_dict:
            #         state_dict = state_dict["model"]
            #
            #     # ⚠️ 极其重要：strict=False！
            #     # 因为我们的类别数不同，且马上要魔改 pos_embed 形状，必须允许不匹配！
            #     self.dit_encoder.load_state_dict(state_dict, strict=False)
            #     print("✅ DiT 官方预训练权重加载完毕！")
            # else:
            #     print(f"🚨 警告: 找不到 {ckpt_path}！DiT 将随机初始化，特征提取将失效！")
            #
            # # ==========================================
            # # 3. 覆盖二维矩形位置编码 (必须在加载权重【之后】进行)
            # # ==========================================
            # # 计算当前矩形分辨率下的 Patch 维度 (原始图像 / 16)
            # self.grid_h = cfg.data.height // 16
            # self.grid_w = cfg.data.width // 16
            # num_patches = self.grid_h * self.grid_w
            #
            # # 强制替换为适合当前分辨率的矩形位置编码
            # self.dit_encoder.pos_embed = nn.Parameter(
            #     torch.zeros(1, num_patches, 1152), requires_grad=False
            # )
            # pos_embed_rect = get_2d_sincos_pos_embed_rectangular(1152, self.grid_h, self.grid_w)
            # self.dit_encoder.pos_embed.data.copy_(torch.from_numpy(pos_embed_rect).float().unsqueeze(0))
            # ==========================================
            # 1. 实例化 DiT (先用默认的方形尺寸骗过它的初始化检查)
            # ==========================================
            latent_h = cfg.data.height // 8  # 256 // 8 = 32
            latent_w = cfg.data.width // 8  # 128 // 8 = 16

            # ⚠️ 极其关键：传 32 (正方形) 让它安稳度过带有硬编码开方的初始化！
            self.dit_encoder = DiT_XL_2(input_size=32)

            # # ==========================================
            # # 2. 宽容加载官方权重
            # # ==========================================
            # # ckpt_path = "DiT-XL-2-256x256.pt"
            # ckpt_path = "/home/Xiexiaohao/Py_Project/ProFD_v2/DiT/pre_train/DiT-XL-2-256x256.pt"
            # 可能的路径列表（按优先级）
            possible_paths = [
                "/home/xxh/Py_Project/ProFD_v2/DiT/pre_train/DiT-XL-2-256x256.pt",
                "/home/Xiexiaohao/Py_Project/ProFD_v2/DiT/pre_train/DiT-XL-2-256x256.pt",
                "DiT-XL-2-256x256.pt",  # 当前工作目录
            ]
            ckpt_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    ckpt_path = path
                    break
            if ckpt_path is not None:
                print(f"✅ 找到 DiT 权重，正在加载 {ckpt_path} ...")
                state_dict = torch.load(ckpt_path, map_location="cpu")
                if "ema" in state_dict:
                    state_dict = state_dict["ema"]
                elif "model" in state_dict:
                    state_dict = state_dict["model"]

                # strict=False 完美加载所有卷积和Transformer权重，静默跳过稍后要覆盖的部分
                self.dit_encoder.load_state_dict(state_dict, strict=False)
                print("✅ DiT 官方预训练权重加载完毕！")
            else:
                print(f"🚨 警告: 找不到 {ckpt_path}！DiT 将随机初始化！")

            # ==========================================
            # 3. ⭐️ 核心破解：动态劫持并篡改底层 PatchEmbed 的认知 ⭐️
            # ==========================================
            self.grid_h = latent_h // 2
            self.grid_w = latent_w // 2
            num_patches = self.grid_h * self.grid_w

            self.dit_encoder.x_embedder.img_size = (latent_h, latent_w)
            self.dit_encoder.x_embedder.grid_size = (self.grid_h, self.grid_w)
            self.dit_encoder.x_embedder.num_patches = num_patches
            self.dit_encoder.unpatchify = lambda x: x

            # =========================================================
            # 👇 [黄金优化 - 动态升级版] 物理截断：切掉不需要的后续网络！
            # =========================================================
            # 读取你想提取的层数索引 (比如 11)
            self.layer_index = cfg.model.bpbreid.diff_feat.layer_index

            # 自动截断：如果索引用 11，我们就保留前 12 个 Block (0 到 11)
            # 这样你在调参时，显存消耗会自动跟着你的层数动态变化，绝不多浪费一丝显存！
            self.dit_encoder.blocks = self.dit_encoder.blocks[:self.layer_index + 1]

            # # 🚨 绝对冻结 DiT
            # self.dit_encoder.eval()
            # for param in self.dit_encoder.parameters():
            #     param.requires_grad = False

            # # ==========================================
            # # 🚀 [终极解封] DiT 局部解冻策略 (PEFT)
            # # ==========================================
            # # 1. 总体设为 eval 并冻结所有参数 (打底)
            # self.dit_encoder.eval()
            # for param in self.dit_encoder.parameters():
            #     param.requires_grad = False
            #
            # self.unfreeze_last_Nlayer = getattr(cfg.model.bpbreid.diff_feat, 'unfreeze_last_Nlayer', 0)
            # # 2. 🎯 精准解冻：只解冻倒数第 1 个 Block (即你提取特征的 layer_index 层)
            # # 这一步让 DiT 在提取特征的最后关头，能根据 ReID 的 Loss 调整特征分布！
            # if self.unfreeze_last_Nlayer > 0:
            #     self.dit_encoder.blocks[-self.unfreeze_last_Nlayer].train()  # 将这一层设为训练模式
            #     for param in self.dit_encoder.blocks[-self.unfreeze_last_Nlayer:].parameters():
            #         param.requires_grad = True
            # # =========================================================
            # # 👇 [黄金优化 - 动态升级版] 物理截断：切掉不需要的后续网络！
            # # =========================================================
            # self.layer_index = cfg.model.bpbreid.diff_feat.layer_index
            # self.dit_encoder.blocks = self.dit_encoder.blocks[:self.layer_index + 1]
            # # ==========================================
            # # 🚀 [终极解封] DiT 高级 Adapter 解冻策略 (PEFT)
            # # ==========================================
            # # 1. 总体设为 eval 并冻结所有参数 (打底)
            # self.dit_encoder.eval()
            # self.unfreeze_last_Nlayer = getattr(cfg.model.bpbreid.diff_feat, 'unfreeze_last_Nlayer', 0)
            # self.unfreeze_last_Nlayer = min(self.unfreeze_last_Nlayer, self.layer_index)
            # # 2. 精准的按名解冻遍历 (借鉴你上一版 CLIP 的调参精髓)
            # for name, param in self.dit_encoder.named_parameters():
            #     is_trainable = False  # 默认全部冻结
            #
            #     # ------------------------------------------------
            #     # 策略 A：最后一层 (layer_index) 全解冻
            #     # 必须保留，让模型在输出特征前有一次完整的 ReID 空间映射
            #     # ------------------------------------------------
            #     if f"blocks.{self.layer_index}." in name:
            #         is_trainable = True
            #
            #     # ------------------------------------------------
            #     # 策略 B：DiT 原生 Adapter (adaLN 调制层) 解冻
            #     # 极其关键！让 0 到 layer_index 所有的调制层都参与学习
            #     # 它能在不破坏 DiT 预训练 Attention 模式的前提下，轻微旋转特征空间
            #     # ------------------------------------------------
            #     elif "adaLN_modulation" in name or "norm" in name:
            #         is_trainable = True
            #     # ------------------------------------------------
            #     # 策略 C：隐式 Adapter (投影层) 解冻
            #     # 解冻所有保留层中的 Attention 输出投影和 MLP 输出投影
            #     # ------------------------------------------------
            #     elif "proj" in name:
            #         is_trainable = True
            #     # ------------------------------------------------
            #     # 策略 D：位置与图像块嵌入层解冻
            #     # 因为我们把正方形输入改成了矩形，让 Patch 和 Pos Embed 适应新分辨率
            #     # ------------------------------------------------
            #     elif "pos_embed" in name or "x_embedder" in name:
            #         is_trainable = True
            #     # 实施状态
            #     param.requires_grad = is_trainable
            #
            #     # ⚠️ 确保被解冻的模块在训练时处于 train() 模式 (启用 Dropout/Norm等)
            #     if is_trainable:
            #         # 获取该参数所在的子模块并设为 train
            #         # 由于参数直接挂在模块下，我们可以粗略地将整个网络底层的一些训练行为打开
            #         # 但最好是依赖 requires_grad 的自动求导机制
            #         pass
            #         # 为了安全起见，将被全解冻的最后一层显式设为 train()
            #     # ==========================================
            #     # 🚀 第二斧：只把不需要更新的死权重转为 FP16！
            #     # autocast 会完美兼容它们的混合精度运算，数学上 100% 等价
            #     # ==========================================
            #     if not is_trainable:
            #         param.data = param.data.half()
            # self.dit_encoder.blocks[-self.unfreeze_last_Nlayer:].train()

            # 1. 总体设为 eval 并冻结所有参数 (打底)
            self.dit_encoder.eval()
            self.unfreeze_last_Nlayer = getattr(cfg.model.bpbreid.diff_feat, 'unfreeze_last_Nlayer', 0)
            # ==========================================
            # 🌟 修复 1：安全边界 (layer_index 是 0 基底，总层数要 + 1)
            # ==========================================
            self.unfreeze_last_Nlayer = min(self.unfreeze_last_Nlayer, self.layer_index + 1)
            # 计算出：究竟从第几个 Block 开始全解冻？
            unfreeze_start_idx = (self.layer_index + 1) - self.unfreeze_last_Nlayer
            # 2. 精准的按名解冻遍历
            for name, param in self.dit_encoder.named_parameters():
                is_trainable = False  # 默认全部冻结
                # ------------------------------------------------
                # 策略 A：解冻最后的 N 层 (动态解析层数)
                # ------------------------------------------------
                if "blocks." in name:
                    # 巧妙提取出当前层数数字，比如 "blocks.10.attn..." 提取出 10
                    block_idx = int(name.split("blocks.")[1].split(".")[0])
                    # 如果当前层数大于等于起始层，则全解冻！
                    if block_idx >= unfreeze_start_idx:
                        is_trainable = True
                # ------------------------------------------------
                # 策略 B：DiT 原生 Adapter (adaLN 调制层) 解冻
                # ------------------------------------------------
                elif "adaLN_modulation" in name or "norm" in name:
                    is_trainable = True
                # ------------------------------------------------
                # 策略 C：隐式 Adapter (投影层) 解冻
                # ------------------------------------------------
                elif "proj" in name:
                    is_trainable = True
                # ------------------------------------------------
                # 策略 D：位置与图像块嵌入层解冻
                # ------------------------------------------------
                elif "pos_embed" in name or "x_embedder" in name:
                    is_trainable = True
                # 实施状态
                param.requires_grad = is_trainable
                # ==========================================
                # 🚀 第二斧：只把不需要更新的死权重转为 FP16！
                # autocast 会完美兼容它们的混合精度运算，数学上 100% 等价
                # ==========================================
                if not is_trainable:
                    param.data = param.data.half()
            # ==========================================
            # 🌟 修复 3：防止 [-0:] 造成的全员开启 Bug
            # 只有真正需要解冻层数大于 0 时，才去拨动 train() 模式
            # ==========================================
            if self.unfreeze_last_Nlayer > 0:
                self.dit_encoder.blocks[-self.unfreeze_last_Nlayer:].train()

            # # ==========================================
            # # 🚀 [暴力美学] DiT 截断后全量微调 (Full Fine-Tuning)
            # # ==========================================
            # # 直接把截断后保留下来的所有 DiT 结构设为训练模式，并全量解冻梯度
            # self.dit_encoder.train()
            # for param in self.dit_encoder.parameters():
            #     param.requires_grad = True




            # ==========================================
            # 4. 覆盖二维矩形位置编码
            # ==========================================
            # 强行覆盖掉它刚才错误生成的正方形位置编码
            self.dit_encoder.pos_embed = nn.Parameter(
                torch.zeros(1, num_patches, 1152), requires_grad=False
            )
            pos_embed_rect = get_2d_sincos_pos_embed_rectangular(1152, self.grid_h, self.grid_w)
            self.dit_encoder.pos_embed.data.copy_(torch.from_numpy(pos_embed_rect).float().unsqueeze(0))
            # 3. 🎯 精准解冻：解冻 DiT 的位置编码 (可选，让它适应 ReID 的分辨率)
            if hasattr(self.dit_encoder, 'pos_embed') and self.dit_encoder.pos_embed is not None:
                self.dit_encoder.pos_embed.requires_grad = True

            # 4. 投影层 (对应 Diff-Feat 的 Linear Addition，将两路模型映射到 512 维)
            # self.dit_proj = nn.Sequential(
            #     nn.LayerNorm(1152),
            #     nn.Linear(1152, 512, bias=False)
            # )
            # # 👇 [加入这行救命代码] 零初始化投影层最后一步
            # # 确保在 Epoch 0 时，proj_dit 输出全为 0，fused = clip_feat + 0
            # # 这样网络会平滑地从纯 CLIP 基线开始，慢慢学习融合 DiT 特征
            # nn.init.constant_(self.dit_proj[1].weight, 0)
            # 为“直接相加”准备对应的双投影层
            self.dit_proj_768 = nn.Sequential(nn.LayerNorm(1152), nn.Linear(1152, 768, bias=False))
            self.dit_proj_512 = nn.Sequential(nn.LayerNorm(1152), nn.Linear(1152, 512, bias=False))
            # nn.init.constant_(self.dit_proj_768[1].weight, 0)
            # nn.init.constant_(self.dit_proj_512[1].weight, 0)
            # 🚨 修复 1：绝对不能用 0 初始化！改用微小的标准差初始化，保证特征有方向
            trunc_normal_(self.dit_proj_768[1].weight, std=0.02)
            trunc_normal_(self.dit_proj_512[1].weight, std=0.02)


            # 🚨 [删除] 彻底删掉下面这块 self.clip_proj 的代码！self.clip_proj 是一个随机初始化的线性层！你把完美对齐的 CLIP 视觉特征通过一个随机矩阵乘法，强行扭曲到了一个未知的空间，然后拿这个扭曲的特征去和原生的文本特征算点积！
            # self.clip_proj = nn.Sequential(
            #     nn.LayerNorm(self.in_planes_proj),  # ViT-B 是 512
            #     nn.Linear(self.in_planes_proj, 512, bias=False)
            # )

            # # 预先计算加噪用的 alpha_t 和 sigma_t (以 t=30 为例)
            # # 实际代码中可用 diffusion scheduler 提取，这里使用简化常数加速推理
            # self.t_diff = 30
            # self.alpha_t = 0.985  # 根据 Linear Scheduler 换算出的标量 (示例值)
            # self.sigma_t = 0.172  # 根据 Linear Scheduler 换算出的标量 (示例值)
            # =========================================================
            # 动态读取 Timestep，并严格按照 DiT 的 Linear Schedule 自动推导加噪系数
            # =========================================================
            self.t_diff = cfg.model.bpbreid.diff_feat.timestep

            # 1. 完美复刻 DiT 的 Linear Beta Schedule (1000步, 0.0001 -> 0.02)
            betas = torch.linspace(0.0001, 0.02, 1000, dtype=torch.float64)

            # 2. 计算累积乘积 alphas_cumprod
            alphas = 1.0 - betas
            alphas_cumprod = torch.cumprod(alphas, dim=0)

            # 3. 精准提取当前 timestep 的 alpha_t 和 sigma_t (还原为 float32 加速计算)
            # 注意：timestep 索引从 0 开始，所以 t=30 对应的索引就是 30
            self.alpha_t = torch.sqrt(alphas_cumprod[self.t_diff]).float().item()
            self.sigma_t = torch.sqrt(1.0 - alphas_cumprod[self.t_diff]).float().item()
            # 可选项：独立分类器
            if self.use_separate_classifier:
                self.dit_global_classifier = BNClassifier(512, self.num_classes)
                self.dit_background_classifier = BNClassifier(512, self.num_classes)
                self.dit_foreground_classifier = BNClassifier(512, self.num_classes)
                self.dit_concat_parts_classifier = BNClassifier(self.parts_num * 512, self.num_classes)
                if self.shared_parts_id_classifier:
                    self.dit_parts_classifier = BNClassifier(512, self.num_classes)
                else:
                    self.dit_parts_classifier = nn.ModuleList(
                        [BNClassifier(512, self.num_classes) for _ in range(self.parts_num)])
            print(f"🌟 [Diff-Feat] 设定步长 t={self.t_diff} | 自动推导加噪系数: Alpha={self.alpha_t:.5f}, Sigma={self.sigma_t:.5f}")
            # ==========================================
            # 🚀 [新增] DiT 专属的 文本-视觉交叉解码器
            # 用于让 Diff-Feat/ProFD 的文本提示去吸收 DiT 的纹理特征
            # ==========================================
            self.dit_context_decoder = ContextDecoder(
                transformer_width=256,
                transformer_heads=4,
                transformer_layers=1,  # DiT 只需要轻量级的一层融合即可
                visual_dim=512,
                dropout=0.1
            )

            # 可学习门控参数（控制提纯后的 DiT 局部特征注入比例）
            self.gamma_parts = nn.Parameter(torch.zeros(1))
            # ==========================================
            # 🚀 [新增] Cross-Attention 智能融合模块
            # ==========================================
            # batch_first=True 是必须的，因为你的维度是 [Batch, Seq_len, Dim]
            self.fusion_attn_768 = nn.MultiheadAttention(embed_dim=768, num_heads=8, batch_first=True)
            self.fusion_attn_512 = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
            self.fusion_attn_global = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)

            # 🚨 核心护城河：初始化为 0，防止刚开始训练时特征空间崩塌
            self.gamma_768 = nn.Parameter(torch.zeros(1))
            self.gamma_512 = nn.Parameter(torch.zeros(1))
            self.gamma_global = nn.Parameter(torch.zeros(1))

            # 满血版级联融合网络 (调参接口全开)
            self.deep_fusion_net = CascadedBiFusionNetwork(
                num_layers=cfg.model.bpbreid.diff_feat.shortcut_num_layers,  #shortcut_fusion网络堆叠层数N # 尝试 1, 2, 3
                embed_dim=512,
                strategy_a_alt=cfg.model.bpbreid.diff_feat.shortcut_strategy_a_alt,  # 如果 N 大于 3，建议设为 True
                strategy_b_drop=cfg.model.bpbreid.diff_feat.shortcut_strategy_b_drop,  # 维持 0.1 防过拟合
                strategy_c_late=cfg.model.bpbreid.diff_feat.shortcut_strategy_c_late,  # 如果 N 大于 3，可以设为 N-2
                expand_ratio=cfg.model.bpbreid.diff_feat.shortcut_expand_ratio,  #深度卷积块通道数的扩展比例
                # 🌟 新增：从配置文件动态读取，默认 False
                use_checkpoint=getattr(cfg.model.bpbreid.diff_feat, 'use_checkpoint', False)
            )
            # 满血版级联融合网络 (调参接口全开)
            self.deep_fusion_net_768 = CascadedBiFusionNetwork(
                num_layers=cfg.model.bpbreid.diff_feat.shortcut_num_layers,  # shortcut_fusion网络堆叠层数N # 尝试 1, 2, 3
                embed_dim=768,
                strategy_a_alt=cfg.model.bpbreid.diff_feat.shortcut_strategy_a_alt,  # 如果 N 大于 3，建议设为 True
                strategy_b_drop=cfg.model.bpbreid.diff_feat.shortcut_strategy_b_drop,  # 维持 0.1 防过拟合
                strategy_c_late=cfg.model.bpbreid.diff_feat.shortcut_strategy_c_late,  # 如果 N 大于 3，可以设为 N-2
                expand_ratio=cfg.model.bpbreid.diff_feat.shortcut_expand_ratio,
                # 🌟 新增：从配置文件动态读取，默认 False
                use_checkpoint=getattr(cfg.model.bpbreid.diff_feat, 'use_checkpoint', False)
            )
        # self.parts_num 通常是 8 (eight) 或 5 (five_v)
        # 为每个局部特征准备一个 512 -> 1 的降维打分器
        if getattr(self, 'enable_diff_feat', False) and getattr(self, 'use_separate_classifier', False):
            self.IAI = nn.ModuleList([nn.Linear(1024, 1) for _ in range(self.parts_num)])
        else:
            self.IAI = nn.ModuleList([nn.Linear(512, 1) for _ in range(self.parts_num)])
        # 记得初始化权重，防止初期 Loss 震荡
        for m in self.IAI:
            nn.init.normal_(m.weight, std=0.001)
            nn.init.constant_(m.bias, 0)

        # ==========================================
        # 🚀 新增：实验性特征消融控制开关
        # ==========================================
        self.use_fused_for_context = getattr(cfg.model.bpbreid.diff_feat, 'use_fused_for_context', False)
        self.use_fused_for_pooling = getattr(cfg.model.bpbreid.diff_feat, 'use_fused_for_pooling', False)
        # 👇 补上用来控制 Mask 生成的开关
        self.use_fused_for_mask = getattr(cfg.model.bpbreid.diff_feat, 'use_fused_for_mask', True)
    def forward(self, x=None, cam_label=None, view_label=None, external_parts_masks=None):

        if self.model_name == 'RN50':
            image_features_last, image_features, image_features_proj = self.image_encoder(x)
            img_feature_last = nn.functional.avg_pool2d(image_features_last, image_features_last.shape[2:4]).view(
                x.shape[0], -1)
            img_feature = nn.functional.avg_pool2d(image_features, image_features.shape[2:4]).view(x.shape[0], -1)
            img_feature_proj = image_features_proj[0]


        elif self.model_name == 'ViT-B-16':

            # 优雅的接口式修改：只有当模型真正初始化了该属性（即开启了 SIE 配置）时才执行

            if hasattr(self, 'sie_embed'):


                if cam_label != None and view_label != None and self.cam_num > 0 and self.view_num > 0:
                    cv_embed = self.sie_coe * self.sie_embed[cam_label * self.view_num + view_label]

                elif cam_label != None and self.cam_num > 0:
                    cv_embed = self.sie_coe * self.sie_embed[cam_label]

                elif view_label != None and self.view_num > 0:
                    cv_embed = self.sie_coe * self.sie_embed[view_label]
                else:
                    cv_embed = None
                # ==========================================
                # 🚀 补丁：挤掉多余的维度，[64, 1, 768] -> [64, 768]
                # ==========================================
                if cv_embed is not None:
                    cv_embed = cv_embed.squeeze(1)
                # import pdb
                # pdb.set_trace()
            else:
                # 配置中未开启该功能，安全熔断
                cv_embed = None
            # import pdb
            # pdb.set_trace()
            #Global spatial_features
            image_features_last, image_features, image_features_proj = self.image_encoder(x, cv_embed)
            spatial_features = image_features @ self.visual_projector
            # spatial_features = image_features
            spatial_features = spatial_features[:, 1:, :]
            spatial_image_features_proj = image_features_proj[:, 1:, :]
            N, _, _ = spatial_features.shape
            # ==========================================
            # 🚀 核心解耦 1：备份纯正的 CLIP 特征 (不受任何 DiT 污染)
            # ==========================================
            pure_spatial_clip_features = spatial_features.clone()
            pure_spatial_image_features_proj = spatial_image_features_proj.clone()

            global_embeddings = image_features_proj[:, 0]
            # ==========================================
            # 🟢 [新增] 接口式：Diff-Feat 特征提取与融合
            # ==========================================
            if getattr(self, 'enable_diff_feat', False) :
                mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(x.device)
                std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(x.device)
                # x_vae = ((x * std + mean) * 2.0 - 1.0).float()
                # 👈 配合第一斧，将图像转为 half
                x_vae = ((x * std + mean) * 2.0 - 1.0).half()

                with torch.cuda.amp.autocast(enabled=True):
                    with torch.no_grad():
                        latents = self.vae.encode(x_vae).latent_dist.sample().mul_(0.18215)
                        noise = torch.randn_like(latents)
                        noisy_latents = self.alpha_t * latents + self.sigma_t * noise
                        t_tensor = torch.full((N,), self.t_diff, device=x.device, dtype=torch.long)
                        y_null = torch.full((N,), 1000, device=x.device)

                    _, activations = self.dit_encoder(noisy_latents, t_tensor, y_null, ret_activation=True)
                    dit_feat = torch.nan_to_num(activations[f'layer-{self.layer_index}'], nan=0.0, posinf=0.0,
                                                neginf=0.0)
                # ==========================================
                # 🚀 第三斧：即时垃圾回收 (Garbage Collection)
                # 赶紧把庞大的字典和废弃潜变量干掉，别让它们活到大网络的反向传播里！
                # ==========================================
                del latents, noise, noisy_latents, x_vae, activations
                # 强制清空碎片池
                torch.cuda.empty_cache()
                dit_feat = dit_feat.type_as(spatial_features)
                proj_dit_768 = self.dit_proj_768(dit_feat)
                proj_dit_512 = self.dit_proj_512(dit_feat)

                # ====================================================
                # 🚀 跨分辨率兼容核心：全局对齐 DiT 特征到 ViT 空间
                # ====================================================
                B_d, N_d, _ = proj_dit_512.shape
                target_N = self.h_resolution * self.w_resolution
                if N_d != target_N:
                    import math
                    # 1. 自动反推 DiT 特征原本的 2D 高宽 (通常 N_d=128 -> H=16, W=8)
                    W_d = int(math.sqrt(N_d / 2.0))
                    H_d = int(N_d / W_d)
                    # 2. 定义局部插值函数
                    def align_resolution(feat, target_H, target_W):
                        C = feat.shape[-1]
                        feat_2d = feat.transpose(1, 2).view(B_d, C, H_d, W_d)
                        feat_aligned = F.interpolate(feat_2d, size=(target_H, target_W), mode='bicubic',
                                                     align_corners=False)
                        return feat_aligned.flatten(2).transpose(1, 2)
                    # 3. 对 768 和 512 维度的 DiT 投影特征进行全局插值！
                    proj_dit_768 = align_resolution(proj_dit_768, self.h_resolution, self.w_resolution)
                    proj_dit_512 = align_resolution(proj_dit_512, self.h_resolution, self.w_resolution)




                # 缓存 512 维特征供后续可能使用
                self._proj_dit_512_cache = proj_dit_512
                self._dit_global_cache = proj_dit_512.mean(dim=1)

                # # 📌 默认策略：直接相加融合
                # if not getattr(self, 'use_separate_classifier', False) and getattr(self, 'use_shortcut_fused', False):
                #     spatial_features = spatial_features + proj_dit_768
                #     spatial_image_features_proj = spatial_image_features_proj + proj_dit_512
                #     global_embeddings = global_embeddings + self._dit_global_cache
                # 📌 升级策略：交叉注意力智能融合
                if getattr(self, 'use_shortcut_fused',False):
                    # # 1. 768维空间特征：ViT主动查询DiT
                    # attn_out_768, _ = self.fusion_attn_768(
                    #     query=spatial_features,
                    #     key=proj_dit_768,
                    #     value=proj_dit_768
                    # )
                    # spatial_features = spatial_features + self.gamma_768 * attn_out_768
                    spatial_features = self.deep_fusion_net_768(
                        vit_feat=spatial_features,
                        dit_feat=proj_dit_768,
                        H=self.h_resolution,
                        W=self.w_resolution
                    )

                    # # 2. 512维投影特征：ViT主动查询DiT
                    # attn_out_512, _ = self.fusion_attn_512(
                    #     query=spatial_image_features_proj,
                    #     key=proj_dit_512,
                    #     value=proj_dit_512
                    # )
                    # spatial_image_features_proj = spatial_image_features_proj + self.gamma_512 * attn_out_512
                    # 完美替代原先的单层融合
                    spatial_image_features_proj = self.deep_fusion_net(
                        vit_feat=spatial_image_features_proj,
                        dit_feat=proj_dit_512,
                        H=self.h_resolution,
                        W=self.w_resolution
                    )


                    # 3. 全局特征升级：不要只用 DiT 的 mean，让 CLS Token 去 DiT 所有像素里“挑”重点！
                    # 维度变换: [N, 512] -> [N, 1, 512] 匹配 Attention 输入
                    attn_out_global, _ = self.fusion_attn_global(
                        query=global_embeddings.unsqueeze(1),
                        key=proj_dit_512,
                        value=proj_dit_512
                    )
                    global_embeddings = global_embeddings + self.gamma_global * attn_out_global.squeeze(1)
            # # ==========================================
            # # 如果启用了 DiT 并且想用动态 Prompt
            # if getattr(self, 'enable_diff_feat', False) and getattr(self, 'use_dynamic_prompt', False):
            #     # 取 DiT 投影后的全局特征 [N, 512]
            #     dit_global = None
            #     dit_global = proj_dit_512.mean(dim=1)
            #     # 传给 PromptLearner 生成每个 Batch 图片专属的 Prompt
            #     pose_prompts = self.pose_prompt_learner(dit_global)
            #
            #     # 因为 pose_prompts 已经是 [N, n_cls, L, 512] 了，后面直接过 text_encoder
            #     # (注意维度处理要适配你的 text_encoder)
            # else:
            #     pose_prompts = self.pose_prompt_learner()
            # # # Pixels classification and parts attention weights
            # # #pose_prompts = self.pose_prompt_learner()
            # # prompt_embs = self.text_encoder(pose_prompts, self.pose_prompt_learner.tokenized_prompts).unsqueeze(0).expand(N, -1, -1)
            #
            # # 2. 核心：展平 Batch 和 Class 维度 [N * n_cls, L, 512]
            # N, K, L, D = pose_prompts.shape
            # pose_prompts_flat = pose_prompts.view(N * K, L, D)
            # # 3. 展平对应的 tokenized_prompts [N * n_cls, L]
            # tokenized_flat = self.pose_prompt_learner.tokenized_prompts.unsqueeze(0).expand(N, -1, -1).reshape(
            #     N * K, -1)
            # # 4. 走原生的 text_encoder (现在它处理的是扁平的 3D 张量)
            # prompt_embs_flat = self.text_encoder(pose_prompts_flat, tokenized_flat)  # [N*K, 512]
            # # 5. 捏回原来的形状 [N, K, 512]
            # prompt_embs = prompt_embs_flat.view(N, K, D)
            #
            # prompt_embs = self.prompt_encoder(prompt_embs)
            # prompt_embs = self.context_decoder(prompt_embs, spatial_image_features_proj)  # enhance pose prompt embeddings
            # ==========================================
            # 🚀 动态 / 静态 Prompt 隔离生成逻辑
            # ==========================================
            if getattr(self, 'enable_diff_feat', False) and getattr(self, 'use_dynamic_prompt', False):
                dit_global = proj_dit_512.mean(dim=1)
                pose_prompts = self.pose_prompt_learner(dit_global)  # 此时形状为 [N, K, L, D]

                # 🚨 极其关键：用 _ 接收，绝不覆盖外层的图像 Batch Size N！
                _, K, L, D = pose_prompts.shape

                pose_prompts_flat = pose_prompts.view(N * K, L, D)
                tokenized_flat = self.pose_prompt_learner.tokenized_prompts.unsqueeze(0).expand(N, -1,
                                                                                                -1).reshape(
                    N * K, -1)
                prompt_embs_flat = self.text_encoder(pose_prompts_flat, tokenized_flat)
                prompt_embs = prompt_embs_flat.view(N, K, 512)
            else:
                # --- 回退到 100% 原生的 ProFD 基线逻辑 ---
                pose_prompts = self.pose_prompt_learner()

                # 因为修改后的 PromptLearnerPose 返回的是 4D，基线需要 3D，这里做个降维
                if pose_prompts.dim() == 4:
                    pose_prompts = pose_prompts.squeeze(0)  # [1, 6, 77, 512] -> [6, 77, 512]

                prompt_embs = self.text_encoder(pose_prompts, self.pose_prompt_learner.tokenized_prompts)
                prompt_embs = prompt_embs.unsqueeze(0).expand(N, -1, -1)  # 恢复正确的 Batch N

            # --- 统一送入后续解码器（后续代码不变） ---
            prompt_embs = self.prompt_encoder(prompt_embs)
            # # ==========================================
            # # 🚀 核心解耦 2：文本增强必须使用纯净版 CLIP，防止语义崩塌
            # ==========================================
            # 🚀 消融实验 对应解耦2：Context Decoder 用纯净版还是融合版？
            # ==========================================
            # 如果开关为 True，用 DiT 融合后的特征；否则用纯净 CLIP 特征
            ctx_vis_feat = spatial_image_features_proj if self.use_fused_for_context else pure_spatial_image_features_proj
            prompt_embs = self.context_decoder(prompt_embs, ctx_vis_feat)
            norm_prompt_embs = prompt_embs / prompt_embs.norm(dim=-1, keepdim=True)
            # 🚀 消融实验 ：算 Mask 用纯净版还是融合版？
            # ==========================================
            # 如果开关为 True，用融合了 DiT 的特征；否则用原生的纯净 CLIP 特征
            mask_vis_feat = spatial_image_features_proj if getattr(self, 'use_fused_for_mask',True) else pure_spatial_image_features_proj
            # 用选择好的特征去做归一化
            norm_image_features_proj = mask_vis_feat / mask_vis_feat.norm(dim=-1, keepdim=True)

            # 算相似度得到像素级分类得分 (Mask)
            pixels_cls_scores = (torch.matmul(norm_image_features_proj, norm_prompt_embs.permute(0, 2, 1)) * 5).permute(0, 2, 1).reshape(N, self.parts_num + 1, self.h_resolution, self.w_resolution)


            upsample_pixels_cls_scores = nn.functional.interpolate(pixels_cls_scores, [64, 32], mode='bilinear',
                                                     align_corners=True)
            pixels_parts_probabilities = F.softmax(pixels_cls_scores, dim=1)
            # ==========================================
            # 🚀 [核心升级] 借鉴 ProFD 逻辑处理 DiT 特征与遮挡
            # ==========================================
            # if getattr(self, 'enable_diff_feat', False) and hasattr(self, 'pure_dit_parts'):
            # 修改为:
            if getattr(self, 'enable_diff_feat', False) and getattr(self, 'pure_dit_parts', False):
                # 1. 文本读取 DiT：让文本特征 (Query) 去 DiT 视觉特征 (K,V) 里寻址
                dit_prompt_embs = self.dit_context_decoder(prompt_embs, proj_dit_512)

                # 2. 生成 DiT 视角的 Mask：计算包含 DiT 细节的文本与 DiT 像素的相似度
                norm_dit_prompt = dit_prompt_embs / dit_prompt_embs.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                norm_dit_visual = proj_dit_512 / proj_dit_512.norm(dim=-1, keepdim=True).clamp(min=1e-12)

                # 计算出针对 DiT 空间的分数 (N, Parts+1, H, W)
                dit_cls_scores = (torch.matmul(norm_dit_visual, norm_dit_prompt.permute(0, 2, 1)) * 5).permute(0, 2,
                                                                                                               1).reshape(
                    N, self.parts_num + 1, self.h_resolution, self.w_resolution)

                # 得到 DiT 的专属概率图 (遮挡物在这里会被赋予接近 0 的概率)
                dit_probabilities = F.softmax(dit_cls_scores, dim=1)

                # 3. 遮挡屏蔽与特征池化 (Pooling)
                dit_parts_masks = dit_probabilities[:, 1:]  # 取出前景各部位 Mask
                # 维度对齐：[N, L, 512] -> [N, 512, H, W]
                dit_spatial = proj_dit_512.permute(0, 2, 1).reshape(N, -1, self.h_resolution, self.w_resolution)

                # 🚨 最关键的一步：用 Mask 屏蔽 DiT 的遮挡和背景噪声，提取纯净的局部特征
                dit_parts_embeddings = self.parts_attention_pooling_head(dit_spatial, dit_parts_masks)  # [N, K, 512]

                # 将提纯后的 DiT 特征保存，稍后在 pooling 后与 CLIP 的 parts_embeddings 融合
                self._pure_dit_parts = dit_parts_embeddings
            # ==========================================

        background_masks = pixels_parts_probabilities[:, 0]
        parts_masks = pixels_parts_probabilities[:, 1:]

        foreground_masks = parts_masks.max(dim=1)[0]
        global_masks = torch.ones_like(foreground_masks)

        # if external_parts_masks is not None:
        #     # hard masking
        #     external_parts_masks = nn.functional.interpolate(external_parts_masks, (16, 8), mode='bilinear',
        #                                                            align_corners=True)

        # Parts visibility
        if (self.training and self.training_binary_visibility_score) or (not self.training and self.testing_binary_visibility_score):
            pixels_parts_predictions = pixels_parts_probabilities.argmax(dim=1)  # [N, Hf, Wf]
            pixels_parts_predictions_one_hot = F.one_hot(pixels_parts_predictions, self.parts_num + 1).permute(0, 3, 1, 2)  # [N, K+1, Hf, Wf]
            parts_visibility = pixels_parts_predictions_one_hot.amax(dim=(2, 3)).to(torch.bool)  # [N, K+1]
        else:
            parts_visibility = pixels_parts_probabilities.amax(dim=(2, 3))  # [N, K+1]

        background_visibility = parts_visibility[:, 0]  # [N]
        foreground_visibility = parts_visibility.amax(dim=1)  # [N]
        parts_visibility = parts_visibility[:, 1:]  # [N, K]
        concat_parts_visibility = foreground_visibility
        global_visibility = torch.ones_like(foreground_visibility)  # [N]

        # ==========================================
        # 🚀 核心解耦 3：用极其精准的 Mask，去截取 100% 纯净的 CLIP 空间特征！
        # ==========================================
        # 抛弃被污染的 spatial_features，使用我们备份的 pure_spatial_clip_features
        # ==========================================
        # 🚀 消融实验 对应解耦3：最终 Pooling 截取用纯净版还是融合版？
        # ==========================================
        # 如果开关为 True，用被 DiT 融合/污染的 768维特征；否则用纯净的 CLIP 768维特征
        pool_vis_feat = spatial_features if self.use_fused_for_pooling else pure_spatial_clip_features
        # from IPython import embed;embed();quit()
        # 维度转换
        pool_vis_feat = pool_vis_feat.permute(0, 2, 1).reshape(N, -1, self.h_resolution, self.w_resolution)
        # Foreground and background embeddings
        foreground_embeddings = self.foreground_attention_pooling_head(pool_vis_feat,foreground_masks.unsqueeze(1)).flatten(1,                                                                                                        2)  # [N, D]
        background_embeddings = self.background_attention_pooling_head(pool_vis_feat,background_masks.unsqueeze(1)).flatten(1,2)  # [N, D]
        # Part features
        parts_embeddings = self.parts_attention_pooling_head(pool_vis_feat, parts_masks)  # [N, K, D]
        foreground_embeddings = self.foreground_after_pooling_dim_reduce(foreground_embeddings)  # [N, D]

        background_embeddings = self.background_after_pooling_dim_reduce(background_embeddings)  # [N, D]
        parts_embeddings = self.parts_after_pooling_dim_reduce(parts_embeddings)  # [N, M, D]

        # ==========================================
        # 🚀 将完全过滤掉遮挡物的 DiT 特征注入
        # ==========================================
        # if getattr(self, 'enable_diff_feat', False) and hasattr(self, 'pure_dit_parts'):
        # 修改为:
        if getattr(self, 'enable_diff_feat', False) and getattr(self, 'pure_dit_parts', False):
            # 用 Gamma 门控保护，平滑地将纯净的 DiT 高频纹理注入到 CLIP 的部位特征中
            # 因为 _pure_dit_parts 已经被 Mask 过滤过，这里面绝对没有遮挡物的噪声！
            parts_embeddings = parts_embeddings + self.gamma_parts * self._pure_dit_parts
            # import pdb; pdb.set_trace()

        # Concatenated part features
        concat_parts_embeddings = parts_embeddings.flatten(1, 2)  # [N, K*D]

        # Identity classification scores
        bn_global_embeddings, global_cls_score = self.global_identity_classifier(
            global_embeddings)  # [N, D], [N, num_classes]
        bn_background_embeddings, background_cls_score = self.background_identity_classifier(
            background_embeddings)  # [N, D], [N, num_classes]
        bn_foreground_embeddings, foreground_cls_score = self.foreground_identity_classifier(
            foreground_embeddings)  # [N, D], [N, num_classes]
        bn_concat_parts_embeddings, concat_parts_cls_score = self.concat_parts_identity_classifier(
            concat_parts_embeddings)  # [N, K*D], [N, num_classes]
        bn_parts_embeddings, parts_cls_score = self.parts_identity_classification(self.dim_reduce_output, N,
                                                                                  parts_embeddings)  # [N, K, D], [N, K, num_classes]
        # ==========================================
        # 🟢 [新增] 选项：独立分类器融合逻辑
        # ==========================================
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
        # Parts visibility
        parts_visibility_dai = torch.sigmoid(
            torch.cat([item(parts_embeddings[:, i]) for i, item in enumerate(self.IAI)], dim=1))
        # parts_visibility_DAI = parts_visibility_dai+torch.sigmoid(self.DAI(parts_embeddings)).squeeze()
        parts_visibility_DAI = parts_visibility_dai
        parts_visibility_DAI = torch.softmax(parts_visibility_DAI / 0.1, dim=1)
        # ==========================================
        # Outputs
        embeddings = {
            GLOBAL: global_embeddings,  # [N, D]
            BACKGROUND: background_embeddings,  # [N, D]
            FOREGROUND: foreground_embeddings,  # [N, D]
            CONCAT_PARTS: concat_parts_embeddings,  # [N, K*D]
            PARTS: parts_embeddings,  # [N, K, D]
            BN_GLOBAL: bn_global_embeddings,  # [N, D]
            BN_BACKGROUND: bn_background_embeddings,  # [N, D]
            BN_FOREGROUND: bn_foreground_embeddings,  # [N, D]
            BN_CONCAT_PARTS: bn_concat_parts_embeddings,  # [N, K*D]
            BN_PARTS: bn_parts_embeddings,  #  [N, K, D]
            # # 🌟 新增下面这两行“补丁”，骗过 ClusterMemoryAMP 引擎：
            # 'ex_parts': concat_parts_embeddings,
            # 'ex_global': global_embeddings,
            EX_PARTS: concat_parts_embeddings,
        }

        visibility_scores = {
            GLOBAL: global_visibility,  # [N]
            BACKGROUND: background_visibility,  # [N]
            FOREGROUND: foreground_visibility,  # [N]
            CONCAT_PARTS: concat_parts_visibility,  # [N]
            PARTS: parts_visibility,  # [N, K]
            # # 🌟 新增下面这两行“补丁”，骗过 ClusterMemoryAMP 引擎：
            # # 'ex_parts': parts_visibility,
            # 'ex_parts': torch.cat([background_visibility.unsqueeze(1), parts_visibility], dim=1),
            # 'ex_global': global_visibility,
            # # 🌟 [关键补丁] 满足 part_based_engine 548行的测试硬编码需求
            # 'dai': parts_visibility,
            EX_PARTS: torch.cat([background_visibility.unsqueeze(1), parts_visibility], dim=1),
            DAI: parts_visibility_DAI,
        }

        id_cls_scores = {
            GLOBAL: global_cls_score,  # [N, num_classes]
            BACKGROUND: background_cls_score,  # [N, num_classes]
            FOREGROUND: foreground_cls_score,  # [N, num_classes]
            CONCAT_PARTS: concat_parts_cls_score,  # [N, num_classes]
            PARTS: parts_cls_score,  # [N, K, num_classes]
            # # 🌟 新增下面这两行“补丁”，骗过 ClusterMemoryAMP 引擎：
            # 'ex_parts': parts_cls_score,
            # 'ex_global': global_cls_score,
        }

        masks = {
            GLOBAL: global_masks,  # [N, Hf, Wf]
            BACKGROUND: background_masks,  # [N, Hf, Wf]
            FOREGROUND: foreground_masks,  # [N, Hf, Wf]
            CONCAT_PARTS: foreground_masks,  # [N, Hf, Wf]
            PARTS: parts_masks,  # [N, K, Hf, Wf]
            # # 🌟 新增下面这两行“补丁”，骗过 ClusterMemoryAMP 引擎：
            # 'ex_parts': parts_masks,
            # 'ex_global': global_masks,
        }
        # ==============================================================
        # 🌟 终极核心修复：专为 Occ-Duke 的 bpa_loss 构造 10 通道列表
        # 绝对不碰上面的任何逻辑，保证 Market1501 依然完美运行！
        # ==============================================================
        # 从 9 通道的概率图里分离出背景和部位
        bg_prob = pixels_parts_probabilities[:, 0:1]  # [N, 1, H, W]
        parts_prob = pixels_parts_probabilities[:, 1:]  # [N, 8, H, W]

        # 物理合成前景概率 (前景 = 1 - 背景)
        fg_prob = 1.0 - bg_prob

        # 强行拼装成引擎索要的 10 通道 (顺序: 背景, 前景, 8部位)
        attn_scores_10 = torch.cat([bg_prob, fg_prob, parts_prob], dim=1)
        # 防止除零和极值导致 loss 出现 NaN
        attn_scores_10 = attn_scores_10 / (attn_scores_10.sum(dim=1, keepdim=True) + 1e-8)

        # 🌟 新增：如果是测试阶段且开启了 vis_mask，把原始概率图挂在返回字典里抛出去
        if not self.training and getattr(self.model_cfg, 'vis_mask', False):
            masks['raw_prob_maps'] = pixels_parts_probabilities  # [N, 9, H, W]

        # if self.upsample == False:
        #     return embeddings, visibility_scores, id_cls_scores, pixels_cls_scores, spatial_features, masks
        # else:
        #     return embeddings, visibility_scores, id_cls_scores, upsample_pixels_cls_scores, spatial_features, masks
        # 🚨 以 [attn_scores_10, cls_scores] 的 列表 形式返回！
        if self.upsample == False:
            return embeddings, visibility_scores, id_cls_scores, [attn_scores_10,
                                                                  pixels_cls_scores], spatial_features, masks
        else:
            return embeddings, visibility_scores, id_cls_scores, [attn_scores_10,
                                                                  upsample_pixels_cls_scores], spatial_features, masks
    def parts_identity_classification(self, D, N, parts_embeddings):
        if self.shared_parts_id_classifier:
            # apply the same classifier on each part embedding, classifier weights are therefore shared across parts
            parts_embeddings = parts_embeddings.flatten(0, 1)  # [N*K, D]
            bn_part_embeddings, part_cls_score = self.parts_identity_classifier(parts_embeddings)
            bn_part_embeddings = bn_part_embeddings.view([N, self.parts_num, D])
            part_cls_score = part_cls_score.view([N, self.parts_num, -1])
        else:
            # apply K classifiers on each of the K part embedding, each part has therefore it's own classifier weights
            scores = []
            embeddings = []
            for i, parts_identity_classifier in enumerate(self.parts_identity_classifier):
                bn_part_embeddings, part_cls_score = parts_identity_classifier(parts_embeddings[:, i])
                scores.append(part_cls_score.unsqueeze(1))
                embeddings.append(bn_part_embeddings.unsqueeze(1))
            part_cls_score = torch.cat(scores, 1)
            bn_part_embeddings = torch.cat(embeddings, 1)

        return bn_part_embeddings, part_cls_score

    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))

    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path)
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model for finetuning from {}'.format(model_path))


def clipreid(num_classes, loss='part_based', pretrained=True, config=None, **kwargs):
    model = build_transformer(num_classes,camera_num=kwargs['camera_num'], cfg=config)
    return model

from .clip import clip


def load_clip_to_cpu(cfg, backbone_name, h_resolution, w_resolution, vision_stride_size, num_classes):
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    model = clip.build_model(state_dict or model.state_dict(), h_resolution, w_resolution, vision_stride_size)
    return model


class PromptLearner(nn.Module):
    def __init__(self, num_class, dtype, token_embedding):
        super().__init__()
        # if dataset_name == "VehicleID" or dataset_name == "veri":
        #     ctx_init = "A photo of a X X X X vehicle."
        # else:
        #     ctx_init = "A photo of a X X X X person."
        ctx_init = "A photo of a X X X X person."

        ctx_dim = 512
        # use given words to initialize context vectors
        ctx_init = ctx_init.replace("_", " ")
        n_ctx = 4

        tokenized_prompts = clip.tokenize(ctx_init).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor

        n_cls_ctx = 4
        cls_vectors = torch.empty(num_class, n_cls_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(cls_vectors, std=0.02)
        self.cls_ctx = nn.Parameter(cls_vectors)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :n_ctx + 1, :])
        self.register_buffer("token_suffix", embedding[:, n_ctx + 1 + n_cls_ctx:, :])
        self.num_class = num_class
        self.n_cls_ctx = n_cls_ctx

    def forward(self, label=None):
        if label == None:
            prefix = self.token_prefix[:, :2, :]
            suffix = self.token_suffix
            stuff = self.token_suffix[:, -1, :].expand(4 + 3, -1).unsqueeze(0)
            prompts = torch.cat(
                [
                    prefix,  # (n_cls, 1, dim)
                    suffix,  # (n_cls, *, dim)
                    stuff,
                ],
                dim=1,
            )
        else:
            cls_ctx = self.cls_ctx[label]
            b = label.shape[0]
            prefix = self.token_prefix.expand(b, -1, -1)
            suffix = self.token_suffix.expand(b, -1, -1)

            prompts = torch.cat(
                [
                    prefix,  # (n_cls, 1, dim)
                    cls_ctx,  # (n_cls, n_ctx, dim)
                    suffix,  # (n_cls, *, dim)
                ],
                dim=1,
            )

        return prompts


class Agg_PromptLearner(nn.Module):
    def __init__(self, num_class, dataset_name, dtype, token_embedding):
        super().__init__()
        if dataset_name == "VehicleID" or dataset_name == "veri":
            ctx_init = "A photo of a vehicle."
        else:
            ctx_init = "A photo of a person."

        # use given words to initialize context vectors
        ctx_init = ctx_init.replace("_", " ")
        tokenized_prompts = clip.tokenize(ctx_init).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.embedding = embedding

    def forward(self):
        return self.embedding


class ConditionalPromptLearner(nn.Module):
    def __init__(self, num_class, dataset_name, dtype, token_embedding):
        super().__init__()
        if dataset_name == "VehicleID" or dataset_name == "veri":
            ctx_init = "A photo of a X X X X vehicle."
        else:
            ctx_init = "A photo of a X X X X person."

        ctx_dim = 512
        # use given words to initialize context vectors
        ctx_init = ctx_init.replace("_", " ")
        n_ctx = 4

        tokenized_prompts = clip.tokenize(ctx_init).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor

        n_cls_ctx = 4
        # cls_vectors = torch.empty(num_class, n_cls_ctx, ctx_dim, dtype=dtype)
        # nn.init.normal_(cls_vectors, std=0.02)
        # self.cls_ctx = nn.Parameter(cls_vectors)
        self.meta_net = nn.Sequential(OrderedDict([
            ("linear1", nn.Linear(768, 768 // 16)),
            ("relu", nn.ReLU(inplace=True)),
            ("linear2", nn.Linear(768 // 16, ctx_dim * n_cls_ctx))
        ]))
        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :n_ctx + 1, :])
        self.register_buffer("token_suffix", embedding[:, n_ctx + 1 + n_cls_ctx:, :])
        self.num_class = num_class
        self.n_cls_ctx = n_cls_ctx

    def forward(self, img):
        cls_ctx = self.meta_net[img].reshape(img.shape[0], -1, 512)
        b = img.shape[0]
        prefix = self.token_prefix.expand(b, -1, -1)
        suffix = self.token_suffix.expand(b, -1, -1)

        prompts = torch.cat(
            [
                prefix,  # (n_cls, 1, dim)
                cls_ctx,  # (n_cls, n_ctx, dim)
                suffix,  # (n_cls, *, dim)
            ],
            dim=1,
        )

        return prompts

class PromptLearnerPose(nn.Module):
    def __init__(self, cfg, clip_model):
        super().__init__()
        if cfg.model.bpbreid.masks.preprocess == 'eight':
            posenames = ['background', 'head', 'left_arm', 'right_arm', 'torso', 'left_leg', 'right_leg', 'left_feet', 'right_feet']
        elif cfg.model.bpbreid.masks.preprocess == 'five_v':
            posenames = ['background', 'head', 'upper_arms_torso', 'lower_arms_torso', 'legs', 'feet']
        n_cls = len(posenames)
        n_ctx = cfg.TRAINER.COOP.N_CTX
        ctx_init = cfg.TRAINER.COOP.CTX_INIT
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        # clip_imsize = clip_model.visual.input_resolution
        # cfg_imsize = cfg.INPUT.SIZE[0]
        # assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        if ctx_init:
            # use given words to initialize context vectors
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
            prompt_prefix = ctx_init

        else:
            # random initialization
            if cfg.TRAINER.COOP.CSC:
                print("Initializing class-specific contexts")
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype)
            else:
                print("Initializing a generic context")
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)  # to be optimized

        posenames = [name.replace("_", " ") for name in posenames]
        name_lens = [len(_tokenizer.encode(name)) for name in posenames]
        prompts = [prompt_prefix + " " + name + "." for name in posenames]

        tokenized_prompts = torch.cat([clip.tokenize(p).cuda() for p in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens
        self.class_token_position = cfg.TRAINER.COOP.CLASS_TOKEN_POSITION

        # 🚨 [新增] 一个极其轻量的 Meta-Net，用于将 DiT 特征映射为 Prompt 的微调偏移量
        self.meta_net = nn.Sequential(
            nn.Linear(512, 512 // 16),
            nn.ReLU(inplace=True),
            nn.Linear(512 // 16, self.n_ctx * ctx_dim)
        )
        # 初始化为0，确保一开始输出的偏移量为0，完美等价于原基线
        nn.init.constant_(self.meta_net[-1].weight, 0)
        nn.init.constant_(self.meta_net[-1].bias, 0)

    def forward(self, dit_global_feat=None):
        ctx = self.ctx  # [n_cls, n_ctx, 512]
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        # 动态偏移逻辑：如果传入了 DiT 特征，生成偏移量
        if dit_global_feat is not None:
            B = dit_global_feat.shape[0]
            # 计算 Shift [N, n_ctx, 512]
            shift = self.meta_net(dit_global_feat).view(B, self.n_ctx, 512)
            # 对每一个类别的 ctx 都加上这个图片专属的偏移
            # ctx: [n_cls, n_ctx, 512], shift: [B, n_ctx, 512] -> [B, n_cls, n_ctx, 512]
            ctx = ctx.unsqueeze(0) + shift.unsqueeze(1)
        else:
            ctx = ctx.unsqueeze(0)  # [1, n_cls, n_ctx, 512]

        prefix = self.token_prefix.unsqueeze(0)  # [1, n_cls, 1, 512]
        suffix = self.token_suffix.unsqueeze(0)  # [1, n_cls, *, 512]

        # 拼接返回 [B, n_cls, L, 512]
        prompts = torch.cat([prefix.expand(ctx.shape[0], -1, -1, -1), ctx, suffix.expand(ctx.shape[0], -1, -1, -1)],
                            dim=2)
        return prompts

class AfterPoolingDimReduceLayer(nn.Module):
    def __init__(self, input_dim, output_dim, dropout_p=None):
        super(AfterPoolingDimReduceLayer, self).__init__()
        # dim reduction used in ResNet and PCB
        layers = []
        layers.append(
            nn.Linear(
                input_dim, output_dim, bias=True
            )
        )
        layers.append(nn.BatchNorm1d(output_dim))
        layers.append(nn.ReLU(inplace=True))
        if dropout_p is not None:
            layers.append(nn.dropout(p=dropout_p))

        self.layers = nn.Sequential(*layers)
        self._init_params()

    def forward(self, x):
        if len(x.size()) == 3:
            N, K, _ = x.size()  # [N, K, input_dim]
            x = x.flatten(0, 1)
            x = self.layers(x)
            x = x.view(N, K, -1)
        else:
            x = self.layers(x)
        return x

    def _init_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_out', nonlinearity='relu'
                )
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


import torch
import torch.nn as nn
from timm.models.layers import DropPath  # 确保你导入了 DropPath，这是防过拟合神器

# #为了实现你的构想，我们不能只写一个简单的 Attention，而是要打造一套“深度级联融合网络（Cascaded Fusion Network）”。我将为你提供完整的“满血版”代码，它完美集成了你要求的迭代层数控制 ($N$)、交替融合（A）、随机深度（B）和晚期融合（C）四个接口。
# class BiFusionBlock(nn.Module):
#     """
#     带头间通信和特征双向更新的单层协同融合块
#     """
#
#     def __init__(self, embed_dim=512, num_heads=8, dropout=0.1, drop_path=0.):
#         super().__init__()
#         self.vit_query_dit = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
#         self.dit_query_vit = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
#
#         self.norm_vit = nn.LayerNorm(embed_dim)
#         self.norm_dit = nn.LayerNorm(embed_dim)
#
#         self.head_communication = nn.Sequential(
#             nn.Linear(embed_dim * 2, embed_dim // 2),
#             nn.LayerNorm(embed_dim // 2),
#             nn.GELU(),
#             nn.Linear(embed_dim // 2, embed_dim * 2),
#             nn.Sigmoid()
#         )
#
#         self.out_proj = nn.Sequential(
#             nn.Linear(embed_dim * 2, embed_dim),
#             nn.LayerNorm(embed_dim)
#         )
#
#         # 🚨 独立双门控：允许 ViT 和 DiT 以不同的比例吸收融合信息
#         self.gamma_vit = nn.Parameter(torch.zeros(1))
#         self.gamma_dit = nn.Parameter(torch.zeros(1))
#
#         # 策略 B 的核心：随机深度 (Stochastic Depth)，随机跳过当前块的特征注入
#         self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
#
#     def forward(self, vit_feat, dit_feat, skip_comm=False):
#         # 策略 A/C 的核心接口：如果收到不通信指令，直接返回原特征 (恒等映射)
#         if skip_comm:
#             return vit_feat, dit_feat
#
#         norm_v = self.norm_vit(vit_feat)
#         norm_d = self.norm_dit(dit_feat)
#
#         vit_enhanced, _ = self.vit_query_dit(query=norm_v, key=norm_d, value=norm_d)
#         dit_enhanced, _ = self.dit_query_vit(query=norm_d, key=norm_v, value=norm_v)
#
#         concat_feats = torch.cat([vit_enhanced, dit_enhanced], dim=-1)
#         gate_weights = self.head_communication(concat_feats)
#         weight_vit, weight_dit = gate_weights.chunk(2, dim=-1)
#
#         routed_vit = weight_vit * vit_enhanced
#         routed_dit = weight_dit * dit_enhanced
#
#         fused_info = self.out_proj(torch.cat([routed_vit, routed_dit], dim=-1))
#
#         # 特征双向进化：ViT 和 DiT 都被更新了，带入下一层迭代！
#         final_vit = vit_feat + self.drop_path(self.gamma_vit * fused_info)
#         final_dit = dit_feat + self.drop_path(self.gamma_dit * fused_info)
#
#         return final_vit, final_dit
#
#
# class CascadedBiFusionNetwork(nn.Module):
#     """
#     深度级联协同网络 (包含防 Oversmoothing 的 3 种 SOTA 策略接口)
#     """
#
#     def __init__(self,
#                  num_layers=3,  # 迭代层数 N
#                  embed_dim=512,
#                  num_heads=8,
#                  strategy_a_alt=False,  # 策略 A: 稀疏交替融合 (隔层通信)
#                  strategy_b_drop=0.1,  # 策略 B: DropPath 概率 (0.0~1.0)
#                  strategy_c_late=0  # 策略 C: 晚期融合 (前 X 层绝对不通信，只走恒等映射)
#                  ):
#         super().__init__()
#         self.num_layers = num_layers
#         self.strategy_a_alt = strategy_a_alt
#         self.strategy_c_late = strategy_c_late
#
#         # 构建 N 个 Block，并按深度递增计算 DropPath 概率 (标准做法)
#         dpr = [x.item() for x in torch.linspace(0, strategy_b_drop, num_layers)]
#
#         self.blocks = nn.ModuleList([
#             BiFusionBlock(embed_dim, num_heads, drop_path=dpr[i])
#             for i in range(num_layers)
#         ])
#
#     def forward(self, vit_feat, dit_feat):
#         curr_vit, curr_dit = vit_feat, dit_feat
#
#         for i, block in enumerate(self.blocks):
#             skip_comm = False
#
#             # 检查策略 C: 晚期融合
#             if i < self.strategy_c_late:
#                 skip_comm = True
#
#             # 检查策略 A: 稀疏交替融合 (比如只在偶数层通信: 0, 2, 4...)
#             elif self.strategy_a_alt and (i % 2 != 0):
#                 skip_comm = True
#
#             # 迭代更新双模态特征
#             curr_vit, curr_dit = block(curr_vit, curr_dit, skip_comm=skip_comm)
#
#         # 最终只需要返回提纯完毕的 ViT 主力特征用于计算 Loss
#         # 也可以返回 curr_dit 用于计算辅助蒸馏 Loss
#         return curr_vit

# class BiFusionBlock(nn.Module):
#     """
#     带独立前馈网络和分组处理机制的双向协同融合块
#     """
#
#     def __init__(self, embed_dim=512, num_heads=8, dropout=0.1, drop_path=0.):
#         super().__init__()
#
#         # ==========================================
#         # 1. 跨模态交叉注意力 (通道打通 - Inter-modal)
#         # ==========================================
#         self.vit_cross_dit = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
#         self.dit_cross_vit = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
#
#         # ==========================================
#         # 2. 模态内自注意力 (分组不打通 - Intra-modal) -> 专供 skip_comm 使用！
#         # ==========================================
#         self.vit_self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
#         self.dit_self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
#
#         # 归一化层
#         self.norm1_v = nn.LayerNorm(embed_dim)
#         self.norm1_d = nn.LayerNorm(embed_dim)
#         self.norm2_v = nn.LayerNorm(embed_dim)
#         self.norm2_d = nn.LayerNorm(embed_dim)
#
#         # ==========================================
#         # 3. 独立的前馈网络 FFN (保证非线性深度提取)
#         # ==========================================
#         self.ffn_v = nn.Sequential(
#             nn.Linear(embed_dim, embed_dim * 4),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(embed_dim * 4, embed_dim),
#             nn.Dropout(dropout)
#         )
#         self.ffn_d = nn.Sequential(
#             nn.Linear(embed_dim, embed_dim * 4),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(embed_dim * 4, embed_dim),
#             nn.Dropout(dropout)
#         )
#
#         # 🚨 四重独立零初始化门控，杜绝任何特征串味
#         self.gamma_v1 = nn.Parameter(torch.zeros(1))
#         self.gamma_d1 = nn.Parameter(torch.zeros(1))
#         self.gamma_v2 = nn.Parameter(torch.zeros(1))
#         self.gamma_d2 = nn.Parameter(torch.zeros(1))
#
#         self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
#
#     def forward(self, vit_feat, dit_feat, skip_comm=False):
#         norm_v = self.norm1_v(vit_feat)
#         norm_d = self.norm1_d(dit_feat)
#
#         # --------------------------------------------------
#         # 步骤 1：注意力信息提取 (打通 or 分组)
#         # --------------------------------------------------
#         if not skip_comm:
#             # 正常通信：ViT 去查 DiT，DiT 去查 ViT (跨模态吸收)
#             attn_v, _ = self.vit_cross_dit(query=norm_v, key=norm_d, value=norm_d)
#             attn_d, _ = self.dit_cross_vit(query=norm_d, key=norm_v, value=norm_v)
#         else:
#             # 🚨 真正的跳过通信：类似 ShuffleNet 的分组卷积！
#             # 互不打通，但利用自注意力继续提取深层特征，维持网络深度
#             attn_v, _ = self.vit_self_attn(query=norm_v, key=norm_v, value=norm_v)
#             attn_d, _ = self.dit_self_attn(query=norm_d, key=norm_d, value=norm_d)
#
#         # 残差更新 1：各自加上自己提取到的特征
#         vit_feat = vit_feat + self.drop_path(self.gamma_v1 * attn_v)
#         dit_feat = dit_feat + self.drop_path(self.gamma_d1 * attn_d)
#
#         # --------------------------------------------------
#         # 步骤 2：独立 FFN 深层强化 (每个分支各自处理)
#         # --------------------------------------------------
#         vit_feat = vit_feat + self.drop_path(self.gamma_v2 * self.ffn_v(self.norm2_v(vit_feat)))
#         dit_feat = dit_feat + self.drop_path(self.gamma_d2 * self.ffn_d(self.norm2_d(dit_feat)))
#
#         return vit_feat, dit_feat
#
#
# class CascadedBiFusionNetwork(nn.Module):
#     """
#     深度级联协同网络 (满血重构版)
#     """
#
#     def __init__(self,
#                  num_layers=3,
#                  embed_dim=512,
#                  num_heads=8,
#                  strategy_a_alt=False,
#                  strategy_b_drop=0.1,
#                  strategy_c_late=0
#                  ):
#         super().__init__()
#         self.num_layers = num_layers
#         self.strategy_a_alt = strategy_a_alt
#         self.strategy_c_late = strategy_c_late
#
#         # 按深度递增计算 DropPath 概率，防止深层网络过拟合
#         dpr = [x.item() for x in torch.linspace(0, strategy_b_drop, num_layers)]
#
#         self.blocks = nn.ModuleList([
#             BiFusionBlock(embed_dim, num_heads, drop_path=dpr[i])
#             for i in range(num_layers)
#         ])
#
#     def forward(self, vit_feat, dit_feat):
#         curr_vit, curr_dit = vit_feat, dit_feat
#
#         for i, block in enumerate(self.blocks):
#             skip_comm = False
#
#             # 策略 C: 晚期融合 (前期独立提取特征)
#             if i < self.strategy_c_late:
#                 skip_comm = True
#
#             # 策略 A: 稀疏交替融合 (偶数层独立，奇数层打通，缓解 Oversmoothing)
#             elif self.strategy_a_alt and (i % 2 != 0):
#                 skip_comm = True
#
#             # 执行当前 Block
#             curr_vit, curr_dit = block(curr_vit, curr_dit, skip_comm=skip_comm)
#
#         return curr_vit


import torch
import torch.nn as nn
from timm.models.layers import DropPath
import torch.utils.checkpoint as checkpoint
# ====================================================
# 🚀 救命神技：工厂函数 (Factory Function)
# 放在类外面，彻底隔绝 Python for 循环的闭包陷阱！
# ====================================================
def create_checkpoint_fn(block_instance, h_val, w_val, skip_val):
    def custom_forward(v, d):
        return block_instance(v, d, H=h_val, W=w_val, skip_comm=skip_val)
    return custom_forward

class InvertedModalityShuffleBlock(nn.Module):
    """
    倒置模态洗牌融合块 (2D 空间混合完全体)
    """

    def __init__(self, embed_dim=512, expand_ratio=2, drop_path=0.):
        super().__init__()
        hidden_dim = int(embed_dim * expand_ratio)

        self.norm_v = nn.LayerNorm(embed_dim)
        self.norm_d = nn.LayerNorm(embed_dim)

        # 1. 升维 (Inverted Expansion)
        self.expand_v = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.expand_d = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.act_expand = nn.GELU()

        # ====================================================
        # 🌟 完美修复：使用真正的 2D Depthwise Conv
        # 还原真实的物理拓扑，彻底消灭 1D 卷积的“幽灵边缘”
        # ====================================================
        self.dwconv_v = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=False)
        self.dwconv_d = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=False)

        self.norm_dw_v = nn.LayerNorm(hidden_dim)
        self.norm_dw_d = nn.LayerNorm(hidden_dim)
        self.act_dw = nn.GELU()

        # 3. 线性瓶颈降维 (Linear Bottleneck)
        self.project_v = nn.Linear(hidden_dim, embed_dim, bias=False)
        self.project_d = nn.Linear(hidden_dim, embed_dim, bias=False)

        # 4. 自适应通道门控 (SE Gate)
        self.se_v = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4, bias=False),
            nn.GELU(),
            nn.Linear(embed_dim // 4, embed_dim, bias=False),
            nn.Sigmoid()
        )
        self.se_d = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4, bias=False),
            nn.GELU(),
            nn.Linear(embed_dim // 4, embed_dim, bias=False),
            nn.Sigmoid()
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        # # ====================================================
        # # 🚀 救命修复：残差分支零初始化 (Zero Initialization)
        # # 确保在初始状态下，新模块对 ViT 和 DiT 原特征的干扰严格为 0！
        # # ====================================================
        # nn.init.constant_(self.project_v.weight, 0)
        # nn.init.constant_(self.project_d.weight, 0)
        #
        # # 顺手把升维层的权重稍微调小一点，防止一开始梯度爆炸
        # nn.init.normal_(self.expand_v.weight, std=0.02)
        # nn.init.normal_(self.expand_d.weight, std=0.02)

    # 🌟 新增传入参数：H (高度) 和 W (宽度)
    def forward(self, vit_feat, dit_feat, H, W, skip_comm=False):
        B, L, D = vit_feat.shape
        # 安全校验：确保传入的 H * W 等于序列长度
        assert L == H * W, f"Sequence length {L} does not match H({H}) * W({W})"

        v_h = self.norm_v(vit_feat)
        d_h = self.norm_d(dit_feat)

        # 1. 升维 -> [B, L, hidden_dim]
        v_h = self.act_expand(self.expand_v(v_h))
        d_h = self.act_expand(self.expand_d(d_h))

        # 🔥 通道洗牌 (Cross-Modal Channel Shuffle)
        if not skip_comm:
            v_h1, v_h2 = v_h.chunk(2, dim=-1)
            d_h1, d_h2 = d_h.chunk(2, dim=-1)
            v_mixed = torch.cat([v_h1, d_h2], dim=-1)
            d_mixed = torch.cat([d_h1, v_h2], dim=-1)
        else:
            v_mixed, d_mixed = v_h, d_h

        # ====================================================
        # 🌟 完美修复：2D 空间混合 (Reshape -> Conv2d -> Flatten)
        # ====================================================
        # [B, L, C] -> permute -> [B, C, L] -> reshape -> [B, C, H, W]
        v_mixed_2d = v_mixed.permute(0, 2, 1).reshape(B, -1, H, W)
        v_mixed_2d = self.dwconv_v(v_mixed_2d)
        # [B, C, H, W] -> flatten -> [B, C, L] -> permute -> [B, L, C]
        v_mixed = v_mixed_2d.flatten(2).permute(0, 2, 1)
        v_mixed = self.act_dw(self.norm_dw_v(v_mixed))

        # DiT 分支同理操作
        d_mixed_2d = d_mixed.permute(0, 2, 1).reshape(B, -1, H, W)
        d_mixed_2d = self.dwconv_d(d_mixed_2d)
        d_mixed = d_mixed_2d.flatten(2).permute(0, 2, 1)
        d_mixed = self.act_dw(self.norm_dw_d(d_mixed))

        # 3. 线性瓶颈降维 -> [B, L, D]
        v_out = self.project_v(v_mixed)
        d_out = self.project_d(d_mixed)

        # 4. 自适应门控
        se_weight_v = self.se_v(v_out.mean(dim=1, keepdim=True))
        se_weight_d = self.se_d(d_out.mean(dim=1, keepdim=True))

        v_out = v_out * se_weight_v
        d_out = d_out * se_weight_d

        # 5. 残差连接 + DropPath
        final_vit = vit_feat + self.drop_path(v_out)
        final_dit = dit_feat + self.drop_path(d_out)

        return final_vit, final_dit


# class CascadedBiFusionNetwork(nn.Module):
#     """
#     深度级联协同网络 (兼容 2D 空间混合)
#     """
#
#     def __init__(self, num_layers=3, embed_dim=512, strategy_a_alt=False, strategy_b_drop=0.1, strategy_c_late=0,expand_ratio=2):
#         super().__init__()
#         self.num_layers = num_layers
#         self.strategy_a_alt = strategy_a_alt
#         self.strategy_c_late = strategy_c_late
#
#         dpr = [x.item() for x in torch.linspace(0, strategy_b_drop, num_layers)]
#
#         # 挂载最新的 InvertedModalityShuffleBlock
#         self.blocks = nn.ModuleList([
#             InvertedModalityShuffleBlock(embed_dim=embed_dim,expand_ratio=expand_ratio, drop_path=dpr[i])
#             for i in range(num_layers)
#         ])
#
#     # # 🌟 顶层网络也要接收 H 和 W
#     # def forward(self, vit_feat, dit_feat, H, W):
#     #     curr_vit, curr_dit = vit_feat, dit_feat
#     #
#     #     for i, block in enumerate(self.blocks):
#     #         skip_comm = False
#     #         if i < self.strategy_c_late:
#     #             skip_comm = True
#     #         elif self.strategy_a_alt and (i % 2 != 0):
#     #             skip_comm = True
#     #         curr_vit, curr_dit = block(curr_vit, curr_dit, H=H, W=W, skip_comm=skip_comm)
#     #
#     #     return curr_vit
#     def forward(self, vit_feat, dit_feat, H, W):
#         curr_vit, curr_dit = vit_feat, dit_feat
#
#         for i, block in enumerate(self.blocks):
#             skip_comm = False
#             if i < self.strategy_c_late:
#                 skip_comm = True
#             elif self.strategy_a_alt and (i % 2 != 0):
#                 skip_comm = True
#
#             # 🚀 开启无损显存压缩
#             if self.training and curr_vit.requires_grad:
#                 # 1. 动态生成纯净的前向函数
#                 ckpt_fn = create_checkpoint_fn(block, H, W, skip_comm)
#                 # 2. 使用最原生的 checkpoint，不再依赖容易报错的 use_reentrant 参数
#                 curr_vit, curr_dit = checkpoint.checkpoint(ckpt_fn, curr_vit, curr_dit)
#             else:
#                 curr_vit, curr_dit = block(curr_vit, curr_dit, H=H, W=W, skip_comm=skip_comm)
#
#         return curr_vit
import torch.utils.checkpoint as checkpoint
import torch.nn.functional as F
import math

class CascadedBiFusionNetwork(nn.Module):
    """
    深度级联协同网络 (带动态 Checkpoint 开关，完美兼容不同服务器)
    """

    # 🌟 新增 use_checkpoint 参数
    def __init__(self, num_layers=3, embed_dim=512, strategy_a_alt=False, strategy_b_drop=0.1, strategy_c_late=0,expand_ratio=2,
                 use_checkpoint=False):
        super().__init__()
        self.num_layers = num_layers
        self.strategy_a_alt = strategy_a_alt
        self.strategy_c_late = strategy_c_late
        self.use_checkpoint = use_checkpoint  # 🌟 保存开关状态

        dpr = [x.item() for x in torch.linspace(0, strategy_b_drop, num_layers)]

        # 挂载最新的 InvertedModalityShuffleBlock
        self.blocks = nn.ModuleList([
            InvertedModalityShuffleBlock(embed_dim=embed_dim,expand_ratio=expand_ratio, drop_path=dpr[i])
            for i in range(num_layers)
        ])

    def forward(self, vit_feat, dit_feat, H, W):
        curr_vit, curr_dit = vit_feat, dit_feat

        # ====================================================
        # 🚀 跨分辨率兼容核心：动态插值对齐 DiT 特征
        # 自动侦测 DiT 与 ViT 的序列长度是否一致。
        # 如果你改了 stride 导致 ViT 变大，自动将 DiT 特征在空间上插值放大对齐！
        # ====================================================
        B, N_d, C_d = curr_dit.shape
        if N_d != (H * W):
            # 1. 自动反推 DiT 特征原本的 2D 高宽
            # (基于 ReID 常用的 2:1 图像长宽比推导：H = 2W)
            W_d = int(math.sqrt(N_d / 2.0))
            H_d = int(N_d / W_d)

            # 2. 将一维序列还原为 2D 空间特征图 [B, C, H, W]
            curr_dit_spatial = curr_dit.transpose(1, 2).view(B, C_d, H_d, W_d)

            # 3. 使用双三次插值 (bicubic) 平滑放大到 ViT 的分辨率 [H, W]
            curr_dit_aligned = F.interpolate(
                curr_dit_spatial,
                size=(H, W),
                mode='bicubic',
                align_corners=False
            )

            # 4. 重新展平回一维序列，完美送入后续的融合模块
            curr_dit = curr_dit_aligned.flatten(2).transpose(1, 2)


        for i, block in enumerate(self.blocks):
            skip_comm = False
            if i < self.strategy_c_late:
                skip_comm = True
            elif self.strategy_a_alt and (i % 2 != 0):
                skip_comm = True

            # ====================================================
            # 🚀 优雅控制：只有训练时 + 需要梯度 + YAML开关开启 时，才用 Checkpoint
            # ====================================================
            if self.training and curr_vit.requires_grad and self.use_checkpoint:

                # 1. 动态生成纯净的前向函数
                ckpt_fn = create_checkpoint_fn(block, H, W, skip_comm)
                # 2. 使用最原生的 checkpoint，不再依赖容易报错的 use_reentrant 参数
                curr_vit, curr_dit = checkpoint.checkpoint(ckpt_fn, curr_vit, curr_dit)

            else:
                # 默认原生前向传播（绝对安全，不会崩溃）
                curr_vit, curr_dit = block(curr_vit, curr_dit, H=H, W=W, skip_comm=skip_comm)

        return curr_vit