import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import torchvision.ops as ops

class PhysicsGuidanceEncoder(nn.Module):
    def __init__(self, in_channels=2, base_c=32):
        super(PhysicsGuidanceEncoder, self).__init__()
        self.base_c = base_c
        if in_channels == 0:
            self.is_empty = True
        else:
            self.is_empty = False
            self.inc = nn.Sequential(
                nn.Conv2d(in_channels, base_c, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(base_c, base_c, 3, padding=1), nn.ReLU(inplace=True)
            )
            self.down1 = nn.Sequential(nn.MaxPool2d(2),
                                       nn.Conv2d(base_c, base_c * 2, 3, padding=1), nn.ReLU(inplace=True))
            self.down2 = nn.Sequential(nn.MaxPool2d(2),
                                       nn.Conv2d(base_c * 2, base_c * 4, 3, padding=1), nn.ReLU(inplace=True))
            self.down3 = nn.Sequential(nn.MaxPool2d(2),
                                       nn.Conv2d(base_c * 4, base_c * 8, 3, padding=1), nn.ReLU(inplace=True))

    def forward(self, x):
        if self.is_empty:
            b, _, h, w = x.shape
            dummy_g1 = torch.zeros(b, self.base_c, h, w, device=x.device, dtype=x.dtype)
            dummy_g2 = torch.zeros(b, self.base_c * 2, h // 2, w // 2, device=x.device, dtype=x.dtype)
            dummy_g3 = torch.zeros(b, self.base_c * 4, h // 4, w // 4, device=x.device, dtype=x.dtype)
            dummy_g4 = torch.zeros(b, self.base_c * 8, h // 8, w // 8, device=x.device, dtype=x.dtype)
            return {"g1": dummy_g1, "g2": dummy_g2, "g3": dummy_g3, "g4": dummy_g4}

        g1 = self.inc(x)
        g2 = self.down1(g1)
        g3 = self.down2(g2)
        g4 = self.down3(g3)
        return {"g1": g1, "g2": g2, "g3": g3, "g4": g4}


class HighEfficiencyPhysicsDeformConv(nn.Module):
    def __init__(self, in_channels, guide_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.offset_local = nn.Conv2d(guide_channels, 2 * kernel_size * kernel_size, kernel_size=3, padding=1,
                                      dilation=1)
        self.offset_global = nn.Conv2d(guide_channels, 2 * kernel_size * kernel_size, kernel_size=3, padding=3,
                                       dilation=3)

        nn.init.constant_(self.offset_local.weight, 0.)
        nn.init.constant_(self.offset_local.bias, 0.)
        nn.init.constant_(self.offset_global.weight, 0.)
        nn.init.constant_(self.offset_global.bias, 0.)

        self.flow_smoother = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.deform_conv = ops.DeformConv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride,
                                            padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x, guide):
        if guide.shape[2:] != x.shape[2:]:
            guide = F.interpolate(guide, size=x.shape[2:], mode='bilinear', align_corners=False)

        raw_offsets = self.offset_local(guide) + self.offset_global(guide)
        smooth_offsets = self.flow_smoother(raw_offsets)
        x = self.deform_conv(x, smooth_offsets)
        return self.act(self.bn(x))

class SpatialClusteringMoE(nn.Module):
    def __init__(self, in_channels, guide_channels, out_channels, num_clusters=3):
        super().__init__()
        self.num_clusters = num_clusters

        self.router = nn.Sequential(
            nn.Conv2d(guide_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_clusters, 1)
        )

        self.experts = nn.ModuleList([
            HighEfficiencyPhysicsDeformConv(
                in_channels=in_channels,
                guide_channels=guide_channels,
                out_channels=out_channels,
                kernel_size=3
            ) for _ in range(num_clusters)
        ])

    def forward(self, x, guide):
        if guide.shape[2:] != x.shape[2:]:
            guide = F.interpolate(guide, size=x.shape[2:], mode='bilinear', align_corners=False)

        routing_logits = self.router(guide)
        routing_weights = F.softmax(routing_logits, dim=1)

        out = 0
        for i in range(self.num_clusters):
            expert_out = self.experts[i](x, guide)
            out += expert_out * routing_weights[:, i:i + 1, :, :]

        return out


def get_freq_indices(method):
    freq_type = method[:3]
    num_freq = int(method[3:])

    if freq_type == 'top':
        all_top_indices_x = [0, 0, 6, 0, 0, 1, 1, 4, 5, 1, 3, 0, 0, 0, 3, 2, 4, 6, 3, 5, 5, 2, 6, 5, 5, 3, 3, 4, 2, 2,
                             6, 1]
        all_top_indices_y = [0, 1, 0, 5, 2, 0, 2, 0, 0, 6, 0, 4, 6, 3, 5, 2, 6, 3, 3, 3, 5, 1, 1, 2, 4, 2, 1, 1, 3, 0,
                             5, 3]
        return all_top_indices_x[:num_freq], all_top_indices_y[:num_freq]

    pairs = [(i, j) for i in range(8) for j in range(8)]
    if freq_type == 'low':
        pairs.sort(key=lambda p: (p[0] + p[1], p[0]))
    elif freq_type == 'bot':
        pairs.sort(key=lambda p: (p[0] + p[1], p[0]), reverse=True)
    elif freq_type == 'mid':
        pairs.sort(key=lambda p: abs((p[0] + p[1]) - 7))
    else:
        raise NotImplementedError(f"Frequency method {method} not supported.")

    mapper_x = [p[0] for p in pairs[:num_freq]]
    mapper_y = [p[1] for p in pairs[:num_freq]]
    return mapper_x, mapper_y


class MultiSpectralAttentionLayer(nn.Module):
    def __init__(self, channel, dct_h, dct_w, reduction=16, freq_sel_method='top16'):
        super(MultiSpectralAttentionLayer, self).__init__()
        self.reduction, self.dct_h, self.dct_w = reduction, dct_h, dct_w
        self.channel = channel
        self.dense1 = nn.Linear(channel, max(1, channel // reduction))
        self.dense2 = nn.Linear(max(1, channel // reduction), channel)
        self.relu = nn.ReLU(inplace=True)
        self.mapper_x, self.mapper_y = get_freq_indices(freq_sel_method)

        mult_x = max(1, dct_h // 7)
        mult_y = max(1, dct_w // 7)
        map_x = [min(x * mult_x, dct_h - 1) for x in self.mapper_x]
        map_y = [min(y * mult_y, dct_w - 1) for y in self.mapper_y]

        self.register_buffer('dct_filter', self.get_dct_filter(dct_h, dct_w, map_x, map_y, channel))

    def get_dct_filter(self, tile_size_x, tile_size_y, mapper_x, mapper_y, channel):
        dct_filter = torch.zeros(tile_size_x, tile_size_y, channel)
        c_part = channel // len(mapper_x)
        for i, (u_x, v_y) in enumerate(zip(mapper_x, mapper_y)):
            for t_x in range(tile_size_x):
                for t_y in range(tile_size_y):
                    val = self.build_filter(t_x, u_x, tile_size_x) * self.build_filter(t_y, v_y, tile_size_y)
                    dct_filter[t_x, t_y, i * c_part:(i + 1) * c_part] = val
        return dct_filter

    @staticmethod
    def build_filter(pos, freq, POS):
        result = math.cos(math.pi * freq * (pos + 0.5) / POS) / math.sqrt(POS)
        return result if freq == 0 else result * math.sqrt(2.0)

    def multi_spectral_dct_layer(self, x):
        x = x.permute(0, 2, 3, 1) * self.dct_filter
        return torch.sum(x, dim=[1, 2])

    def forward(self, x):
        y = self.multi_spectral_dct_layer(x)
        y = self.relu(self.dense1(y))
        y = torch.sigmoid(self.dense2(y)).view(x.shape[0], self.channel, 1, 1)
        return x * y


class PhysicsFrequencyGate(nn.Module):
    def __init__(self, in_channels, guide_channels, rate=2, dct_h=32, dct_w=32):
        super(PhysicsFrequencyGate, self).__init__()
        self.attn_low = MultiSpectralAttentionLayer(in_channels, dct_h, dct_w, rate, 'low16')
        self.attn_mid = MultiSpectralAttentionLayer(in_channels, dct_h, dct_w, rate, 'top16')
        self.attn_high = MultiSpectralAttentionLayer(in_channels, dct_h, dct_w, rate, 'bot16')

        self.gate_predictor = nn.Sequential(
            nn.Conv2d(guide_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 1),
            nn.Sigmoid()
        )
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x, guide_feature):
        if guide_feature.shape[2:] != x.shape[2:]:
            guide_feature = F.interpolate(guide_feature, size=x.shape[2:], mode='bilinear', align_corners=False)

        x_low = self.attn_low(x)
        x_mid = self.attn_mid(x)
        x_high = self.attn_high(x)

        gates = self.gate_predictor(guide_feature.detach())

        out = (x_low * gates[:, 0:1, :, :]) + \
              (x_mid * gates[:, 1:2, :, :]) + \
              (x_high * gates[:, 2:3, :, :])

        return x + self.gamma * out


# 卫星分支编码器
class SatelliteEncoderFGAM(nn.Module):
    def __init__(self, in_channels=8, patch_size=32, num_clusters=3, use_psem=True, use_pscm=True):
        super().__init__()
        guide_base_c = 32
        self.use_pscm = use_pscm
        self.use_psem = use_psem
        self.inc_moe = SpatialClusteringMoE(in_channels=in_channels, guide_channels=guide_base_c, out_channels=64,
                                            num_clusters=num_clusters) if use_pscm else nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU())
        self.inc_fusion = PhysicsFrequencyGate(in_channels=64, guide_channels=guide_base_c, rate=2, dct_h=patch_size,
                                               dct_w=patch_size) if use_psem else nn.Identity()
        self.down1_pool = nn.MaxPool2d(2)
        self.down1_moe = SpatialClusteringMoE(in_channels=64, guide_channels=guide_base_c * 2, out_channels=128,
                                              num_clusters=num_clusters) if use_pscm else nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU())
        self.down1_fusion = PhysicsFrequencyGate(in_channels=128, guide_channels=guide_base_c * 2, rate=2,
                                                 dct_h=max(1, patch_size // 2),
                                                 dct_w=max(1, patch_size // 2)) if use_psem else nn.Identity()
        self.down2_pool = nn.MaxPool2d(2)
        self.down2_moe = SpatialClusteringMoE(in_channels=128, guide_channels=guide_base_c * 4, out_channels=256,
                                              num_clusters=num_clusters) if use_pscm else nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.GELU())
        self.down2_fusion = PhysicsFrequencyGate(in_channels=256, guide_channels=guide_base_c * 4, rate=2,
                                                 dct_h=max(1, patch_size // 4),
                                                 dct_w=max(1, patch_size // 4)) if use_psem else nn.Identity()
        self.down3_pool = nn.MaxPool2d(2)
        self.down3_moe = SpatialClusteringMoE(in_channels=256, guide_channels=guide_base_c * 8, out_channels=512,
                                              num_clusters=num_clusters) if use_pscm else nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.GELU())
        self.down3_fusion = PhysicsFrequencyGate(in_channels=512, guide_channels=guide_base_c * 8, rate=2,
                                                 dct_h=max(1, patch_size // 8),
                                                 dct_w=max(1, patch_size // 8)) if use_psem else nn.Identity()

    def forward(self, x_sat, guidance_features):
        x1_moe = self.inc_moe(x_sat, guidance_features['g1']) if self.use_pscm else self.inc_moe(x_sat)
        x1_fused = self.inc_fusion(x1_moe, guidance_features['g1']) if self.use_psem else self.inc_fusion(x1_moe)
        x2_in = self.down1_pool(x1_fused)
        x2_moe = self.down1_moe(x2_in, guidance_features['g2']) if self.use_pscm else self.down1_moe(x2_in)
        x2_fused = self.down1_fusion(x2_moe, guidance_features['g2']) if self.use_psem else self.down1_fusion(x2_moe)
        x3_in = self.down2_pool(x2_fused)
        x3_moe = self.down2_moe(x3_in, guidance_features['g3']) if self.use_pscm else self.down2_moe(x3_in)
        x3_fused = self.down2_fusion(x3_moe, guidance_features['g3']) if self.use_psem else self.down2_fusion(x3_moe)
        x4_in = self.down3_pool(x3_fused)
        x4_moe = self.down3_moe(x4_in, guidance_features['g4']) if self.use_pscm else self.down3_moe(x4_in)
        x4_fused = self.down3_fusion(x4_moe, guidance_features['g4']) if self.use_psem else self.down3_fusion(x4_moe)
        return x4_fused, x3_fused, x2_fused, x1_fused


# Argo数据分支
class ArgoBranch(nn.Module):
    def __init__(self, time_embed_dim=3, feature_dim=128, n_head=2):
        super().__init__()
        pos_embed_dim, temp_embed_dim = 32, 8
        self.feature_dim = feature_dim
        self.pos_encoder = nn.Sequential(nn.Linear(3 + time_embed_dim, 128), nn.ReLU(), nn.Linear(128, pos_embed_dim))
        self.temp_encoder = nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, temp_embed_dim))
        combined_dim = pos_embed_dim + temp_embed_dim
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=combined_dim,
            nhead=n_head,
            dim_feedforward=combined_dim * 2,
            dropout=0,
            batch_first=True
        )
        self.self_attention = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.feature_mapper = nn.Linear(combined_dim, feature_dim)

    def forward(self, positions, values, time_embed, patch_size, argo_mask=None):
        if positions.size(1) == 0:
            return torch.zeros((positions.size(0), 0, self.feature_dim), device=positions.device)

        time_embed_expanded = time_embed.unsqueeze(1).expand(-1, positions.size(1), -1)
        depths = positions[:, :, 0].float()
        y_coords = positions[:, :, 1].float()
        x_coords = positions[:, :, 2].float()
        depth_norm = torch.log1p(depths) / math.log(501.0)

        y_norm = y_coords / float(patch_size)
        x_norm = x_coords / float(patch_size)

        pos_normalized = torch.stack([depth_norm, y_norm, x_norm], dim=-1)
        pos_with_time = torch.cat([pos_normalized, time_embed_expanded], dim=-1)

        pos_embed = self.pos_encoder(pos_with_time)
        val_embed = self.temp_encoder(values.unsqueeze(-1))
        combined_features = torch.cat([pos_embed, val_embed], dim=-1)
        padding_mask = ~argo_mask if argo_mask is not None else None
        attended_features = self.self_attention(combined_features, src_key_padding_mask=padding_mask)

        return self.feature_mapper(attended_features)


class Lightweight3DLifter(nn.Module):
    def __init__(self, in_channels, out_channels, target_depth, target_h, target_w):
        super().__init__()
        self.target_depth = target_depth
        self.compress = nn.Conv2d(in_channels, in_channels // 2, 1)
        self.bn_c = nn.BatchNorm2d(in_channels // 2)
        self.act = nn.ReLU(inplace=True)

        self.spatial_up = nn.Sequential(
            nn.Upsample(size=(target_h, target_w), mode='bilinear', align_corners=False),
            nn.Conv2d(in_channels // 2, in_channels // 2, 3, padding=1),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True)
        )

        self.depth_expand = nn.Conv3d(in_channels // 2, out_channels, (3, 1, 1), padding=(1, 0, 0))
        self.bn_3d = nn.BatchNorm3d(out_channels)

    def forward(self, x):
        x = self.act(self.bn_c(self.compress(x)))
        x = self.spatial_up(x)
        x = x.unsqueeze(2).repeat(1, 1, self.target_depth, 1, 1)
        x = self.depth_expand(x)
        x = self.bn_3d(x)
        return x


class PhysicsModulation(nn.Module):
    def __init__(self, feat_channels, guide_channels, reduction=4):
        super().__init__()
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        hidden_dim = max(guide_channels // reduction, 32)
        self.fc = nn.Sequential(
            nn.Linear(guide_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feat_channels * 2)
        )
        nn.init.zeros_(self.fc[-1].weight)
        nn.init.zeros_(self.fc[-1].bias)

    def forward(self, x, guide_feat):
        guide_vec = self.global_pool(guide_feat).flatten(1)
        gamma_beta = self.fc(guide_vec)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        gamma = gamma.view(x.size(0), x.size(1), 1, 1, 1)
        beta = beta.view(x.size(0), x.size(1), 1, 1, 1)
        return x * (1 + gamma) + beta


class SpectralConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2, modes3):
        super(SpectralConv3d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.scale = (1 / (in_channels * out_channels))

        self.weights1_real = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3))
        self.weights1_imag = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3))
        self.weights2_real = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3))
        self.weights2_imag = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3))
        self.weights3_real = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3))
        self.weights3_imag = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3))
        self.weights4_real = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3))
        self.weights4_imag = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3))

    def compl_mul3d(self, input, weights):
        return torch.einsum("bixyz,ioxyz->boxyz", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        x = x.to(torch.float32)
        x_ft = torch.fft.rfftn(x, dim=[-3, -2, -1])

        weights1 = torch.complex(self.weights1_real, self.weights1_imag)
        weights2 = torch.complex(self.weights2_real, self.weights2_imag)
        weights3 = torch.complex(self.weights3_real, self.weights3_imag)
        weights4 = torch.complex(self.weights4_real, self.weights4_imag)

        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-3), x.size(-2), x.size(-1) // 2 + 1,
                             dtype=torch.cfloat, device=x.device)

        D_modes = min(self.modes1, x_ft.shape[2])
        H_modes = min(self.modes2, x_ft.shape[3])
        W_modes = min(self.modes3, x_ft.shape[4])

        out_ft[:, :, :D_modes, :H_modes, :W_modes] = self.compl_mul3d(x_ft[:, :, :D_modes, :H_modes, :W_modes],
                                                                      weights1[:, :, :D_modes, :H_modes, :W_modes])
        out_ft[:, :, -D_modes:, :H_modes, :W_modes] = self.compl_mul3d(x_ft[:, :, -D_modes:, :H_modes, :W_modes],
                                                                       weights2[:, :, :D_modes, :H_modes, :W_modes])
        out_ft[:, :, :D_modes, -H_modes:, :W_modes] = self.compl_mul3d(x_ft[:, :, :D_modes, -H_modes:, :W_modes],
                                                                       weights3[:, :, :D_modes, :H_modes, :W_modes])
        out_ft[:, :, -D_modes:, -H_modes:, :W_modes] = self.compl_mul3d(x_ft[:, :, -D_modes:, -H_modes:, :W_modes],
                                                                        weights4[:, :, :D_modes, :H_modes, :W_modes])

        x = torch.fft.irfftn(out_ft, s=(x.size(-3), x.size(-2), x.size(-1)))
        return x


class FNO3DBlock(nn.Module):
    def __init__(self, in_channels, out_channels, modes=(4, 4, 4)):
        super(FNO3DBlock, self).__init__()
        self.fno = SpectralConv3d(in_channels, out_channels, modes[0], modes[1], modes[2])
        self.w = nn.Conv3d(in_channels, out_channels, 1)
        self.bn = nn.BatchNorm3d(out_channels)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.bn(self.fno(x) + self.w(x)))


# ADCM
class CrossAttentionLayer(nn.Module):
    def __init__(self, query_dim, kv_dim, n_head=4):
        super().__init__()
        self.n_head = n_head
        self.head_dim = query_dim // n_head
        self.to_q = nn.Linear(query_dim, query_dim, bias=False)
        self.to_k = nn.Linear(kv_dim, query_dim, bias=False)
        self.to_v = nn.Linear(kv_dim, query_dim, bias=False)
        self.to_out = nn.Linear(query_dim, query_dim)

    def forward(self, query, key_value, kv_mask=None):
        B, C, D, H, W = query.shape
        query_flat = query.view(B, C, -1).transpose(1, 2)

        q = self.to_q(query_flat)
        k, v = self.to_k(key_value), self.to_v(key_value)

        q, k, v = map(lambda t: t.view(t.shape[0], -1, self.n_head, self.head_dim).transpose(1, 2), (q, k, v))

        attn_mask = None
        if kv_mask is not None:
            attn_mask = kv_mask.unsqueeze(1).unsqueeze(2)
        with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=True):
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

        out = out.transpose(1, 2).reshape(B, -1, C)
        return query + self.to_out(out).transpose(1, 2).view(B, C, D, H, W)

class DecoderBlock3D(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, argo_feature_dim, dropout_rate=0, use_adcm=True):
        super().__init__()
        self.use_adcm = use_adcm
        self.conv_reduce = nn.Conv3d(in_channels, in_channels // 2, kernel_size=3, padding=1, bias=False)
        self.bn_reduce = nn.BatchNorm3d(in_channels // 2)
        self.act_reduce = nn.ReLU(inplace=True)

        self.conv = nn.Sequential(
            nn.Conv3d(in_channels // 2 + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels), nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels), nn.ReLU(inplace=True),
            nn.Dropout3d(p=dropout_rate)
        )
        self.attention = CrossAttentionLayer(query_dim=out_channels, kv_dim=argo_feature_dim)

    def forward(self, x, skip_connection, argo_feat, argo_mask=None):
        x = F.interpolate(x, scale_factor=2, mode='trilinear', align_corners=False)
        x = self.act_reduce(self.bn_reduce(self.conv_reduce(x)))

        D_up, H_up, W_up = x.shape[2], x.shape[3], x.shape[4]

        if skip_connection.dim() == 4:
            if skip_connection.shape[2:] != (H_up, W_up):
                skip_connection = F.interpolate(skip_connection, size=(H_up, W_up), mode='bilinear',
                                                align_corners=False)
            skip_connection = skip_connection.unsqueeze(2).expand(-1, -1, D_up, -1, -1)

        if skip_connection.shape[2:] != x.shape[2:]:
            skip_connection = F.interpolate(skip_connection, size=(D_up, H_up, W_up), mode='trilinear',
                                            align_corners=False)

        x = torch.cat([x, skip_connection], dim=1)
        x = self.conv(x)
        if self.use_adcm and argo_feat.size(1) > 0:
            x = self.attention(x, argo_feat, kv_mask=argo_mask)
        return x


# 主网络PFSA-Net
class ReconstructorNet(nn.Module):
    def __init__(self, n_channels_out=1, dropout_rate=0, time_embed_dim=3, target_depth=51, patch_size=32,
                 n_phy_channels=2, deep_supervision=True,
                 use_psem=True, use_pscm=True, use_adcm=True):
        super().__init__()
        self.patch_size = patch_size
        self.target_depth = target_depth
        self.deep_supervision = deep_supervision
        self.use_adcm = use_adcm
        argo_feature_dim = 128

        self.phy_branch = PhysicsGuidanceEncoder(in_channels=n_phy_channels)
        self.sat_branch = SatelliteEncoderFGAM(patch_size=patch_size, num_clusters=3, use_psem=use_psem,
                                               use_pscm=use_pscm)
        self.argo_branch = ArgoBranch(time_embed_dim=time_embed_dim, feature_dim=argo_feature_dim)

        bottleneck_channels = 256
        self.initial_h = max(1, patch_size // 8)
        self.initial_w = max(1, patch_size // 8)
        self.initial_depth = (target_depth + 7) // 8

        self.lifter = Lightweight3DLifter(
            in_channels=512, out_channels=bottleneck_channels,
            target_depth=self.initial_depth, target_h=self.initial_h, target_w=self.initial_w
        )

        self.phy_modulation = PhysicsModulation(feat_channels=bottleneck_channels, guide_channels=32 * 8)

        d_modes = max(2, min(8, self.initial_depth // 2 + 1))
        h_modes = max(2, min(12, self.initial_h // 2 + 1))
        w_modes = max(2, min(12, self.initial_w // 2 + 1))
        self.fno_block = FNO3DBlock(in_channels=bottleneck_channels, out_channels=bottleneck_channels,
                                    modes=(d_modes, h_modes, w_modes))

        self.up1 = DecoderBlock3D(bottleneck_channels, 256, 128, argo_feature_dim, dropout_rate, use_adcm=use_adcm)
        self.up2 = DecoderBlock3D(128, 128, 64, argo_feature_dim, dropout_rate, use_adcm=use_adcm)
        self.up3 = DecoderBlock3D(64, 64, 32, argo_feature_dim, dropout_rate, use_adcm=use_adcm)

        self.final_refine = nn.Sequential(
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16), nn.ReLU(inplace=True),
            nn.Conv3d(16, n_channels_out, kernel_size=1)
        )

        if self.deep_supervision:
            self.ds_out1 = nn.Conv3d(128, n_channels_out, kernel_size=1)
            self.ds_out2 = nn.Conv3d(64, n_channels_out, kernel_size=1)

        self.final_activation = nn.Sigmoid()

    def forward(self, sat_input_2d, phy_input_2d, ctx_pos, ctx_vals, time_embed, argo_mask=None):
        guidance_features = self.phy_branch(phy_input_2d)
        sat_b, sat_s3, sat_s2, sat_s1 = self.sat_branch(sat_input_2d, guidance_features)

        if self.use_adcm and ctx_pos.size(1) > 0:
            with torch.autocast(device_type=ctx_pos.device.type, dtype=torch.float32):
                argo_feat = self.argo_branch(ctx_pos, ctx_vals, time_embed, self.patch_size, argo_mask=argo_mask)
        else:
            argo_feat = torch.zeros((sat_input_2d.size(0), 0, 128), device=sat_input_2d.device)

        x = self.lifter(sat_b)
        x = self.fno_block(x)
        x = self.phy_modulation(x, guidance_features['g4'])

        x_up1 = self.up1(x, sat_s3, argo_feat, argo_mask)
        x_up2 = self.up2(x_up1, sat_s2, argo_feat, argo_mask)
        x_up3 = self.up3(x_up2, sat_s1, argo_feat, argo_mask)

        x_resized = F.interpolate(x_up3, size=(self.target_depth, self.patch_size, self.patch_size), mode='trilinear',
                                  align_corners=False)
        logits = self.final_refine(x_resized)
        final_output = self.final_activation(logits)

        if self.deep_supervision and self.training:
            out_ds1 = self.final_activation(
                F.interpolate(self.ds_out1(x_up1), size=(self.target_depth, self.patch_size, self.patch_size),
                              mode='trilinear', align_corners=False))
            out_ds2 = self.final_activation(
                F.interpolate(self.ds_out2(x_up2), size=(self.target_depth, self.patch_size, self.patch_size),
                              mode='trilinear', align_corners=False))
            return [final_output, out_ds1, out_ds2]

        return final_output
