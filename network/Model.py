
import torch
import torch.nn as nn
import torch.nn.functional as F
from .blocks import *
#from blocks import *
from torchvision.models import resnet34, ResNet34_Weights
from einops import rearrange




class MetaFuse(nn.Module):
    """
    Meta Fuse (Spatial Meta Conditioning)
    x:        [B, C, H, W]
    metadata: [B, C_meta, H, W]
    """
    def __init__(self, dims, meta_dims):
        super(MetaFuse, self).__init__()

        # 将 metadata 映射到与 x 同通道数
        self.meta_proj = nn.Conv2d(meta_dims, dims, kernel_size=1)

        self.conv_in = nn.Conv2d(dims, dims, kernel_size=1)

        self.conv = nn.Sequential(
            nn.Conv2d(dims, 2 * dims, kernel_size=3, padding=1, groups=dims),
            nn.GELU(),
            nn.Conv2d(2 * dims, dims, kernel_size=1)
        )

    def forward(self, x, metadata):
        """
        x:        [B, C, H, W]
        metadata: [B, C_meta, H, W]
        """
        shortcut = x

        x = self.conv_in(x)

        # meta conditioning (spatial-wise)
        meta = self.meta_proj(metadata)          # [B, C, H, W]
        x = x * meta

        x = self.conv(x)
        x = x + shortcut

        return x


class DMCM(nn.Module):
    """
    元自注意力模块（Meta Self-attention, MeSA）
    核心设计：
        - 元信息引导Q：通过MetaFuse模块将元信息注入Q向量，让注意力自适应元信息
        - 轻量化K/V生成：线性层直接生成K/V，避免复杂计算
        - 多头注意力融合：标准化Q/K提升稳定性，可学习温度参数调节注意力分布
        - 端到端可训练：元信息与注意力权重联合优化
    Args:
        dims: 输入/输出特征通道数
        num_heads: 注意力头数（需整除dims）
        meta_dims: 元信息通道数
    """

    def __init__(self, dims, num_heads, meta_dims):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))  # 可学习注意力温度参数
        self.q = MetaFuse(dims, meta_dims)  # 元信息调制Q生成
        self.k = nn.Linear(dims, dims, bias=False)  # K生成（线性层）
        self.v = nn.Linear(dims, dims, bias=False)  # V生成（线性层）
        self.conv_out = nn.Conv2d(dims, dims, kernel_size=1, bias=False)  # 输出投影

    def forward(self, x, metadata):
        """
        前向传播：元调制Q生成→K/V生成→多头注意力→输出投影
        Args:
            x: 输入特征，shape=[b, dims, h, w]
            metadata: 元信息，shape=[b, meta_dims]（支持批量输入）
        Returns:
            元自注意力增强特征，shape=[b, dims, h, w]（与输入维度一致）
        """
        b, c, h, w = x.shape

        # 1. 元信息调制Q向量生成
        q = self.q(x, metadata)  # [b, dims, h, w]

        # 2. 维度转换：空间格式→序列格式（适配注意力计算）
        x_seq = rearrange(x, 'b c h w -> b (h w) c')  # [b, h×w, dims]
        q_seq = rearrange(q, 'b c h w -> b (h w) c')  # [b, h×w, dims]

        # 3. K/V生成（序列格式）
        k_seq = self.k(x_seq)  # [b, h×w, dims]
        v_seq = self.v(x_seq)  # [b, h×w, dims]

        # 4. 多头维度调整
        q_multi = rearrange(q_seq, 'b l (head c) -> b head c l', head=self.num_heads)  # [b, heads, c//heads, h×w]
        k_multi = rearrange(k_seq, 'b l (head c) -> b head c l', head=self.num_heads)
        v_multi = rearrange(v_seq, 'b l (head c) -> b head c l', head=self.num_heads)

        # 5. 标准化Q/K（提升注意力稳定性）
        q_norm = torch.nn.functional.normalize(q_multi, dim=-1)
        k_norm = torch.nn.functional.normalize(k_multi, dim=-1)

        # 6. 多头注意力计算
        attn = (q_norm @ k_norm.transpose(-2, -1)) * self.temperature  # 注意力得分+温度调节
        attn = attn.softmax(dim=-1)  # 权重归一化
        x_attn = attn @ v_multi  # 注意力加权V

        # 7. 维度恢复：多头→单头，序列→空间
        x_spatial = rearrange(x_attn, 'b head c (h w) -> b (head c) h w', h=h, w=w)  # [b, dims, h, w]

        # 8. 输出投影
        x_out = self.conv_out(x_spatial)
        return x_out
###################################

class ResNet(nn.Module):

    def __init__(self):
        """Generic resnet video generator.

        Args:
            block (nn.Module): resnet building block
            conv_makers (list(functions)): generator function for each layer
            layers (List[int]): number of blocks per layer
            stem (nn.Module, optional): Resnet stem, if None, defaults to conv-bn-relu. Defaults to None.
            num_classes (int, optional): Dimension of the final FC layer. Defaults to 400.
            zero_init_residual (bool, optional): Zero init bottleneck residual BN. Defaults to False.
        """
        super(ResNet, self).__init__()
        # self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.backbone = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
        # self.backbone = resnet101(weights=ResNet101_Weights.IMAGENET1K_V2)
        self.con1 = self.backbone.conv1
        self.bt1 = self.backbone.bn1
        self.re = self.backbone.relu


    def forward(self, x):
        x = self.re(self.bt1(self.con1(x)))
        x = self.backbone.layer1(x)
        x1 = x
        x = self.backbone.layer2(x)
        x2 = x
        x = self.backbone.layer3(x)
        x3 = x


        return x1, x2, x3
    
class PyramidPool(nn.Module):
    def __init__(self, in_channels, out_channels, pool_size):
        super(PyramidPool, self).__init__()
        self.features = nn.Sequential(
            nn.AdaptiveAvgPool2d(pool_size),
            nn.Conv2d(in_channels, out_channels, kernel_size=3,padding=pool_size,dilation=pool_size, bias=False),
            nn.BatchNorm2d(out_channels,momentum=0.99),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        size = x.shape
        output = nn.functional.interpolate(self.features(x), size[2:])
        return output

    
class APPM(nn.Module):
    def __init__(self):
        super(APPM, self).__init__()

        self.layer5a = PyramidPool(128, 256, 1)
        self.layer5b = PyramidPool(128, 256, 4)
        self.layer5c = PyramidPool(128, 256, 6)
        self.layer5d = PyramidPool(128, 256, 8)

        self.final = nn.Sequential(
            nn.Conv2d(1152, 256, 3, padding=1, bias=False),
            nn.Conv2d(256,128,3,padding=1,bias=False),
            nn.BatchNorm2d(128, momentum=.95),
            nn.ReLU(inplace=True)
        )



    def forward(self, x):
        x = self.final(torch.cat([
            x,
            self.layer5a(x),
            self.layer5b(x),
            self.layer5c(x),
            self.layer5d(x),
        ], 1))
        return x
    
class APPM1(nn.Module):
    def __init__(self):
        super(APPM1, self).__init__()

        self.layer5a = PyramidPool(64, 128, 1)
        self.layer5b = PyramidPool(64, 128, 4)
        self.layer5c = PyramidPool(64, 128, 6)
        self.layer5d = PyramidPool(64, 128, 8)

        self.final = nn.Sequential(
            nn.Conv2d(576, 128, 3, padding=1, bias=False),
            nn.Conv2d(128,64,3,padding=1,bias=False),
            nn.BatchNorm2d(64, momentum=.95),
            nn.ReLU(inplace=True)
        )



    def forward(self, x):
        x = self.final(torch.cat([
            x,
            self.layer5a(x),
            self.layer5b(x),
            self.layer5c(x),
            self.layer5d(x),
        ], 1))
        return x

class APPM2(nn.Module):
    def __init__(self):
        super(APPM2, self).__init__()

        self.layer5a = PyramidPool(256, 512, 1)
        self.layer5b = PyramidPool(256, 512, 4)
        self.layer5c = PyramidPool(256, 512, 6)
        self.layer5d = PyramidPool(256, 512, 8)

        self.final = nn.Sequential(
            nn.Conv2d(2304, 512, 3, padding=1, bias=False),
            nn.Conv2d(512,256,3,padding=1,bias=False),
            nn.BatchNorm2d(256, momentum=.95),
            nn.ReLU(inplace=True)
        )



    def forward(self, x):
        x = self.final(torch.cat([
            x,
            self.layer5a(x),
            self.layer5b(x),
            self.layer5c(x),
            self.layer5d(x),
        ], 1))
        return x


class DMC(nn.Module):
    def __init__(self, num_res=6):
        super(DMC, self).__init__()

        base_channel = 32
        self.cnn = ResNet()

        self.feat_extract = nn.ModuleList([
            BasicConv(3, base_channel, kernel_size=3, relu=True, stride=1),
            BasicConv(base_channel, base_channel*2, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel*2, base_channel*4, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel*4, base_channel*8, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel*8, base_channel*4, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel*4, base_channel*2, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel*2, base_channel, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel, 3, kernel_size=3, relu=False, stride=1)
        ])

        self.FCAM = nn.ModuleList([
            FCAM(base_channel * 8, num_res),

        ])

        self.PSRD = nn.ModuleList([
            PSRD(base_channel * 4, num_res),
            PSRD(base_channel * 2, num_res),
            PSRD(base_channel, num_res)
        ])

        self.Convs = nn.ModuleList([
            BasicConv(base_channel * 8, base_channel * 4, kernel_size=1, relu=True, stride=1),
            BasicConv(base_channel * 4, base_channel * 2, kernel_size=1, relu=True, stride=1),
            BasicConv(base_channel * 2, base_channel, kernel_size=1, relu=True, stride=1),
        ])

        self.ConvsOut = nn.ModuleList(
            [
                BasicConv(base_channel * 4, 3, kernel_size=3, relu=False, stride=1),
                BasicConv(base_channel * 2 , 3, kernel_size=3, relu=False, stride=1),
            ]
        )

        self.DMCM = nn.ModuleList([
            DMCM(base_channel*8, 4, base_channel*8)
        ])

        self.DMCM1 = nn.ModuleList([
            DMCM(base_channel*2, 4, base_channel*2)
        ])

        self.Merge1 = Merge(base_channel * 4)
        self.Merge2 = Merge(base_channel * 8)
        

        self.mslayer = APPM()
        self.mslayer1 = APPM1()
        self.mslayer2 = APPM2()

    def forward(self, x):


        z2, z4, z6 = self.cnn(x)        


        z4 = self.mslayer(z4)
        z2 = self.mslayer1(z2)
        z6 = self.mslayer2(z6)

        
        # 256
        z0 = self.feat_extract[0](x) # 32, H
        
        # 128
        z0_1 = self.feat_extract[1](z0) # 64, H/2erge
        z2_1 = self.DMCM1[0](z2, z0_1)
        
        # 64
        z2_1_1 = self.feat_extract[2](z2_1) # 128, H/4
        z4_1 = self.Merge1(z2_1_1, z4)
        

        z4_1_1 = self.feat_extract[3](z4_1) # 256, H/4
        z6_1 = self.Merge2(z4_1_1, z6)

        D6_fft = self.FCAM[0](z6_1) # 128, H/4
        D6 = self.DMCM[0](z6_1, D6_fft)
       
        # 128
        D6 = self.feat_extract[4](D6) # 64, H/2
       

        z4_1 = torch.cat([z4_1, D6], dim=1)
        z4_1 = self.Convs[0](z4_1)
        D4_fft = self.PSRD[0](z4_1)
        
        # 256
        D4 = self.feat_extract[5](D4_fft)
       

        z2_1 = torch.cat([z2_1, D4], dim=1)
        z2_1 = self.Convs[1](z2_1)
        D2_fft = self.PSRD[1](z2_1)
        
        D2 = self.feat_extract[6](D2_fft)
       

        z0 = torch.cat([z0, D2], dim=1)
        z0 = self.Convs[2](z0)
        D0_fft = self.PSRD[2](z0)
       
        D0 = self.feat_extract[7](D0_fft)

        return D0





