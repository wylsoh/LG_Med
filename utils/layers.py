import torch
import torch.nn as nn
from einops import rearrange, repeat
import math
import torch.nn.functional as F
from monai.networks.blocks.unetr_block import UnetrUpBlock


class PositionalEncoding(nn.Module):

    def __init__(self, d_model:int, dropout=0, max_len:int=5000) -> None:

        super(PositionalEncoding, self).__init__()
        
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1) 
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term) 
        pe[:, 1::2] = torch.cos(position * div_term) 
        pe = pe.unsqueeze(0)  # size=(1, L, d_model)
        self.register_buffer('pe', pe)  

    def forward(self, x):

        #  output = word_embedding + positional_embedding
        x = x + nn.Parameter(self.pe[:, :x.size(1)],requires_grad=False) #size = [batch, L, d_model]
        return self.dropout(x) # size = [batch, L, d_model]



class GuideDecoderLayer(nn.Module):

    def __init__(
        self,
        in_channels: int,
        output_text_len: int,
        input_text_len: int = 24,
        embed_dim: int = 768,
        *,
        use_self_attn: bool = True,
        guide_scale_init: float = 1.421,
    ):

        super(GuideDecoderLayer, self).__init__()

        self.in_channels = in_channels
        self.use_self_attn = bool(use_self_attn)

        self.self_attn_norm = nn.LayerNorm(in_channels)
        self.cross_attn_norm = nn.LayerNorm(in_channels)

        self.self_attn = (
            nn.MultiheadAttention(embed_dim=in_channels, num_heads=1, batch_first=True)
            if self.use_self_attn
            else None
        )
        self.cross_attn = nn.MultiheadAttention(embed_dim=in_channels,num_heads=4,batch_first=True)

        self.text_project = nn.Sequential(
            nn.Conv1d(input_text_len,output_text_len,kernel_size=1,stride=1),
            nn.GELU(),
            nn.Linear(embed_dim,in_channels),
            nn.LeakyReLU(),
        )

        self.vis_pos = PositionalEncoding(in_channels)
        self.txt_pos = PositionalEncoding(in_channels,max_len=output_text_len)

        self.norm1 = nn.LayerNorm(in_channels)
        self.norm2 = nn.LayerNorm(in_channels)

        # Fine stages should start near 0 so text does not swamp visual detail.
        self.scale = nn.Parameter(torch.tensor(float(guide_scale_init)), requires_grad=True)


    def forward(self, x, txt, gate=None):

        '''
        x:[B N C1]
        txt:[B,L,C]
        gate:[B,1,1] optional trust gate in [0,1]
        '''
        txt = self.text_project(txt)

        vis = x
        # Self-Attention (optional — O(N^2); disable on large spatial grids)
        if self.self_attn is not None:
            vis2 = self.norm1(x)
            q = k = self.vis_pos(vis2)
            vis2 = self.self_attn(q, k, value=vis2)[0]
            vis2 = self.self_attn_norm(vis2)
            vis = x + vis2

        # Cross-Attention (Q=N, K=L_text ≪ N → cheap even at 56×56)
        vis2 = self.norm2(vis)
        vis2,_ = self.cross_attn(query=self.vis_pos(vis2),
                                   key=self.txt_pos(txt),
                                   value=txt)
        vis2 = self.cross_attn_norm(vis2)
        if gate is not None:
            vis = vis + gate * self.scale * vis2
        else:
            vis = vis + self.scale * vis2

        return vis

class GuideDecoder(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        spatial_size,
        text_len,
        *,
        use_self_attn: bool = True,
        guide_scale_init: float = 1.421,
        use_guide: bool = True,
        skip_fuse: str = "none",
    ) -> None:

        super().__init__()

        self.use_guide = bool(use_guide)
        self.skip_fuse_mode = str(skip_fuse or "none").lower().strip()
        self.guide_layer = (
            GuideDecoderLayer(
                in_channels,
                text_len,
                use_self_attn=use_self_attn,
                guide_scale_init=guide_scale_init,
            )
            if self.use_guide
            else None
        )
        self.spatial_size = spatial_size
        self.decoder = UnetrUpBlock(2,in_channels,out_channels,3,2,norm_name='BATCH')

        # Exp4: deeper conv fuse of high-res skip with post-upsample features
        # (minimal alternative to an extra boundary head).
        if self.skip_fuse_mode in ("deep", "conv", "fuse"):
            self.skip_fuse = nn.Sequential(
                nn.Conv2d(out_channels * 2, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.GELU(),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.GELU(),
            )
            # residual starts near 0 so training stays stable
            nn.init.zeros_(self.skip_fuse[3].weight)
        else:
            self.skip_fuse = None

    
    def forward(self, vis, skip_vis, txt, gate=None):

        if self.guide_layer is not None and txt is not None:
            vis = self.guide_layer(vis, txt, gate=gate)

        vis = rearrange(vis,'B (H W) C -> B C H W',H=self.spatial_size,W=self.spatial_size)
        skip_vis = rearrange(skip_vis,'B (H W) C -> B C H W',H=self.spatial_size*2,W=self.spatial_size*2)

        output = self.decoder(vis,skip_vis)
        if self.skip_fuse is not None:
            # skip_vis already at 2H with out_channels (ConvNeXt stage dims match UnetrUp)
            output = output + self.skip_fuse(torch.cat([output, skip_vis], dim=1))
        output = rearrange(output,'B C H W -> B (H W) C')

        return output


