import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from .layers import GuideDecoder
from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.blocks.upsample import SubpixelUpsample
from transformers import AutoTokenizer, AutoModel



class BERTModel(nn.Module):

    def __init__(self, bert_type, project_dim):

        super(BERTModel, self).__init__()

        self.model = AutoModel.from_pretrained(bert_type,output_hidden_states=True,trust_remote_code=True)
        self.project_head = nn.Sequential(             
            nn.Linear(768, project_dim),
            nn.LayerNorm(project_dim),             
            nn.GELU(),             
            nn.Linear(project_dim, project_dim)
        )
        # freeze the parameters
        for param in self.model.parameters():
            param.requires_grad = False

    def forward(self, input_ids, attention_mask):

        output = self.model(input_ids=input_ids, attention_mask=attention_mask,output_hidden_states=True,return_dict=True)
        # get 1+2+last layer
        last_hidden_states = torch.stack([output['hidden_states'][1], output['hidden_states'][2], output['hidden_states'][-1]]) # n_layer, batch, seqlen, emb_dim
        embed = last_hidden_states.permute(1,0,2,3).mean(2).mean(1) # pooling
        embed = self.project_head(embed)

        return {'feature':output['hidden_states'],'project':embed}

class VisionModel(nn.Module):

    def __init__(self, vision_type, project_dim):
        super(VisionModel, self).__init__()

        self.model = AutoModel.from_pretrained(vision_type,output_hidden_states=True)   
        self.project_head = nn.Linear(768, project_dim)
        self.spatial_dim = 768

    def forward(self, x):

        output = self.model(x, output_hidden_states=True)
        embeds = output['pooler_output'].squeeze()
        project = self.project_head(embeds)

        return {"feature":output['hidden_states'], "project":project}


class LanGuideMedSeg(nn.Module):

    def __init__(self, bert_type, vision_type, project_dim=512):

        super(LanGuideMedSeg, self).__init__()

        self.encoder = VisionModel(vision_type, project_dim)
        self.text_encoder = BERTModel(bert_type, project_dim)

        self.spatial_dim = [7,14,28,56]    # 224*224
        feature_dim = [768,384,192,96]

        self.decoder16 = GuideDecoder(feature_dim[0],feature_dim[1],self.spatial_dim[0],24)
        self.decoder8 = GuideDecoder(feature_dim[1],feature_dim[2],self.spatial_dim[1],12)
        self.decoder4 = GuideDecoder(feature_dim[2],feature_dim[3],self.spatial_dim[2],9)
        self.decoder1 = SubpixelUpsample(2,feature_dim[3],24,4)
        self.out = UnetOutBlock(2, in_channels=24, out_channels=1)

    def forward(self, data):

        image, text = data
        if image.shape[1] == 1:   
            image = repeat(image,'b 1 h w -> b c h w',c=3)

        image_output = self.encoder(image)
        image_features, image_project = image_output['feature'], image_output['project']
        text_output = self.text_encoder(text['input_ids'],text['attention_mask'])
        text_embeds, text_project = text_output['feature'],text_output['project']

        if len(image_features[0].shape) == 4: 
            image_features = image_features[1:]  # 4 8 16 32   convnext: Embedding + 4 layers feature map
            image_features = [rearrange(item,'b c h w -> b (h w) c') for item in image_features] 

        os32 = image_features[3]
        os16 = self.decoder16(os32,image_features[2], text_embeds[-1])
        os8 = self.decoder8(os16,image_features[1], text_embeds[-1])
        os4 = self.decoder4(os8,image_features[0], text_embeds[-1])
        os4 = rearrange(os4, 'B (H W) C -> B C H W',H=self.spatial_dim[-1],W=self.spatial_dim[-1])
        os1 = self.decoder1(os4)

        out = self.out(os1).sigmoid()

        return out


class LanGuideMedSegStage4(nn.Module):
    """Paper LanGuide + a 4th GuideDecoder at 56→112 before the final upsample.

    Motivation: hard cases are tiny focal lesions; the stock model drops text
    guidance after 56×56 and jumps ×4 with SubpixelUpsample only. An extra
    text-conditioned stage at 112×112 keeps language–vision fusion closer to
    pixel scale. ConvNeXt has no native 112 skip → bilinear-upsample the 56
    stem map and 1×1-project channels.

    Safeguards vs naive 4th stage:
      - fine GuideDecoder **disables self-attn** (56² tokens would be ~16× cost
        of paper's finest stage); keeps cheap text cross-attn only
      - ``guide_scale_init`` near 0 so text does not dominate early training
      - prefer ``init_ckpt`` of a 3-stage run (shared encoder/decoders) + smaller bs
    """

    def __init__(
        self,
        bert_type,
        vision_type,
        project_dim=512,
        *,
        fine_use_self_attn: bool = False,
        fine_guide_scale_init: float = 0.1,
    ):
        super().__init__()

        self.encoder = VisionModel(vision_type, project_dim)
        self.text_encoder = BERTModel(bert_type, project_dim)

        # 7 → 14 → 28 → 56 → 112 → 224
        self.spatial_dim = [7, 14, 28, 56, 112]
        feature_dim = [768, 384, 192, 96, 48]

        self.decoder16 = GuideDecoder(feature_dim[0], feature_dim[1], self.spatial_dim[0], 24)
        self.decoder8 = GuideDecoder(feature_dim[1], feature_dim[2], self.spatial_dim[1], 12)
        self.decoder4 = GuideDecoder(feature_dim[2], feature_dim[3], self.spatial_dim[2], 9)
        # NEW stage: 56 (96ch) → 112 (48ch); soft text gate, no self-attn by default
        self.decoder2 = GuideDecoder(
            feature_dim[3],
            feature_dim[4],
            self.spatial_dim[3],
            9,
            use_self_attn=fine_use_self_attn,
            guide_scale_init=fine_guide_scale_init,
        )
        self.skip112_proj = nn.Conv2d(feature_dim[3], feature_dim[4], kernel_size=1)
        # zero-init skip proj → start as "no extra high-res skip signal"
        nn.init.zeros_(self.skip112_proj.weight)
        nn.init.zeros_(self.skip112_proj.bias)
        # 112 → 224 (×2), was ×4 from 56 in the 3-stage paper model
        self.decoder1 = SubpixelUpsample(2, feature_dim[4], 24, 2)
        self.out = UnetOutBlock(2, in_channels=24, out_channels=1)

    def forward(self, data):
        image, text = data
        if image.shape[1] == 1:
            image = repeat(image, "b 1 h w -> b c h w", c=3)

        image_output = self.encoder(image)
        image_features = image_output["feature"]
        text_output = self.text_encoder(text["input_ids"], text["attention_mask"])
        text_embeds = text_output["feature"]

        if len(image_features[0].shape) == 4:
            image_features = image_features[1:]
            image_features = [rearrange(item, "b c h w -> b (h w) c") for item in image_features]

        txt = text_embeds[-1]
        os32 = image_features[3]
        os16 = self.decoder16(os32, image_features[2], txt)
        os8 = self.decoder8(os16, image_features[1], txt)
        os4 = self.decoder4(os8, image_features[0], txt)

        # synthetic 112 skip from 56 stem
        skip56 = rearrange(
            image_features[0],
            "B (H W) C -> B C H W",
            H=self.spatial_dim[3],
            W=self.spatial_dim[3],
        )
        skip112 = F.interpolate(skip56, scale_factor=2, mode="bilinear", align_corners=False)
        skip112 = self.skip112_proj(skip112)
        skip112 = rearrange(skip112, "B C H W -> B (H W) C")

        os2 = self.decoder2(os4, skip112, txt)
        os2 = rearrange(
            os2,
            "B (H W) C -> B C H W",
            H=self.spatial_dim[4],
            W=self.spatial_dim[4],
        )
        os1 = self.decoder1(os2)
        return self.out(os1).sigmoid()

