"""VLA policy  A_t = pi_theta(I_t, L_t, S_t, M_t)  with per-modality ablation switches.

Token layout fed to the transformer backbone:
  [CLS] + 64 world-anchored query tokens (8x8 grid, 1 m cells) + language tokens
  (+ state token) (+ 36 egocentric image tokens when the pose is unavailable)

Each world query token carries what is known about its 1 m cell:
  query_k = learned + world_pos_k + MapEnc(M_t)_k + WorldImgEnc(warp(I_t, S_t))_k
The camera image is lifted into the world grid with the robot pose (known-geometry BEV
projection). Without the state modality the pose is unknown, so the image enters as
egocentric tokens instead and the model has to learn that mapping implicitly.
"""
import torch
import torch.nn as nn

from ..sim.world import AVOIDABLE, NUM_CLASSES, WORLD_SIZE
from .action_head import ActionHead
from .backbone import Backbone
from .language_encoder import LanguageEncoder
from .vision_encoder import (MapEncoder, StateEncoder, VisionEncoder, WorldImageEncoder,
                             world_pos_embedding)

MODALITIES = ("image", "language", "state", "map")


class VLAPolicy(nn.Module):
    def __init__(self, vocab_size, d=96, layers=4, heads=4, ffn=192,
                 use_image=True, use_language=True, use_state=True, use_map=True):
        super().__init__()
        self.use = dict(image=use_image, language=use_language, state=use_state, map=use_map)
        self.world_img = WorldImageEncoder(d) if (use_image and use_state) else None
        self.ego_img = VisionEncoder(d) if (use_image and not use_state) else None
        self.lang = LanguageEncoder(vocab_size, d) if use_language else None
        self.state = StateEncoder(d, WORLD_SIZE) if use_state else None
        self.map = MapEncoder(NUM_CLASSES, d) if use_map else None
        self.register_buffer("wpos", world_pos_embedding(d))
        self.query = nn.Parameter(torch.randn(1, 64, d) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.type_emb = nn.Embedding(6, d)  # cls, query, image, lang, state, map
        self.backbone = Backbone(d, layers, heads, ffn)
        self.head = ActionHead(d, 2, len(AVOIDABLE), WORLD_SIZE)

    def forward(self, image, ids, tri, state, semmap):
        B = state.shape[0]
        dev = state.device
        q = self.query + self.wpos + self.type_emb.weight[1]
        q = q.expand(B, -1, -1)
        if self.map is not None:
            q = q + self.map(semmap)
        if self.world_img is not None:
            q = q + self.world_img(image, state)
        toks = [self.cls.expand(B, -1, -1) + self.type_emb.weight[0], q]
        masks = [torch.zeros(B, 65, dtype=torch.bool, device=dev)]
        if self.ego_img is not None:
            t = self.ego_img(image) + self.type_emb.weight[2]
            toks.append(t); masks.append(torch.zeros(B, t.shape[1], dtype=torch.bool, device=dev))
        if self.lang is not None:
            t, m = self.lang(ids, tri)
            toks.append(t + self.type_emb.weight[3]); masks.append(m)
        if self.state is not None:
            t = self.state(state) + self.type_emb.weight[4]
            toks.append(t); masks.append(torch.zeros(B, 1, dtype=torch.bool, device=dev))
        x = self.backbone(torch.cat(toks, 1), torch.cat(masks, 1))
        return self.head(x[:, 0], x[:, 1:65])

    def trainable_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
