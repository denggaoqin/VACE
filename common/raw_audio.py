from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


_TRUE_VALUES = {"1", "true", "yes", "y", "on"}
_FALSE_VALUES = {"0", "false", "no", "n", "off"}


def parse_bool_env(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ValueError(
        f"Expected boolean env value from {sorted(_TRUE_VALUES | _FALSE_VALUES)}, "
        f"got {value!r}"
    )


class AudioPrefixProjector(nn.Module):
    def __init__(
        self,
        audio_dim: int,
        hidden_size: int,
        num_audio_tokens: int = 8,
        bottleneck_dim: int | None = None,
        use_gate: bool = False,
        gate_init: float = 0.05,
    ):
        super().__init__()
        self.audio_dim = int(audio_dim)
        self.hidden_size = int(hidden_size)
        self.num_audio_tokens = int(num_audio_tokens)
        self.bottleneck_dim = int(bottleneck_dim or hidden_size)
        self.use_gate = bool(use_gate)
        self.proj = nn.Sequential(
            nn.Linear(self.audio_dim, self.bottleneck_dim),
            nn.GELU(),
            nn.Linear(self.bottleneck_dim, self.num_audio_tokens * self.hidden_size),
        )
        if self.use_gate:
            init = torch.tensor(float(gate_init)).clamp(1e-4, 1.0 - 1e-4)
            logit = torch.log(init / (1.0 - init))
            self.gate_logit = nn.Parameter(logit)
        else:
            self.register_parameter("gate_logit", None)

    def forward(self, audio_emb: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj[0].weight.dtype
        prefix = self.proj(audio_emb.to(dtype=target_dtype))
        prefix = prefix.view(audio_emb.shape[0], self.num_audio_tokens, self.hidden_size)
        if self.gate_logit is not None:
            gate = torch.sigmoid(self.gate_logit).to(dtype=prefix.dtype)
            prefix = prefix * gate
        return prefix


class AudioResidualFusionHead(nn.Module):
    def __init__(
        self,
        audio_dim: int,
        num_classes: int,
        bottleneck_dim: int = 256,
        use_gate: bool = True,
        gate_init: float = 0.05,
    ):
        super().__init__()
        self.audio_dim = int(audio_dim)
        self.num_classes = int(num_classes)
        self.bottleneck_dim = int(bottleneck_dim)
        self.use_gate = bool(use_gate)
        self.proj = nn.Sequential(
            nn.Linear(self.audio_dim, self.bottleneck_dim),
            nn.GELU(),
            nn.Linear(self.bottleneck_dim, self.num_classes),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)
        if self.use_gate:
            init = torch.tensor(float(gate_init)).clamp(1e-4, 1.0 - 1e-4)
            logit = torch.log(init / (1.0 - init))
            self.gate_logit = nn.Parameter(logit)
        else:
            self.register_parameter("gate_logit", None)

    def forward(self, audio_emb: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj[0].weight.dtype
        logits = self.proj(audio_emb.to(dtype=target_dtype))
        if self.gate_logit is not None:
            gate = torch.sigmoid(self.gate_logit).to(dtype=logits.dtype)
            logits = logits * gate
        return logits


class FaceValidatedAudioLateFusionHead(nn.Module):
    """Uses direct visual evidence to gate class-wise audio logit corrections."""

    def __init__(
        self,
        audio_dim: int,
        face_dim: int,
        num_classes: int,
        bottleneck_dim: int = 256,
        gate_hidden_dim: int = 64,
        gate_init: float = 0.05,
    ):
        super().__init__()
        self.audio_dim = int(audio_dim)
        self.face_dim = int(face_dim)
        self.num_classes = int(num_classes)
        self.bottleneck_dim = int(bottleneck_dim)
        self.gate_hidden_dim = int(gate_hidden_dim)
        self.audio_encoder = nn.Sequential(
            nn.LayerNorm(self.audio_dim),
            nn.Linear(self.audio_dim, self.bottleneck_dim),
            nn.GELU(),
            nn.Linear(self.bottleneck_dim, self.num_classes),
        )
        self.face_encoder = nn.Sequential(
            nn.LayerNorm(self.face_dim),
            nn.Linear(self.face_dim, self.bottleneck_dim),
            nn.GELU(),
            nn.Linear(self.bottleneck_dim, self.num_classes),
        )

        # Five class-local probabilities plus confidence/margin summaries
        # for each modality. The MLP is shared across emotion classes.
        self.gate_feature_dim = 11
        self.class_gate = nn.Sequential(
            nn.Linear(self.gate_feature_dim, self.gate_hidden_dim),
            nn.GELU(),
            nn.Linear(self.gate_hidden_dim, 1),
        )
        nn.init.zeros_(self.class_gate[-1].weight)
        init = torch.tensor(float(gate_init)).clamp(1e-4, 1.0 - 1e-4)
        gate_bias = torch.log(init / (1.0 - init))
        nn.init.constant_(self.class_gate[-1].bias, float(gate_bias))

    @staticmethod
    def _confidence_and_margin(
        probabilities: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        top_values = probabilities.topk(k=2, dim=-1).values
        return top_values[:, 0], top_values[:, 0] - top_values[:, 1]

    def compute_gate_logits(
        self,
        baseline_logits: torch.Tensor,
        audio_logits: torch.Tensor,
        face_logits: torch.Tensor,
    ) -> torch.Tensor:
        baseline_prob = F.softmax(baseline_logits.float(), dim=-1)
        audio_prob = F.softmax(audio_logits.float(), dim=-1)
        face_prob = F.softmax(face_logits.float(), dim=-1)
        baseline_conf, baseline_margin = self._confidence_and_margin(
            baseline_prob
        )
        audio_conf, audio_margin = self._confidence_and_margin(audio_prob)
        face_conf, face_margin = self._confidence_and_margin(face_prob)

        class_features = torch.stack(
            [
                baseline_prob,
                audio_prob,
                face_prob,
                torch.abs(audio_prob - face_prob),
                audio_prob * face_prob,
                baseline_conf.unsqueeze(-1).expand_as(baseline_prob),
                baseline_margin.unsqueeze(-1).expand_as(baseline_prob),
                audio_conf.unsqueeze(-1).expand_as(audio_prob),
                audio_margin.unsqueeze(-1).expand_as(audio_prob),
                face_conf.unsqueeze(-1).expand_as(face_prob),
                face_margin.unsqueeze(-1).expand_as(face_prob),
            ],
            dim=-1,
        )
        gate_dtype = self.class_gate[0].weight.dtype
        return self.class_gate(class_features.to(gate_dtype)).squeeze(-1)

    def forward(
        self,
        audio_emb: torch.Tensor,
        face_emb: torch.Tensor,
        baseline_logits: torch.Tensor,
        has_audio: torch.Tensor | list[bool] | None = None,
        has_face: torch.Tensor | list[bool] | None = None,
        fusion_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        audio_dtype = self.audio_encoder[1].weight.dtype
        face_dtype = self.face_encoder[1].weight.dtype
        audio_logits = self.audio_encoder(audio_emb.to(dtype=audio_dtype))
        face_logits = self.face_encoder(face_emb.to(dtype=face_dtype))
        baseline_logits = baseline_logits.to(
            device=audio_logits.device,
            dtype=audio_logits.dtype,
        )
        gate_logits = self.compute_gate_logits(
            baseline_logits,
            audio_logits,
            face_logits,
        )
        class_gate = torch.sigmoid(gate_logits)

        valid = torch.ones(
            audio_logits.shape[0],
            dtype=torch.bool,
            device=audio_logits.device,
        )
        if has_audio is not None:
            valid &= torch.as_tensor(
                has_audio,
                dtype=torch.bool,
                device=valid.device,
            )
        if has_face is not None:
            valid &= torch.as_tensor(
                has_face,
                dtype=torch.bool,
                device=valid.device,
            )
        class_gate = torch.where(
            valid.unsqueeze(-1),
            class_gate,
            torch.zeros_like(class_gate),
        )
        centered_audio_logits = (
            audio_logits - audio_logits.mean(dim=-1, keepdim=True)
        )
        fused_logits = (
            baseline_logits
            + float(fusion_scale) * class_gate * centered_audio_logits
        )
        return {
            "fused_logits": fused_logits,
            "audio_logits": audio_logits,
            "face_logits": face_logits,
            "audio_delta_logits": centered_audio_logits,
            "gate_logits": gate_logits,
            "class_gate": class_gate,
            "valid": valid,
        }


class DescriptionConditionedAudioResidualProjector(nn.Module):
    def __init__(
        self,
        audio_dim: int,
        hidden_size: int,
        bottleneck_dim: int = 256,
        gate_init: float = 0.02,
    ):
        super().__init__()
        self.audio_dim = int(audio_dim)
        self.hidden_size = int(hidden_size)
        self.bottleneck_dim = int(bottleneck_dim)
        self.audio_encoder = nn.Sequential(
            nn.Linear(self.audio_dim, self.bottleneck_dim),
            nn.GELU(),
        )
        self.description_encoder = nn.Sequential(
            nn.Linear(self.hidden_size, self.bottleneck_dim),
            nn.GELU(),
        )
        self.residual_norm = nn.LayerNorm(self.bottleneck_dim)
        self.to_delta = nn.Linear(
            self.bottleneck_dim,
            self.hidden_size,
        )
        nn.init.zeros_(self.to_delta.weight)
        nn.init.zeros_(self.to_delta.bias)
        init = torch.tensor(float(gate_init)).clamp(1e-4, 1.0 - 1e-4)
        self.gate_logit = nn.Parameter(torch.log(init / (1.0 - init)))

    def forward(
        self,
        audio_emb: torch.Tensor,
        description_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target_dtype = self.audio_encoder[0].weight.dtype
        audio_latent = self.audio_encoder(audio_emb.to(dtype=target_dtype))
        covered_latent = self.description_encoder(
            description_emb.to(dtype=target_dtype)
        )
        residual_latent = self.residual_norm(audio_latent - covered_latent)
        residual_delta = self.to_delta(residual_latent)
        gate = torch.sigmoid(self.gate_logit).to(dtype=residual_delta.dtype)
        return residual_delta * gate, audio_latent, covered_latent


class FaceValidatedDescriptionConditionedAudioResidualProjector(nn.Module):
    """Adds an audio residual only when textual facial evidence supports it."""

    def __init__(
        self,
        audio_dim: int,
        hidden_size: int,
        bottleneck_dim: int = 256,
        gate_init: float = 0.02,
        missing_face_gate: float = 0.0,
        face_dim: int | None = None,
        use_cosine_feature: bool = False,
    ):
        super().__init__()
        self.audio_dim = int(audio_dim)
        self.hidden_size = int(hidden_size)
        self.bottleneck_dim = int(bottleneck_dim)
        self.missing_face_gate = float(missing_face_gate)
        self.face_dim = int(face_dim or hidden_size)
        self.use_cosine_feature = bool(use_cosine_feature)
        self.audio_encoder = nn.Sequential(
            nn.Linear(self.audio_dim, self.bottleneck_dim),
            nn.GELU(),
        )
        self.description_encoder = nn.Sequential(
            nn.Linear(self.hidden_size, self.bottleneck_dim),
            nn.GELU(),
        )
        self.face_encoder = nn.Sequential(
            nn.Linear(self.face_dim, self.bottleneck_dim),
            nn.GELU(),
        )
        self.residual_norm = nn.LayerNorm(self.bottleneck_dim)
        self.to_delta = nn.Linear(self.bottleneck_dim, self.hidden_size)
        nn.init.zeros_(self.to_delta.weight)
        nn.init.zeros_(self.to_delta.bias)

        gate_input_dim = self.bottleneck_dim * 4
        if self.use_cosine_feature:
            gate_input_dim += 1
        self.face_gate = nn.Sequential(
            nn.Linear(gate_input_dim, self.bottleneck_dim),
            nn.GELU(),
            nn.Linear(self.bottleneck_dim, 1),
        )
        nn.init.zeros_(self.face_gate[-1].weight)
        init = torch.tensor(float(gate_init)).clamp(1e-4, 1.0 - 1e-4)
        gate_bias = torch.log(init / (1.0 - init))
        nn.init.constant_(self.face_gate[-1].bias, float(gate_bias))

    def forward(
        self,
        audio_emb: torch.Tensor,
        description_emb: torch.Tensor,
        face_emb: torch.Tensor,
        has_face: torch.Tensor | list[bool] | None = None,
        detach_gate: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        target_dtype = self.audio_encoder[0].weight.dtype
        audio_latent = self.audio_encoder(audio_emb.to(dtype=target_dtype))
        covered_latent = self.description_encoder(
            description_emb.to(dtype=target_dtype)
        )
        face_latent = self.face_encoder(face_emb.to(dtype=target_dtype))
        residual_latent = self.residual_norm(audio_latent - covered_latent)
        sample_gate = self.compute_gate_from_latents(
            residual_latent,
            face_latent,
            has_face=has_face,
        )
        residual_delta = self.to_delta(residual_latent)
        applied_gate = sample_gate.detach() if detach_gate else sample_gate
        return (
            residual_delta * applied_gate.unsqueeze(-1),
            audio_latent,
            covered_latent,
            sample_gate,
        )

    def compute_gate_from_face_embedding(
        self,
        residual_latent: torch.Tensor,
        face_emb: torch.Tensor,
        has_face: torch.Tensor | list[bool] | None = None,
    ) -> torch.Tensor:
        face_latent = self.encode_face(face_emb)
        return self.compute_gate_from_latents(
            residual_latent,
            face_latent,
            has_face=has_face,
        )

    def encode_face(self, face_emb: torch.Tensor) -> torch.Tensor:
        target_dtype = self.face_encoder[0].weight.dtype
        return self.face_encoder(face_emb.to(dtype=target_dtype))

    def _build_gate_features(
        self,
        residual_latent: torch.Tensor,
        face_latent: torch.Tensor,
    ) -> torch.Tensor:
        gate_parts = [
            residual_latent,
            face_latent,
            torch.abs(residual_latent - face_latent),
            residual_latent * face_latent,
        ]
        if self.use_cosine_feature:
            gate_parts.append(
                F.cosine_similarity(
                    residual_latent.float(),
                    face_latent.float(),
                    dim=-1,
                )
                .to(dtype=residual_latent.dtype)
                .unsqueeze(-1)
            )
        return torch.cat(gate_parts, dim=-1)

    def compute_gate_logits_from_latents(
        self,
        residual_latent: torch.Tensor,
        face_latent: torch.Tensor,
    ) -> torch.Tensor:
        gate_features = self._build_gate_features(
            residual_latent,
            face_latent,
        )
        return self.face_gate(gate_features).squeeze(-1)

    def compute_pairwise_gate_logits(
        self,
        residual_latent: torch.Tensor,
        face_latent: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = residual_latent.shape[0]
        residual_pairs = residual_latent.unsqueeze(1).expand(
            batch_size,
            batch_size,
            -1,
        )
        face_pairs = face_latent.unsqueeze(0).expand(
            batch_size,
            batch_size,
            -1,
        )
        return self.compute_gate_logits_from_latents(
            residual_pairs,
            face_pairs,
        )

    def compute_gate_from_latents(
        self,
        residual_latent: torch.Tensor,
        face_latent: torch.Tensor,
        has_face: torch.Tensor | list[bool] | None = None,
    ) -> torch.Tensor:
        sample_gate = torch.sigmoid(
            self.compute_gate_logits_from_latents(
                residual_latent,
                face_latent,
            )
        )
        if has_face is not None:
            has_face_tensor = torch.as_tensor(
                has_face,
                dtype=torch.bool,
                device=sample_gate.device,
            )
            fallback = torch.full_like(sample_gate, self.missing_face_gate)
            sample_gate = torch.where(has_face_tensor, sample_gate, fallback)
        return sample_gate


class VisionAnchoredEvidenceRouter(nn.Module):
    """Three-route evidence router; visual anchor by default, with trained audio/text alternatives."""

    def __init__(
        self,
        audio_dim: int,
        hidden_size: int,
        bottleneck_dim: int = 256,
        gate_init: float = 0.02,
        missing_face_gate: float = 0.0,
        face_dim: int | None = None,
        use_cosine_feature: bool = True,
        anchor_modality: str | None = None,
        contrast_modality: str | None = None,
    ):
        super().__init__()
        from common.modality_control import training_modalities, modality
        selected_anchor, selected_contrast = training_modalities() if anchor_modality is None else (anchor_modality, contrast_modality or anchor_modality)
        self.anchor_modality = modality(selected_anchor, "anchor_modality")
        self.contrast_modality = modality(contrast_modality or selected_contrast, "contrast_modality")
        self.audio_dim = int(audio_dim)
        self.hidden_size = int(hidden_size)
        self.bottleneck_dim = int(bottleneck_dim)
        self.missing_face_gate = float(missing_face_gate)
        self.face_dim = int(face_dim or hidden_size)
        self.use_cosine_feature = bool(use_cosine_feature)

        self.audio_encoder = nn.Sequential(
            nn.Linear(self.audio_dim, self.bottleneck_dim),
            nn.GELU(),
        )
        self.description_encoder = nn.Sequential(
            nn.Linear(self.hidden_size, self.bottleneck_dim),
            nn.GELU(),
        )
        self.face_encoder = nn.Sequential(
            nn.Linear(self.face_dim, self.bottleneck_dim),
            nn.GELU(),
        )
        self.novelty_norm = nn.LayerNorm(self.bottleneck_dim)

        gate_input_dim = self.bottleneck_dim * 4
        if self.use_cosine_feature:
            gate_input_dim += 1
        self.evidence_router = nn.Sequential(
            nn.Linear(gate_input_dim, self.bottleneck_dim),
            nn.GELU(),
            nn.Linear(self.bottleneck_dim, 1),
        )
        nn.init.zeros_(self.evidence_router[-1].weight)
        init = torch.tensor(float(gate_init)).clamp(1e-4, 1.0 - 1e-4)
        gate_bias = torch.log(init / (1.0 - init))
        nn.init.constant_(self.evidence_router[-1].bias, float(gate_bias))

        self.visual_to_delta = nn.Linear(self.bottleneck_dim, self.hidden_size)
        self.text_to_delta = nn.Linear(self.bottleneck_dim, self.hidden_size)
        self.audio_to_delta = nn.Linear(self.bottleneck_dim, self.hidden_size)
        for layer in (
            self.visual_to_delta,
            self.text_to_delta,
            self.audio_to_delta,
        ):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def encode_face(self, face_emb: torch.Tensor) -> torch.Tensor:
        target_dtype = self.face_encoder[0].weight.dtype
        return self.face_encoder(face_emb.to(dtype=target_dtype))

    def _build_gate_features(
        self,
        anchor_latent: torch.Tensor,
        evidence_latent: torch.Tensor,
    ) -> torch.Tensor:
        gate_parts = [
            anchor_latent,
            evidence_latent,
            torch.abs(anchor_latent - evidence_latent),
            anchor_latent * evidence_latent,
        ]
        if self.use_cosine_feature:
            gate_parts.append(
                F.cosine_similarity(
                    anchor_latent.float(),
                    evidence_latent.float(),
                    dim=-1,
                )
                .to(dtype=anchor_latent.dtype)
                .unsqueeze(-1)
            )
        return torch.cat(gate_parts, dim=-1)

    def compute_route_logits(
        self,
        anchor_latent: torch.Tensor,
        visual_latent: torch.Tensor,
        text_latent: torch.Tensor,
        audio_novelty_latent: torch.Tensor,
    ) -> torch.Tensor:
        evidences = torch.stack(
            [visual_latent, text_latent, audio_novelty_latent],
            dim=1,
        )
        anchor = anchor_latent.unsqueeze(1).expand_as(evidences)
        gate_features = self._build_gate_features(anchor, evidences)
        return self.evidence_router(gate_features).squeeze(-1)

    def compute_pairwise_gate_logits(
        self,
        audio_novelty_latent: torch.Tensor,
        face_latent: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = audio_novelty_latent.shape[0]
        audio_pairs = audio_novelty_latent.unsqueeze(1).expand(
            batch_size,
            batch_size,
            -1,
        )
        face_pairs = face_latent.unsqueeze(0).expand(
            batch_size,
            batch_size,
            -1,
        )
        gate_features = self._build_gate_features(face_pairs, audio_pairs)
        return self.evidence_router(gate_features).squeeze(-1)

    def compute_gate_from_latents(
        self,
        audio_novelty_latent: torch.Tensor,
        face_latent: torch.Tensor,
        has_face: torch.Tensor | list[bool] | None = None,
    ) -> torch.Tensor:
        gate_logits = self.compute_pairwise_gate_logits(
            audio_novelty_latent,
            face_latent,
        ).diagonal()
        sample_gate = torch.sigmoid(gate_logits)
        if has_face is not None:
            has_face_tensor = torch.as_tensor(
                has_face,
                dtype=torch.bool,
                device=sample_gate.device,
            )
            fallback = torch.full_like(sample_gate, self.missing_face_gate)
            sample_gate = torch.where(has_face_tensor, sample_gate, fallback)
        return sample_gate

    def forward(
        self,
        audio_emb: torch.Tensor,
        description_emb: torch.Tensor,
        face_emb: torch.Tensor,
        has_face: torch.Tensor | list[bool] | None = None,
        detach_gate: bool = False,
        text_emb: torch.Tensor | None = None,
        has_audio: torch.Tensor | list[bool] | None = None,
        has_text: torch.Tensor | list[bool] | None = None,
    ) -> dict[str, torch.Tensor]:
        target_dtype = self.audio_encoder[0].weight.dtype
        audio_latent = self.audio_encoder(audio_emb.to(dtype=target_dtype))
        text_latent = self.description_encoder(
            description_emb.to(dtype=target_dtype)
        )
        face_latent = self.encode_face(face_emb.to(dtype=target_dtype))
        audio_novelty_latent = self.novelty_norm(audio_latent - text_latent)

        anchor = face_latent
        anchor_available = has_face
        if self.anchor_modality == "audio":
            anchor, anchor_available = audio_latent, has_audio
        elif self.anchor_modality == "text":
            if text_emb is None:
                raise ValueError("Text anchor requires current-utterance embeddings")
            anchor = self.description_encoder(text_emb.to(device=audio_latent.device, dtype=target_dtype))
            anchor_available = has_text if has_text is not None else torch.ones(anchor.shape[0], device=anchor.device, dtype=torch.bool)
        route_logits = self.compute_route_logits(
            anchor,
            face_latent,
            text_latent,
            audio_novelty_latent,
        )
        route_gates = torch.sigmoid(route_logits)
        if anchor_available is not None:
            has_face_tensor = torch.as_tensor(
                anchor_available,
                dtype=torch.bool,
                device=route_gates.device,
            )
            fallback = torch.full_like(route_gates, self.missing_face_gate)
            route_gates = torch.where(
                has_face_tensor.unsqueeze(-1),
                route_gates,
                fallback,
            )
        applied_gates = route_gates.detach() if detach_gate else route_gates

        visual_delta = self.visual_to_delta(face_latent)
        text_delta = self.text_to_delta(text_latent)
        audio_delta = self.audio_to_delta(audio_novelty_latent)
        routed = {
            "visual_delta": visual_delta * applied_gates[:, 0:1],
            "text_delta": text_delta * applied_gates[:, 1:2],
            "audio_delta": audio_delta * applied_gates[:, 2:3],
            "route_logits": route_logits,
            "route_gates": route_gates,
            "visual_gate": route_gates[:, 0],
            "text_gate": route_gates[:, 1],
            "audio_gate": route_gates[:, 2],
            "audio_latent": audio_latent,
            "covered_latent": text_latent,
            "audio_novelty_latent": audio_novelty_latent,
            "face_latent": face_latent,
            "anchor_latent": anchor,
        }
        return routed



def find_bounded_content_spans(
    input_ids: torch.Tensor,
    start_marker_ids: list[int],
    end_marker_ids: list[int],
) -> list[tuple[int, int]]:
    if not start_marker_ids or not end_marker_ids:
        raise ValueError("start and end marker ids must not be empty")
    spans = []
    for row in input_ids.tolist():
        start = None
        for index in range(len(row) - len(start_marker_ids) + 1):
            if row[index:index + len(start_marker_ids)] == start_marker_ids:
                start = index + len(start_marker_ids)
                break
        if start is None:
            raise RuntimeError(
                "Could not locate the vocal-tone marker in the prompt"
            )
        end = None
        for index in range(start, len(row) - len(end_marker_ids) + 1):
            if row[index:index + len(end_marker_ids)] == end_marker_ids:
                end = index
                break
        if end is None or end <= start:
            raise RuntimeError(
                "Could not locate a non-empty vocal-tone description span"
            )
        spans.append((start, end))
    return spans


def find_optional_bounded_content_spans(
    input_ids: torch.Tensor,
    start_marker_ids: list[int],
    end_marker_ids: list[int],
) -> list[tuple[int, int] | None]:
    if not start_marker_ids or not end_marker_ids:
        raise ValueError("start and end marker ids must not be empty")
    spans = []
    for row in input_ids.tolist():
        start = None
        for index in range(len(row) - len(start_marker_ids) + 1):
            if row[index:index + len(start_marker_ids)] == start_marker_ids:
                start = index + len(start_marker_ids)
                break
        if start is None:
            spans.append(None)
            continue
        end = None
        for index in range(start, len(row) - len(end_marker_ids) + 1):
            if row[index:index + len(end_marker_ids)] == end_marker_ids:
                end = index
                break
        spans.append((start, end) if end is not None and end > start else None)
    return spans


def add_residual_to_spans(
    text_embeds: torch.Tensor,
    residual_delta: torch.Tensor,
    spans: list[tuple[int, int]],
    has_audio: torch.Tensor | list[bool] | None = None,
) -> torch.Tensor:
    if len(spans) != text_embeds.shape[0]:
        raise ValueError("spans must contain one vocal-tone span per sample")
    if has_audio is None:
        has_audio_tensor = torch.ones(
            text_embeds.shape[0],
            dtype=torch.bool,
            device=text_embeds.device,
        )
    elif isinstance(has_audio, torch.Tensor):
        has_audio_tensor = has_audio.to(text_embeds.device).bool()
    else:
        has_audio_tensor = torch.tensor(
            has_audio,
            dtype=torch.bool,
            device=text_embeds.device,
        )
    residual_delta = residual_delta.to(
        device=text_embeds.device,
        dtype=text_embeds.dtype,
    )
    fused = text_embeds.clone()
    for row_index, (start, end) in enumerate(spans):
        if has_audio_tensor[row_index]:
            fused[row_index, start:end] = (
                fused[row_index, start:end] + residual_delta[row_index]
            )
    return fused


def add_evidence_to_spans(
    text_embeds: torch.Tensor,
    evidence_deltas: dict[str, torch.Tensor],
    spans_by_evidence: dict[str, list[tuple[int, int] | None]],
    *,
    has_audio: torch.Tensor | list[bool] | None = None,
    has_face: torch.Tensor | list[bool] | None = None,
    audio_requires_face: bool = True,
    text_requires_audio: bool = False,
    diagnostic_rows: list[dict] | None = None,
    diagnostic_prefix: str = 'Diag_Normal',
    diagnostic_gates: torch.Tensor | None = None,
    diagnostic_attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    batch_size = text_embeds.shape[0]
    fused = text_embeds.clone()
    if has_audio is None:
        has_audio_tensor = torch.ones(
            batch_size,
            dtype=torch.bool,
            device=text_embeds.device,
        )
    elif isinstance(has_audio, torch.Tensor):
        has_audio_tensor = has_audio.to(text_embeds.device).bool()
    else:
        has_audio_tensor = torch.tensor(
            has_audio,
            dtype=torch.bool,
            device=text_embeds.device,
        )
    if has_face is None:
        has_face_tensor = torch.ones(
            batch_size,
            dtype=torch.bool,
            device=text_embeds.device,
        )
    elif isinstance(has_face, torch.Tensor):
        has_face_tensor = has_face.to(text_embeds.device).bool()
    else:
        has_face_tensor = torch.tensor(
            has_face,
            dtype=torch.bool,
            device=text_embeds.device,
        )

    validity = {
        "visual": has_face_tensor,
        "text": has_audio_tensor if text_requires_audio else torch.ones_like(has_audio_tensor),
        "audio": has_audio_tensor & has_face_tensor if audio_requires_face else has_audio_tensor,
    }
    collector = None
    if diagnostic_rows is not None:
        from common.vaer_diagnostics import InjectionDiagnostics
        collector = InjectionDiagnostics(text_embeds, diagnostic_rows, evidence_deltas,
            spans_by_evidence, validity, prefix=diagnostic_prefix, gates=diagnostic_gates,
            attention_mask=diagnostic_attention_mask)
    for evidence_name, delta in evidence_deltas.items():
        spans = spans_by_evidence.get(evidence_name)
        if spans is None:
            continue
        if len(spans) != batch_size:
            raise ValueError(
                f"{evidence_name} spans must contain one item per sample"
            )
        delta = delta.to(device=text_embeds.device, dtype=text_embeds.dtype)
        valid = validity.get(evidence_name, torch.ones_like(has_audio_tensor))
        for row_index, span in enumerate(spans):
            if span is None or not bool(valid[row_index]):
                continue
            start, end = span
            before = fused[row_index, start:end].detach().clone() if collector is not None else None
            fused[row_index, start:end] = (
                fused[row_index, start:end] + delta[row_index]
            )
            if collector is not None:
                collector.record_step(evidence_name, row_index, span, before, fused[row_index,start:end])
    if collector is not None:
        collector.finish(fused)
    return fused


def load_audio_embedding_table(path: str | Path) -> tuple[dict[str, torch.Tensor], int, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "embeddings" in payload:
        embeddings = payload["embeddings"]
        metadata = {k: v for k, v in payload.items() if k != "embeddings"}
    elif isinstance(payload, dict):
        embeddings = payload
        metadata = {}
    else:
        raise ValueError(f"Unsupported audio embedding payload in {path}")

    normalized = {}
    audio_dim = None
    for key, value in embeddings.items():
        tensor = value.detach().cpu().float() if isinstance(value, torch.Tensor) else torch.tensor(value).float()
        tensor = tensor.flatten()
        normalized[str(key)] = tensor
        if audio_dim is None:
            audio_dim = int(tensor.numel())
        elif int(tensor.numel()) != audio_dim:
            raise ValueError(
                f"Inconsistent audio embedding dim for {key}: {tensor.numel()} != {audio_dim}"
            )

    if audio_dim is None:
        audio_dim = int(metadata.get("audio_dim", 0))
    if audio_dim <= 0:
        raise ValueError(f"No audio embeddings found in {path}")
    metadata.setdefault("audio_dim", audio_dim)
    return normalized, audio_dim, metadata


def prepend_audio_prefix(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor | None,
    audio_emb: torch.Tensor,
    has_audio: torch.Tensor | list[bool] | None,
) -> tuple[dict[str, torch.Tensor], int]:
    if not hasattr(model, "audio_projector"):
        raise RuntimeError("model is missing audio_projector")

    text_embeds = model.get_input_embeddings()(input_ids)
    projector_device = next(model.audio_projector.parameters()).device
    audio_emb = audio_emb.to(device=projector_device, dtype=torch.float32)
    prefix_embeds = model.audio_projector(audio_emb)
    prefix_embeds = prefix_embeds.to(device=text_embeds.device, dtype=text_embeds.dtype)

    batch_size, prefix_len = prefix_embeds.shape[:2]
    if has_audio is None:
        has_audio_tensor = torch.ones(batch_size, dtype=torch.bool, device=attention_mask.device)
    elif isinstance(has_audio, torch.Tensor):
        has_audio_tensor = has_audio.to(device=attention_mask.device).bool()
    else:
        has_audio_tensor = torch.tensor(has_audio, dtype=torch.bool, device=attention_mask.device)

    prefix_mask = has_audio_tensor[:, None].expand(batch_size, prefix_len)
    prefix_mask = prefix_mask.to(dtype=attention_mask.dtype, device=attention_mask.device)
    prefixed_inputs = {
        "inputs_embeds": torch.cat([prefix_embeds, text_embeds], dim=1),
        "attention_mask": torch.cat([prefix_mask, attention_mask], dim=1),
    }
    if labels is not None:
        prefix_labels = torch.full(
            (batch_size, prefix_len),
            -100,
            dtype=labels.dtype,
            device=labels.device,
        )
        prefixed_inputs["labels"] = torch.cat([prefix_labels, labels], dim=1)
    return prefixed_inputs, prefix_len


def supervised_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    if features.shape[0] < 2:
        return features.new_tensor(0.0)

    features = F.normalize(features.float(), p=2, dim=-1)
    labels = labels.view(-1, 1)
    same_label = torch.eq(labels, labels.T).to(features.device)
    logits = torch.matmul(features, features.T) / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()

    self_mask = torch.eye(features.shape[0], dtype=torch.bool, device=features.device)
    positive_mask = same_label & ~self_mask
    valid_anchors = positive_mask.any(dim=1)
    if not valid_anchors.any():
        return features.new_tensor(0.0)

    exp_logits = torch.exp(logits).masked_fill(self_mask, 0.0)
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / positive_mask.sum(dim=1).clamp_min(1)
    return -mean_log_prob_pos[valid_anchors].mean()
