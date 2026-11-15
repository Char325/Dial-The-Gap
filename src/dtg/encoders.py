"""Frozen pre-trained encoders (CLIP image/text, CLAP audio/text) loaded from Hugging Face.

Every encoder works in two steps, so the slow CPU part can run in data-loader workers:
    inputs = enc.prepare(modality, items)   # CPU: images -> pixels, audio -> mel features, text -> tokens
    feats  = enc.embed(modality, inputs)    # GPU: model forward pass -> (batch, dim) numpy array
Features are returned raw (not normalized); normalize later when comparing.

To add an encoder (e.g. SigLIP, Microsoft CLAP), add a class with the same methods and
register it in MODELS.
"""
import numpy as np
import torch

AUDIO_SR = 48000          # CLAP was trained on 48 kHz audio
AUDIO_SECONDS = 10        # CLAP's input window; we crop to it ourselves so nothing is cropped at random

MODELS = {
    # name:        (family, Hugging Face model id)
    "clip_b32":   ("clip", "openai/clip-vit-base-patch32"),
    "clip_l14":   ("clip", "openai/clip-vit-large-patch14"),
    "laion_clap": ("clap", "laion/clap-htsat-unfused"),
}


def _tensor(out):
    """get_*_features returns a tensor in transformers 4.x and an output object in 5.x."""
    if isinstance(out, torch.Tensor):
        return out
    for key in ("image_embeds", "text_embeds", "audio_embeds", "pooler_output"):
        val = getattr(out, key, None)
        if val is not None:
            return val
    return out[0]


class _Base:
    modalities = ()

    def __init__(self, model, processor, device):
        self.model = model.to(device).eval()
        self.processor = processor
        self.device = device

    @torch.no_grad()
    def embed(self, modality, inputs):
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.startswith("cuda")):
            out = self._forward(modality, inputs)
        return _tensor(out).float().cpu().numpy()


class CLIPEncoder(_Base):
    modalities = ("image", "text")

    def prepare(self, modality, items):
        if modality == "image":           # items: list of PIL images
            return dict(self.processor.image_processor(images=items, return_tensors="pt"))
        if modality == "text":            # items: list of strings; CLIP reads at most 77 tokens
            return dict(self.processor.tokenizer(items, padding=True, truncation=True,
                                                 max_length=77, return_tensors="pt"))
        raise ValueError(modality)

    def _forward(self, modality, inputs):
        if modality == "image":
            return self.model.get_image_features(pixel_values=inputs["pixel_values"])
        return self.model.get_text_features(input_ids=inputs["input_ids"],
                                            attention_mask=inputs["attention_mask"])


class CLAPEncoder(_Base):
    modalities = ("audio", "text")

    def prepare(self, modality, items):
        if modality == "audio":           # items: list of 1-D float32 arrays at 48 kHz, <= 10 s
            return dict(self.processor.feature_extractor(items, sampling_rate=AUDIO_SR,
                                                         return_tensors="pt"))
        if modality == "text":
            return dict(self.processor.tokenizer(items, padding=True, truncation=True,
                                                 max_length=77, return_tensors="pt"))
        raise ValueError(modality)

    def _forward(self, modality, inputs):
        if modality == "audio":
            return self.model.get_audio_features(**inputs)      # input_features (+ is_longer)
        return self.model.get_text_features(input_ids=inputs["input_ids"],
                                            attention_mask=inputs["attention_mask"])


def load_encoder(name, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if name not in MODELS:
        raise KeyError(f"Unknown encoder {name!r}. Known: {sorted(MODELS)}")
    family, model_id = MODELS[name]
    if family == "clip":
        from transformers import CLIPModel, CLIPProcessor
        return CLIPEncoder(CLIPModel.from_pretrained(model_id), CLIPProcessor.from_pretrained(model_id), device)
    from transformers import ClapModel, ClapProcessor
    return CLAPEncoder(ClapModel.from_pretrained(model_id), ClapProcessor.from_pretrained(model_id), device)


def fit_audio(wav, sr):
    """Mono float32 at 48 kHz, cropped to the first 10 s (shorter clips are padded by CLAP itself)."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim == 2:                      # (samples, channels) -> mono
        wav = wav.mean(axis=1)
    if sr != AUDIO_SR:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=AUDIO_SR)
    return wav[: AUDIO_SR * AUDIO_SECONDS].astype(np.float32)

