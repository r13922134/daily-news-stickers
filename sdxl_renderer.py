"""Streamed float32 CPU SDXL + IP-Adapter renderer."""
import ctypes
import gc
import json
from pathlib import Path
import resource
import struct
import time

from accelerate import init_empty_weights
from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
from diffusers.models.attention_processor import SlicedAttnProcessor
from PIL import Image
from huggingface_hub import hf_hub_download
import torch
from accelerate.utils import set_module_tensor_to_device

from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModelWithProjection

from stickers import NEGATIVE_PROMPT, POSITIVE_TEMPLATE

BASE = "Lykon/dreamshaper-xl-lightning"
LORA = "anyMODE/vintage-posters-sdxl"
ROOT = Path(__file__).parent
REFERENCE = ROOT / "assets" / "style-reference.png"


def reference_embedding():
    config = CLIPVisionConfig.from_pretrained("h94/IP-Adapter", subfolder="sdxl_models/image_encoder", token=False)
    with init_empty_weights():
        encoder = CLIPVisionModelWithProjection(config)
    weights = hf_hub_download("h94/IP-Adapter", "sdxl_models/image_encoder/model.safetensors", token=False)
    encoder = stream_float32_model(encoder, weights)
    processor = CLIPImageProcessor(size=config.image_size, crop_size=config.image_size)
    with Image.open(REFERENCE) as original, torch.inference_mode():
        values = processor(images=original.convert("RGB"), return_tensors="pt").pixel_values
        embedding = encoder(values).image_embeds.detach().clone()
    del encoder, values
    release()
    return torch.cat((torch.zeros_like(embedding), embedding)).unsqueeze(1)


def release():
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)


def stream_float32_model(model, filename):
    """Convert one safetensors tensor at a time, avoiding resident fp16 mmap pages."""
    dtypes = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32,
              "I64": torch.int64, "I32": torch.int32, "BOOL": torch.bool}
    with open(filename, "rb") as source:
        length = struct.unpack("<Q", source.read(8))[0]
        if length > 64 * 1024 * 1024:
            raise ValueError("Oversized safetensors header")
        header = json.loads(source.read(length))
        offset = 8 + length
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            start, end = entry["data_offsets"]
            source.seek(offset + start)
            value = torch.frombuffer(bytearray(source.read(end - start)), dtype=dtypes[entry["dtype"]]).reshape(entry["shape"])
            if value.is_floating_point():
                value = value.float()
            set_module_tensor_to_device(model, name, "cpu", value=value)
            del value
    if any(p.device.type == "meta" for p in model.parameters()):
        raise ValueError("Incomplete model weights")
    return model.eval()


def install_ip_adapter(pipe, subfolder, weight_name, scale):
    pipe.disable_attention_slicing()
    pipe.load_ip_adapter("h94/IP-Adapter", subfolder=subfolder, weight_name=weight_name,
                         image_encoder_folder=None, token=False)
    pipe.set_ip_adapter_scale(scale)
    processors = pipe.unet.attn_processors
    for name in processors:
        if ".attn1." in name:
            processors[name] = SlicedAttnProcessor(slice_size=1)
    if not any(hasattr(processor, "to_k_ip") for processor in processors.values()):
        raise RuntimeError("IP-Adapter cross-attention processors were not installed")
    pipe.unet.set_attn_processor(processors)


def load_sdxl_renderer(subjects, ip_adapter_embeds):
    prompt_template, negative_prompt = POSITIVE_TEMPLATE, NEGATIVE_PROMPT
    lora_scale, trigger, ip_adapter_scale = .8, "vntgpstr", .55
    started = time.perf_counter()
    config = UNet2DConditionModel.load_config(BASE, subfolder="unet", token=False)
    with init_empty_weights():
        placeholder = UNet2DConditionModel.from_config(config)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        BASE, variant="fp16", torch_dtype=torch.float32, use_safetensors=True,
        low_cpu_mem_usage=True, token=False, unet=placeholder,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    state, alphas = pipe.lora_state_dict(LORA, weight_name="vintage_poster-000003.safetensors", unet_config=placeholder.config, token=False)
    for prefix in ("text_encoder", "text_encoder_2"):
        subset = {k: v for k, v in state.items() if k.startswith(prefix + ".")}
        if subset:
            pipe.load_lora_into_text_encoder(subset, alphas, getattr(pipe, prefix), prefix=prefix, _pipeline=pipe)
    prompts = {}
    with torch.inference_mode():
        for subject in subjects:
            embeddings = pipe.encode_prompt(
                prompt=(trigger + ", " if trigger else "") + prompt_template.format(subject=subject),
                negative_prompt=negative_prompt, device=torch.device("cpu"), do_classifier_free_guidance=True,
                lora_scale=lora_scale,
            )
            prompts[prompt_template.format(subject=subject)] = embeddings
    pipe.text_encoder = None
    pipe.text_encoder_2 = None
    pipe.unet = None
    del placeholder
    release()
    filename = hf_hub_download(BASE, "unet/diffusion_pytorch_model.fp16.safetensors", token=False)
    with init_empty_weights():
        pipe.unet = UNet2DConditionModel.from_config(config)
    pipe.unet = stream_float32_model(pipe.unet, filename)
    pipe.load_lora_into_unet(state, alphas, pipe.unet, _pipeline=pipe)
    pipe.fuse_lora(components=["unet"], lora_scale=lora_scale)
    pipe.unload_lora_weights()
    del state, alphas, subset
    release()
    pipe.enable_attention_slicing("max")
    pipe.enable_vae_slicing()
    pipe.enable_vae_tiling()
    install_ip_adapter(pipe, "sdxl_models", "ip-adapter_sdxl.safetensors", ip_adapter_scale)
    release()
    print(f"SDXL_LOAD_SECONDS={time.perf_counter() - started:.2f} PEAK_RAM_BYTES={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}", flush=True)
    def render(prompt, negative_prompt, steps, seed, guidance):
        positive, negative, pooled, neg_pooled = prompts[prompt]
        options = {"ip_adapter_image_embeds": [ip_adapter_embeds]}
        with torch.inference_mode():
            return pipe(prompt_embeds=positive, negative_prompt_embeds=negative,
                        pooled_prompt_embeds=pooled, negative_pooled_prompt_embeds=neg_pooled,
                        width=768, height=768, num_inference_steps=steps, guidance_scale=guidance,
                        generator=torch.Generator("cpu").manual_seed(seed), **options).images[0]
    return render
