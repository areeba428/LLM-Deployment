"""MLflow pyfunc model: Qwen2.5-1.5B-Instruct (+ optional LoRA adapter), int8 on CPU.

Logged with MLflow "models from code" (python_model = this file), so nothing is pickled.
What is stored in MLflow: this code + the small LoRA adapter + the base model ID.
The base model weights are NOT stored; they come from the shared Hugging Face cache (HF_HOME),
so they are downloaded once and shared by every container.

Load sequence (memory-aware for a ~5 GB container limit):
  1. base model in bf16 (~3.1 GB)
  2. + LoRA adapter, merged in memory (merge_and_unload); no merged copy on disk
     -> if the model has no adapter artifact, the base model is used (fallback)
  3. QUANTIZATION=int8 (default): each decoder layer is cast to fp32 and dynamically
     quantized to int8 (per-channel, except down_proj, see KEEP_FP32) one layer at a time;
     measured ~3.8 GB resident, ~16 s per answer on an i7-8th gen.
     QUANTIZATION=bf16 keeps bf16 (slower on CPUs without native bf16), fp32 = ~6 GB.

Input (pandas DataFrame, one row per request): columns system_prompt, user_prompt
Params: max_new_tokens (int, default 256)
Output: list of answer strings
"""

from __future__ import annotations

import logging
import os
import threading
import time

import mlflow
import pandas as pd
from mlflow.pyfunc import PythonModel

log = logging.getLogger("qwen_pyfunc")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

DEFAULT_BASE = "Qwen/Qwen2.5-1.5B-Instruct"


# Linear layers that stay fp32. Dynamic int8 also quantizes ACTIVATIONS at runtime, and Qwen2.5's
# MLP down_proj input carries a few huge outlier activations: quantizing it (or everything, per-tensor or
# per-channel) produced gibberish. Measured on real RAG prompts (i7-8th gen, 450-510 prompt tokens):
#   int8 all layers          -> nonsense output
#   int8 except down_proj    -> correct answers, ~16 s per answer, ~3.8 GB RAM   <- used
#   bf16 (no quantization)   -> correct answers, ~58 s per answer
KEEP_FP32 = {"down_proj"}


def merge_lora_into_layer(layer) -> None:
    """Merge every LoRA wrapper inside one decoder layer into its base Linear and unwrap it (in place)."""
    from peft.tuners.lora import LoraLayer

    for name, mod in list(layer.named_modules()):
        if isinstance(mod, LoraLayer):
            mod.merge()
            parent_name, _, attr = name.rpartition(".")
            setattr(layer.get_submodule(parent_name) if parent_name else layer, attr, mod.get_base_layer())


def quantize_int8_layerwise(model, merge_lora: bool = False) -> None:
    """Per-channel dynamic int8 for every decoder Linear except KEEP_FP32, one layer at a time.

    merge_lora=True: the model still contains PEFT LoRA wrappers; each layer's adapter is merged in fp32
    right before that layer is quantized. Merging the whole model up front in bf16 peaked at 5.9 GB and
    loses precision; layer-by-layer fp32 merging keeps the peak about the same as the base model.
    """
    import ctypes
    import gc

    import torch
    from torch.ao.quantization import per_channel_dynamic_qconfig, quantize_dynamic

    def release() -> None:
        # The temporary fp32 copy of each layer sits in a reference cycle: without an explicit
        # gc.collect() they pile up (measured: 6.7 GB after 28 layers vs 1.5 GB with it).
        # malloc_trim hands the freed heap back to the OS so the container's RSS really drops.
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass

    for layer in model.model.layers:
        layer.float()
        if merge_lora:
            merge_lora_into_layer(layer)
        targets = {name: per_channel_dynamic_qconfig for name, mod in layer.named_modules()
                   if isinstance(mod, torch.nn.Linear) and name.split(".")[-1] not in KEEP_FP32}
        quantize_dynamic(layer, targets, dtype=torch.qint8, inplace=True)
        release()
    # Embedding / final norm / lm_head stay fp32. lm_head is tied to the embedding (no extra memory).
    model.model.embed_tokens.float()
    model.model.norm.float()
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.float()
    model.lm_head.float()
    model.config.dtype = torch.float32
    release()


class QwenRagModel(PythonModel):
    def load_context(self, context):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.time()
        cfg = context.model_config or {}
        base_id = os.getenv("BASE_MODEL_ID") or cfg.get("base_model_id", DEFAULT_BASE)
        quant = os.getenv("QUANTIZATION", cfg.get("quantization", "int8")).lower()
        torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS", os.cpu_count() or 4)))

        self.tokenizer = AutoTokenizer.from_pretrained(base_id)
        model = AutoModelForCausalLM.from_pretrained(
            base_id, dtype=torch.float32 if quant == "fp32" else torch.bfloat16, low_cpu_mem_usage=True)

        adapter_dir = (context.artifacts or {}).get("adapter")
        has_adapter = bool(adapter_dir) and os.path.exists(os.path.join(adapter_dir, "adapter_config.json"))
        if has_adapter:
            from peft import PeftModel
            peft_model = PeftModel.from_pretrained(model, adapter_dir)
            if quant == "int8":
                model = peft_model.base_model.model          # still has LoRA wrappers; merged per layer below
            else:
                model = peft_model.merge_and_unload()        # merged in memory, never written to disk
            self.variant = "lora"
        else:
            log.warning("No LoRA adapter in this model version: serving the BASE model (fallback).")
            self.variant = "base"

        if quant == "int8":
            quantize_int8_layerwise(model, merge_lora=has_adapter)
        model.eval()
        self.model, self.quant, self.base_id = model, quant, base_id
        self._lock = threading.Lock()  # one generation at a time (CPU-bound; avoids RAM spikes)
        log.info("Loaded %s (%s, %s) in %.0fs", base_id, self.variant, quant, time.time() - t0)

    def _generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int) -> str:
        import torch

        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer(text, return_tensors="pt")
        with self._lock, torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      repetition_penalty=1.05, pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def predict(self, context, model_input: pd.DataFrame, params: dict | None = None) -> list[str]:
        max_new = int((params or {}).get("max_new_tokens", 256))
        if isinstance(model_input, dict):
            model_input = pd.DataFrame([model_input])
        return [self._generate(str(r["system_prompt"]), str(r["user_prompt"]), max_new)
                for _, r in model_input.iterrows()]


mlflow.models.set_model(QwenRagModel())
