from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor, LlavaNextForConditionalGeneration


@dataclass
class LlavaNextConfig:
    model_name: str = "llava-hf/llama3-llava-next-8b-hf"
    torch_dtype: str = "auto"
    device_map: str = "auto"


class LlavaNextWrapper:
    def __init__(self, config: LlavaNextConfig):
        self.config = config
        self.processor = AutoProcessor.from_pretrained(config.model_name)
        self.model = LlavaNextForConditionalGeneration.from_pretrained(
            config.model_name,
            torch_dtype=config.torch_dtype,
            device_map=config.device_map,
            low_cpu_mem_usage=True,
        )
        self.model.eval()

    def _build_prompt(self, question: str, has_image: bool) -> str:
        """
        Build LLaVA chat prompt. For image conditions, include one <image> token.
        For no_image condition, use text-only user message.
        """
        if has_image:
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": question},
                    ],
                }
            ]
        else:
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                    ],
                }
            ]

        if hasattr(self.processor, "apply_chat_template"):
            return self.processor.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=False,
            )

        # Conservative fallback for LLaVA-style prompts.
        image_prefix = "<image>\n" if has_image else ""
        return f"USER: {image_prefix}{question}\nASSISTANT:"

    @torch.inference_mode()
    def generate(
        self,
        question: str,
        image: Image.Image | None,
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 0.0,
    ) -> str:
        has_image = image is not None
        prompt = self._build_prompt(question=question, has_image=has_image)

        if has_image:
            inputs = self.processor(images=image, text=prompt, return_tensors="pt")
        else:
            inputs = self.processor(text=prompt, return_tensors="pt")

        inputs = inputs.to(self.model.device)

        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.processor.tokenizer.eos_token_id,
        }
        if do_sample:
            generation_kwargs["temperature"] = temperature

        output_ids = self.model.generate(**inputs, **generation_kwargs)

        input_len = inputs["input_ids"].shape[-1]
        generated_ids = output_ids[0][input_len:]
        text = self.processor.decode(generated_ids, skip_special_tokens=True)
        return text.strip()
