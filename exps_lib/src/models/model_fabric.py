import os
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)


class LoRAModelFabric:
    @staticmethod
    def apply_basic_config(base_model, tokenizer):
        if tokenizer.eos_token is None:
            tokenizer.add_special_tokens({"eos_token": "<|endoftext|>"})
            base_model.resize_token_embeddings(len(tokenizer))
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        base_model.config.pad_token_id = tokenizer.pad_token_id
        base_model.config.eos_token_id = tokenizer.eos_token_id
        base_model.config.bos_token_id = tokenizer.bos_token_id
        base_model.generation_config.pad_token_id = tokenizer.pad_token_id
        base_model.generation_config.eos_token_id = tokenizer.eos_token_id
        base_model.generation_config.bos_token_id = tokenizer.bos_token_id
 
        return base_model, tokenizer

    @staticmethod
    def get_qwen_7b_instruct(torch_dtype=torch.bfloat16):
        model_name = "Qwen/Qwen2.5-7B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            # pad_token="<|endoftext|>",
        )

        tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map={"": 0},
            trust_remote_code=True,
            attn_implementation="eager",
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    @staticmethod
    def get_falcon_7b_instruct(torch_dtype=torch.bfloat16):
        model_name = "tiiuae/falcon-7b-instruct"
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            # pad_token="<|endoftext|>",
        )

        tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map={"": 0},
            trust_remote_code=True,
            attn_implementation="eager",
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    @staticmethod
    def get_llama3_8b(torch_dtype=torch.bfloat16):
        model_name = "meta-llama/Meta-Llama-3-8B"
        hf_token = os.environ["HF_TOKEN"]

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            token=hf_token,
        )

        tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map={"": 0},
            trust_remote_code=True,
            token=hf_token,
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    @staticmethod
    def get_llama3_8b_instruct(torch_dtype=torch.bfloat16):
        model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
        hf_token = os.environ["HF_TOKEN"]

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            token=hf_token,
        )

        tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map={"": 0},
            trust_remote_code=True,
            token=hf_token,
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    @staticmethod
    def get_llama31_8b_instruct(torch_dtype=torch.bfloat16):
        model_name = "meta-llama/Meta-Llama-3.1-8B-Instruct"
        hf_token = os.environ["HF_TOKEN"]

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            token=hf_token,
        )

        tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map={"": 0},
            trust_remote_code=True,
            token=hf_token,
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    @staticmethod
    def get_llama31_8b(torch_dtype=torch.bfloat16):
        model_name = "meta-llama/Meta-Llama-3.1-8B"
        hf_token = os.environ["HF_TOKEN"]

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            token=hf_token,
        )

        tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map={"": 0},
            trust_remote_code=True,
            token=hf_token,
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    @staticmethod
    def get_llama3_1b_instruct(torch_dtype=torch.bfloat16):
        model_name = "meta-llama/Llama-3.2-1B-Instruct"
        hf_token = os.environ["HF_TOKEN"]

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            token=hf_token,
        )

        tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map={"": 0},
            trust_remote_code=True,
            token=hf_token,
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    @staticmethod
    def get_llama3_1b(torch_dtype=torch.bfloat16):
        model_name = "meta-llama/Llama-3.2-1B"
        hf_token = os.environ["HF_TOKEN"]

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            token=hf_token,
        )

        tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map={"": 0},
            trust_remote_code=True,
            token=hf_token,
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    SUPPORTED_MODELS = {
        "qwen2.5-7b-instruct": "get_qwen_7b_instruct",
        "qwen/qwen2.5-7b-instruct": "get_qwen_7b_instruct",
        "tiiuae/falcon-7b-instruct": "get_falcon_7b_instruct",
        "falcon-7b-instruct": "get_falcon_7b_instruct",
        "meta-llama/meta-llama-3-8b-instruct": "get_llama3_8b_instruct",
        "meta-llama-3-8b-instruct": "get_llama3_8b_instruct",
        "meta-llama/meta-llama-3-8b": "get_llama3_8b",
        "meta-llama-3-8b": "get_llama3_8b",
        "meta-llama/meta-llama-3.1-8b-instruct": "get_llama31_8b_instruct",
        "meta-llama-3.1-8b-instruct": "get_llama31_8b_instruct",
        "meta-llama/meta-llama-3.1-8b": "get_llama31_8b",
        "meta-llama-3.1-8b": "get_llama31_8b",
        "meta-llama/meta-llama-3.2-1b-instruct": "get_llama3_1b_instruct",
        "llama-3.2-1b-instruct": "get_llama3_1b_instruct",
        "meta-llama/meta-llama-3.2-1b": "get_llama3_1b",
        "llama-3.2-1b": "get_llama3_1b",
    }

    @classmethod
    def get_model(cls, model_name):
        if model_name is None:
            raise ValueError("model_name must be provided.")

        normalized = model_name.strip().lower()
        method_name = cls.SUPPORTED_MODELS.get(normalized)
        if method_name is None:
            supported = ", ".join(sorted(cls.SUPPORTED_MODELS.keys()))
            raise ValueError(
                f"Unsupported model '{model_name}'. Supported: {supported}"
            )

        model_factory = getattr(cls, method_name)
        return model_factory()
