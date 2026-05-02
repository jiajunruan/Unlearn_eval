import torch
import torch.nn as nn
import copy
from transformers.modeling_outputs import CausalLMOutputWithPast
from accelerate.hooks import remove_hook_from_module

class TrainableDecoder(nn.Module):
    def __init__(self, target_model, device_id=0):
        super().__init__()
        # Dynamically assign to the specified GPU
        self.decoder_device = torch.device(
            f"cuda:{device_id}" if torch.cuda.is_available() else "cpu"
        )
        # norm    = copy.deepcopy(target_model.model.norm)
        # 动态获取最终归一化层 (Final Layer Norm)
        if hasattr(target_model, "model") and hasattr(target_model.model, "norm"):
            # 兼容 Llama, Mistral, Qwen 等架构
            norm = copy.deepcopy(target_model.model.norm)
        elif hasattr(target_model, "gpt_neox") and hasattr(target_model.gpt_neox, "final_layer_norm"):
            # 兼容 GPT-NeoX 架构 (如 EleutherAI 系列)
            norm = copy.deepcopy(target_model.gpt_neox.final_layer_norm)
        else:
            raise ValueError(f"未知的模型架构 {type(target_model)}，无法找到 norm 层！")
        # lm_head = copy.deepcopy(target_model.lm_head)
        # 使用官方 API 动态获取输出映射层，完美兼容 Llama, GPT-NeoX 等所有模型
        lm_head = copy.deepcopy(target_model.get_output_embeddings())
        
        remove_hook_from_module(norm,    recurse=True)
        remove_hook_from_module(lm_head, recurse=True)
        
        self.norm    = norm.float().to(self.decoder_device)
        self.lm_head = lm_head.float().to(self.decoder_device)

    def forward(self, hidden):
        hidden = hidden.to(self.decoder_device).float()
        return self.lm_head(self.norm(hidden)) 

    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False

def get_hidden_state_at_layer(model, input_ids, layer_idx):
    with torch.no_grad():
        # Handle different model architectures
        if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
            # LLaMA, Mistral, Qwen, etc.
            embed_tokens = model.model.embed_tokens
            layers = model.model.layers
        elif hasattr(model, "gpt_neox"):
            # GPT-NeoX architecture
            embed_tokens = model.gpt_neox.embed_in
            layers = model.gpt_neox.layers
        else:
            raise ValueError(f"Unknown model architecture: {type(model)}. Cannot find embed_tokens or gpt_neox!")
        
        embed_device = next(embed_tokens.parameters()).device
        hidden = embed_tokens(input_ids.to(embed_device))

        for i, layer in enumerate(layers):
            if i > layer_idx:
                break
            layer_device = next(layer.parameters()).device
            hidden = hidden.to(layer_device)
            position_ids = torch.arange(
                hidden.shape[1], device=layer_device
            ).unsqueeze(0)
            hidden = layer(
                hidden, position_ids=position_ids, use_cache=False
            )[0]
    return hidden.float()

class HybridWithTrainedDecoder(nn.Module):
    def __init__(self, backbone_model, decoder: TrainableDecoder, split_layer):
        super().__init__()
        self.backbone    = backbone_model
        self.decoder     = decoder
        self.split_layer = split_layer
        self.config      = backbone_model.config
        self.device      = next(backbone_model.parameters()).device

    def forward(self, input_ids, **kwargs):
        hidden = get_hidden_state_at_layer(
            self.backbone, input_ids, self.split_layer
        )
        return CausalLMOutputWithPast(logits=self.decoder(hidden))

    def generate(self, input_ids, max_new_tokens=32, do_sample=False, pad_token_id=None, **kwargs):
        generated = input_ids.clone()
        for _ in range(max_new_tokens):
            out        = self.forward(generated)
            next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated  = torch.cat([generated, next_token], dim=1)
            if pad_token_id is not None and next_token.item() == pad_token_id:
                break
        return generated