"""
InternVL3: Wrapper for OpenGVLab/InternVL3-1B Vision-Language Model

This module provides a simple wrapper around the InternVL3-1B model from OpenGVLab,
which is a 0.9B parameter multimodal model based on Qwen2.5.

Key Features:
- Native multimodal pre-training
- Supports multiple images in a single input
- Efficient batched inference
- Based on Hugging Face Transformers
- ActionQuery injection for the LEAP-VLA bridge (optional)

Reference:
- Model: https://huggingface.co/OpenGVLab/InternVL3-1B-hf
- Paper: InternVL 3.0 series
"""

from typing import List, Optional, Union, Dict, Tuple
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# Handle different transformers versions
try:
    from transformers import AutoProcessor, AutoModelForImageTextToText
    HAS_IMAGE_TEXT_TO_TEXT = True
except ImportError:
    from transformers import AutoProcessor, AutoModel
    HAS_IMAGE_TEXT_TO_TEXT = False
    print("Warning: AutoModelForImageTextToText not available, using AutoModel")


class InternVL3(nn.Module):
    """
    Wrapper for InternVL3-1B multimodal vision-language model.

    This is a simple wrapper that handles loading and inference with the InternVL3 model.
    For VLA applications, we typically extract features rather than generate text.

    Supports ActionQuery injection for Latent Action Aligner training.
    """

    def __init__(
        self,
        model_name: str = "OpenGVLab/InternVL3-1B-hf",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        load_model: bool = True,
        # ActionQuery parameters for the LEAP-VLA bridge
        num_action_queries: int = 56,
        enable_action_queries: bool = False,
        attn_implementation: Optional[str] = None,
    ):
        """
        Initialize InternVL3 model.

        Args:
            model_name: HuggingFace model identifier
            device: Device to load model on ('cuda' or 'cpu')
            dtype: Data type for model weights (bfloat16 recommended)
            load_model: Whether to load the model immediately
            num_action_queries: Number of ActionQuery tokens (default: 56 = 7 timesteps * 8 dims)
            enable_action_queries: Whether to enable ActionQuery injection
            attn_implementation: Attention implementation ('flash_attention_2', 'sdpa', or None for default)
        """
        super().__init__()

        self.model_name = model_name
        self.device_name = device
        self.dtype = dtype
        self.num_action_queries = num_action_queries
        self.enable_action_queries = enable_action_queries
        self.attn_implementation = attn_implementation

        # Lazy loading - only load when needed
        self.processor = None
        self.model = None

        # ActionQuery embeddings (initialized after model loading to get correct dim)
        self.action_query_embeddings = None
        self._vlm_dim = 896  # InternVL3-1B default, updated after loading

        if load_model:
            self.load()

    def load(self):
        """Load the processor and model from HuggingFace."""
        if self.processor is None:
            print(f"Loading InternVL3 processor from {self.model_name}...")
            self.processor = AutoProcessor.from_pretrained(self.model_name)

        if self.model is None:
            print(f"Loading InternVL3 model from {self.model_name}...")
            extra_kwargs = {}
            if self.attn_implementation is not None:
                extra_kwargs["attn_implementation"] = self.attn_implementation
                print(f"  Using attn_implementation={self.attn_implementation}")
            if HAS_IMAGE_TEXT_TO_TEXT:
                self.model = AutoModelForImageTextToText.from_pretrained(
                    self.model_name,
                    device_map=self.device_name,
                    torch_dtype=self.dtype,
                    **extra_kwargs,
                )
            else:
                # Fallback for older transformers versions
                self.model = AutoModel.from_pretrained(
                    self.model_name,
                    device_map=self.device_name,
                    torch_dtype=self.dtype,
                    trust_remote_code=True,  # InternVL may need this
                    **extra_kwargs,
                )
            self.model.eval()
            print(f"Model loaded on {self.device_name} with dtype {self.dtype}")

            # Verify attention implementation from config
            attn_impl = getattr(
                getattr(self.model.config, 'text_config', self.model.config),
                '_attn_implementation', 'eager'
            )
            print(f"Attention implementation: {attn_impl}")

            # Get VLM hidden dimension from model config
            if hasattr(self.model, 'config'):
                if hasattr(self.model.config, 'text_config'):
                    self._vlm_dim = self.model.config.text_config.hidden_size
                elif hasattr(self.model.config, 'hidden_size'):
                    self._vlm_dim = self.model.config.hidden_size
            print(f"VLM hidden dimension: {self._vlm_dim}")

        # Initialize ActionQuery embeddings if enabled
        if self.enable_action_queries and self.action_query_embeddings is None:
            self._init_action_query_embeddings()

    @property
    def device(self) -> torch.device:
        """Get the device of the model."""
        if self.model is not None:
            return next(self.model.parameters()).device
        return torch.device(self.device_name)

    @property
    def vlm_dim(self) -> int:
        """Get the VLM hidden dimension."""
        return self._vlm_dim

    @property
    def num_vlm_layers(self) -> int:
        """Number of LLM transformer layers (excluding embedding). Returns 24 as
        a safe default if model is not loaded yet."""
        if self.model is None:
            return 24
        cfg = getattr(self.model, "config", None)
        if cfg is None:
            return 24
        text_cfg = getattr(cfg, "text_config", cfg)
        return getattr(text_cfg, "num_hidden_layers", 24)

    def _init_action_query_embeddings(self):
        """
        Initialize learnable ActionQuery embeddings.

        - Uses nn.Embedding for action queries
        - Initialized to zeros
        """
        print(f"Initializing {self.num_action_queries} ActionQuery embeddings with dim {self._vlm_dim}")
        self.action_query_embeddings = nn.Embedding(self.num_action_queries, self._vlm_dim)
        self.action_query_embeddings.weight.data.zero_()  # Initialize to zeros

        # Move to correct device and dtype
        if self.model is not None:
            self.action_query_embeddings = self.action_query_embeddings.to(self.device, dtype=self.dtype)

    def enable_action_query_mode(self, num_action_queries: int = 56):
        """
        Enable ActionQuery mode (can be called after model loading).

        Args:
            num_action_queries: Number of ActionQuery tokens
        """
        self.num_action_queries = num_action_queries
        self.enable_action_queries = True
        if self.model is not None and self.action_query_embeddings is None:
            self._init_action_query_embeddings()

    def _inject_action_queries_into_embeddings(
        self,
        input_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Inject ActionQuery tokens into input embeddings.

        - ActionQuery tokens are inserted at the END of the sequence (before <eos>),
          right after the text portion

        Sequence layout after injection:
            [<bos>] [image_tokens (256)] [text_tokens...] [ActionQuery (56)] [<eos>]

        Args:
            input_embeds: (B, seq_len, hidden_dim) - original input embeddings
            attention_mask: (B, seq_len) - original attention mask

        Returns:
            new_embeds: (B, seq_len + num_aq, hidden_dim)
            new_attention_mask: (B, seq_len + num_aq)
            aq_start_idx: Starting index of ActionQuery tokens in the sequence
        """
        B, seq_len, hidden_dim = input_embeds.shape
        device = input_embeds.device
        dtype = input_embeds.dtype

        # Get ActionQuery embeddings and broadcast over the batch
        aq_embeds = self.action_query_embeddings.weight  # (num_aq, hidden_dim)
        aq_embeds = aq_embeds.unsqueeze(0).expand(B, -1, -1)  # (B, num_aq, hidden_dim)
        aq_embeds = aq_embeds.to(device=device, dtype=dtype)

        # Insert ActionQuery at the END of sequence (before <eos>)
        # Structure: [<bos>] [image patches] [text tokens] [action_queries] [<eos>]
        # We insert before the last token (<eos>)
        aq_insert_idx = seq_len - 1  # Insert before <eos>
        aq_start_idx = aq_insert_idx

        # Split and concatenate
        prefix = input_embeds[:, :aq_insert_idx, :]  # Everything before <eos>
        suffix = input_embeds[:, aq_insert_idx:, :]  # <eos> token

        new_embeds = torch.cat([prefix, aq_embeds, suffix], dim=1)  # (B, seq_len + num_aq, hidden_dim)

        # Update attention mask
        if attention_mask is not None:
            aq_mask = torch.ones(B, self.num_action_queries, device=device, dtype=attention_mask.dtype)
            prefix_mask = attention_mask[:, :aq_insert_idx]
            suffix_mask = attention_mask[:, aq_insert_idx:]
            new_attention_mask = torch.cat([prefix_mask, aq_mask, suffix_mask], dim=1)
        else:
            new_attention_mask = torch.ones(B, seq_len + self.num_action_queries, device=device)

        return new_embeds, new_attention_mask, aq_start_idx

    def extract_all_layers_with_action_queries(
        self,
        images: Union[List[Image.Image], List[str], List[Path]],
        text: str,
    ) -> Tuple[torch.Tensor, Dict[str, any]]:
        """
        Extract hidden states from ALL layers with ActionQuery injection.

        This method injects learnable ActionQuery tokens into the VLM input sequence
        and returns the hidden states from all layers. The Bridge can then extract
        features from known ActionQuery positions.

        - ActionQuery embeddings are inserted after image tokens
        - The model processes the full sequence including ActionQuery
        - Hidden states at ActionQuery positions contain action-relevant features

        Args:
            images: List of images
            text: Text prompt/instruction

        Returns:
            all_hidden_states: (num_layers, B, seq_len+num_aq, hidden_dim)
            info: Dict with:
                - 'aq_start_idx': Starting index of ActionQuery tokens
                - 'aq_end_idx': Ending index (exclusive) of ActionQuery tokens
                - 'num_action_queries': Number of ActionQuery tokens
                - 'original_seq_len': Original sequence length before injection
        """
        if self.model is None or self.processor is None:
            self.load()

        if not self.enable_action_queries or self.action_query_embeddings is None:
            raise ValueError(
                "ActionQuery mode not enabled. Call enable_action_query_mode() first "
                "or set enable_action_queries=True during initialization."
            )

        # Load images if they are paths
        pil_images = []
        for img in images:
            if isinstance(img, (str, Path)):
                pil_images.append(Image.open(img).convert("RGB"))
            else:
                pil_images.append(img)

        # Prepare inputs
        if hasattr(self.processor, 'apply_chat_template'):
            messages = self.prepare_messages(pil_images, text)
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.model.device, dtype=self.dtype)
        else:
            inputs = self._prepare_inputs_old_version(pil_images, text)
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        original_seq_len = inputs["input_ids"].shape[1]

        # Get input embeddings from the model's embedding layer
        # InternVL3 structure: model.language_model.embed_tokens (Qwen2Model has embed_tokens directly)
        if hasattr(self.model, 'language_model') and hasattr(self.model.language_model, 'embed_tokens'):
            embed_tokens = self.model.language_model.embed_tokens
        elif hasattr(self.model, 'get_input_embeddings'):
            embed_tokens = self.model.get_input_embeddings()
        else:
            raise ValueError("Cannot find embedding layer in model")

        # Get text embeddings
        input_embeds = embed_tokens(inputs["input_ids"])

        # Inject ActionQuery tokens into the embedding sequence
        attention_mask = inputs.get("attention_mask", None)
        new_embeds, new_attention_mask, aq_start_idx = self._inject_action_queries_into_embeddings(
            input_embeds, attention_mask
        )

        # Forward pass with injected embeddings
        # Use inputs_embeds instead of input_ids
        model_inputs = {
            "inputs_embeds": new_embeds,
            "attention_mask": new_attention_mask,
            "output_hidden_states": True,
            "return_dict": True,
        }

        # Handle pixel values - InternVL3 processes images separately
        if "pixel_values" in inputs:
            model_inputs["pixel_values"] = inputs["pixel_values"]

        # Forward through model
        outputs = self.model(**model_inputs)

        # Stack all hidden states: (num_layers, B, seq_len+num_aq, hidden_dim)
        all_hidden_states = torch.stack(outputs.hidden_states, dim=0)

        info = {
            'aq_start_idx': aq_start_idx,
            'aq_end_idx': aq_start_idx + self.num_action_queries,
            'num_action_queries': self.num_action_queries,
            'original_seq_len': original_seq_len,
            'new_seq_len': new_embeds.shape[1],
        }

        return all_hidden_states, info

    def prepare_messages(
        self,
        images: Union[List[Image.Image], List[str], List[Path]],
        text: str,
        role: str = "user",
    ) -> List[dict]:
        """
        Prepare messages in InternVL3 format.

        Args:
            images: List of PIL Images, file paths, or URLs
            text: Text prompt/instruction
            role: Role of the message (default: "user")

        Returns:
            Messages in InternVL3 chat format
        """
        content = []

        # Add images
        for img in images:
            if isinstance(img, (str, Path)):
                # Assume it's a file path or URL
                content.append({"type": "image", "url": str(img)})
            elif isinstance(img, Image.Image):
                # PIL Image
                content.append({"type": "image", "image": img})
            else:
                raise ValueError(f"Unsupported image type: {type(img)}")

        # Add text
        content.append({"type": "text", "text": text})

        return [{"role": role, "content": content}]

    def _prepare_inputs_old_version(
        self,
        images: List[Image.Image],
        text: str,
    ) -> dict:
        """
        Prepare inputs for older transformers versions without apply_chat_template.
        """
        # For older versions, use processor directly
        # Format: "<image><image>text"
        inputs = self.processor(
            images=images,
            text=text,
            return_tensors="pt",
            padding=True,
        )
        return inputs

    def generate_text(
        self,
        images: Union[List[Image.Image], List[str], List[Path]],
        text: str,
        max_new_tokens: int = 100,
        **generate_kwargs,
    ) -> str:
        """
        Generate text response from images and text prompt.

        Args:
            images: List of images (PIL Images, paths, or URLs)
            text: Text prompt/instruction
            max_new_tokens: Maximum number of tokens to generate
            **generate_kwargs: Additional generation parameters

        Returns:
            Generated text response
        """
        if self.model is None or self.processor is None:
            self.load()

        # Load images if they are paths
        pil_images = []
        for img in images:
            if isinstance(img, (str, Path)):
                pil_images.append(Image.open(img).convert("RGB"))
            else:
                pil_images.append(img)

        # Check if processor has apply_chat_template
        if hasattr(self.processor, 'apply_chat_template'):
            # New version with chat template
            messages = self.prepare_messages(pil_images, text)
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.model.device, dtype=self.dtype)
        else:
            # Old version fallback
            inputs = self._prepare_inputs_old_version(pil_images, text)
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        # Generate
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                **generate_kwargs,
            )

        # Decode (skip prompt tokens)
        if "input_ids" in inputs:
            generated_text = self.processor.decode(
                output_ids[0, inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            )
        else:
            generated_text = self.processor.decode(
                output_ids[0],
                skip_special_tokens=True,
            )

        return generated_text

    def extract_features(
        self,
        images: Union[List[Image.Image], List[str], List[Path]],
        text: str,
        layer_idx: int = -1,
    ) -> torch.Tensor:
        """
        Extract visual-language features from the model (for VLA applications).

        Args:
            images: List of images
            text: Text prompt/instruction
            layer_idx: Which layer to extract features from (-1 = last layer)

        Returns:
            Features tensor from the specified layer
        """
        if self.model is None or self.processor is None:
            self.load()

        # Load images if they are paths
        pil_images = []
        for img in images:
            if isinstance(img, (str, Path)):
                pil_images.append(Image.open(img).convert("RGB"))
            else:
                pil_images.append(img)

        # Check if processor has apply_chat_template
        if hasattr(self.processor, 'apply_chat_template'):
            # New version with chat template
            messages = self.prepare_messages(pil_images, text)
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.model.device, dtype=self.dtype)
        else:
            # Old version fallback
            inputs = self._prepare_inputs_old_version(pil_images, text)
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        # Forward pass with output_hidden_states
        with torch.no_grad():
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True,
            )

        # Extract hidden states from specified layer
        hidden_states = outputs.hidden_states[layer_idx]  # (B, seq_len, hidden_dim)

        return hidden_states

    def extract_all_layers(
        self,
        images: Union[List[Image.Image], List[str], List[Path]],
        text: str,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Extract hidden states from ALL layers (for Latent Action Aligner).

        Args:
            images: List of images
            text: Text prompt/instruction

        Returns:
            Tuple of:
                all_hidden_states: (num_layers, B, seq_len, hidden_dim)
                    where num_layers = 25 (1 embedding + 24 transformer layers)
                token_info: Dict with:
                    'image_mask': (B, seq_len) bool — True at image token positions
                    'text_mask':  (B, seq_len) bool — True at task instruction text positions
        """
        if self.model is None or self.processor is None:
            self.load()

        # Load images if they are paths
        pil_images = []
        for img in images:
            if isinstance(img, (str, Path)):
                pil_images.append(Image.open(img).convert("RGB"))
            else:
                pil_images.append(img)

        # Check if processor has apply_chat_template
        if hasattr(self.processor, 'apply_chat_template'):
            # New version with chat template
            messages = self.prepare_messages(pil_images, text)
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.model.device, dtype=self.dtype)
        else:
            # Old version fallback
            inputs = self._prepare_inputs_old_version(pil_images, text)
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        # Forward pass with output_hidden_states
        # Note: no torch.no_grad() here — let caller control gradient context
        # (trainer uses enable_grad for LoRA, no_grad otherwise)
        outputs = self.model(
            **inputs,
            output_hidden_states=True,
            return_dict=True,
        )

        # Stack all hidden states: (num_layers, B, seq_len, hidden_dim)
        all_hidden_states = torch.stack(outputs.hidden_states, dim=0)

        # Build token masks from input_ids
        token_info = self._build_token_masks(inputs['input_ids'])

        return all_hidden_states, token_info

    def _build_token_masks(
        self, input_ids: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Build boolean masks identifying image and text token positions.

        InternVL3 sequence layout:
            [<|im_start|>] [user] [\\n] [<img>] [IMG_CONTEXT x256] [</img>]
            ... (repeat for each image) ...
            [text tokens] [<|im_end|>] [\\n] [<|im_start|>] [assistant] [\\n]

        Args:
            input_ids: (B, seq_len) token IDs

        Returns:
            Dict with 'image_mask' and 'text_mask', both (B, seq_len) bool tensors
        """
        image_token_id = self.model.config.image_token_id
        tokenizer = self.processor.tokenizer
        img_end_id = tokenizer.convert_tokens_to_ids('</img>')
        im_end_id = tokenizer.convert_tokens_to_ids('<|im_end|>')

        # Image mask: positions with <IMG_CONTEXT> token
        image_mask = (input_ids == image_token_id)  # (B, seq_len)

        # Text mask: tokens between last </img> and first <|im_end|> after it
        B, seq_len = input_ids.shape
        text_mask = torch.zeros(B, seq_len, dtype=torch.bool, device=input_ids.device)

        for b in range(B):
            ids = input_ids[b]
            img_end_positions = (ids == img_end_id).nonzero(as_tuple=True)[0]
            im_end_positions = (ids == im_end_id).nonzero(as_tuple=True)[0]

            if len(img_end_positions) > 0 and len(im_end_positions) > 0:
                last_img_end = img_end_positions[-1].item()
                # First <|im_end|> after the last </img>
                candidates = im_end_positions[im_end_positions > last_img_end]
                if len(candidates) > 0:
                    first_im_end = candidates[0].item()
                    text_mask[b, last_img_end + 1 : first_im_end] = True

        return {'image_mask': image_mask, 'text_mask': text_mask}

    def forward(
        self,
        images: Union[List[Image.Image], List[str], List[Path]],
        text: str,
        max_new_tokens: int = 100,
    ) -> str:
        """
        Forward pass - wrapper around generate_text for nn.Module compatibility.
        """
        return self.generate_text(images, text, max_new_tokens)


def load_internvl3(
    model_name: str = "OpenGVLab/InternVL3-1B-hf",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> InternVL3:
    """
    Convenience function to load InternVL3 model.

    Args:
        model_name: HuggingFace model identifier
        device: Device to load on
        dtype: Data type for model weights

    Returns:
        Loaded InternVL3 model
    """
    return InternVL3(
        model_name=model_name,
        device=device,
        dtype=dtype,
        load_model=True,
    )
