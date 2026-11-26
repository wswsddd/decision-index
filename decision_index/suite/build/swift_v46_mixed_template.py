"""Swift template for mixed v46 data: one-token letters plus legacy true/false."""

import copy
import re

from swift.template import TEMPLATE_MAPPING, register_template
from swift.template.templates.qwen import Qwen3_5Template


class Qwen35V46MixedTemplate(Qwen3_5Template):
    def _encode(self, inputs):
        if not self.is_training:
            return super()._encode(inputs)
        if len(inputs.messages) != 2 or inputs.messages[-1]["role"] != "assistant":
            raise ValueError("v46 mixed SFT expects one user/assistant round")
        answer = inputs.messages[-1]["content"]
        if not isinstance(answer, str) or not re.fullmatch(r"(?:[A-Z]{1,2}|true|false)", answer):
            raise ValueError("v46 mixed SFT supports bare letter labels or legacy true/false")
        token_ids = self.tokenizer.encode(answer, add_special_tokens=False)
        if len(token_ids) != 1:
            raise ValueError(f"Answer {answer!r} is not one token in the training tokenizer")
        encoded = super()._encode(inputs)
        ids, labels = encoded["input_ids"], encoded["labels"]
        eos = self.tokenizer.eos_token_id
        end = max(i for i, token in enumerate(ids) if token == eos)
        start = end - 1
        if ids[start:end + 1] != [token_ids[0], eos] or labels[start:end + 1] != [token_ids[0], eos]:
            raise ValueError("Swift response boundary is not [exact answer token, EOS]")
        if ids[end + 1:] and not self.tokenizer.decode(ids[end + 1:]).isspace():
            raise ValueError("Unexpected non-whitespace suffix after EOS")
        labels[:start] = [-100] * start
        labels[end + 1:] = [-100] * (len(labels) - end - 1)
        if encoded.get("loss_scale") is not None:
            encoded["loss_scale"][:start] = [0.0] * start
            encoded["loss_scale"][end + 1:] = [0.0] * (len(labels) - end - 1)
        return encoded


NAME = "qwen3_5_v46_mixed"
if NAME not in TEMPLATE_MAPPING:
    meta = copy.deepcopy(TEMPLATE_MAPPING["qwen3_5"])
    meta.template_type = NAME
    meta.template_cls = Qwen35V46MixedTemplate
    register_template(meta)
