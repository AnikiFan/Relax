"""Optional DeepEyes visual_toolbox_v2 training adapter. Final benchmark accuracy uses judge.py only."""
from __future__ import annotations

import os
from urllib.parse import urlparse
import re
import httpx

JUDGE = "Qwen/Qwen3.5-4B"


def reward_input(sample):
    """Return only the training question, reference and candidate for the same binary judge."""
    meta = sample.metadata or {}
    if meta.get("final_protocol") or meta.get("final_dataset"):
        raise ValueError("Do not use the final benchmarks as RL data")
    if not meta.get("v1_source") or not meta.get("v1_dims"):
        raise ValueError("Choose vision_v1.prepare_row before the DeepEyes rollout")
    answer = (sample.label or {}).get("ground_truth")
    if not isinstance(answer, str) or not answer.strip() or not meta.get("question"):
        raise ValueError("A training reference and question are required")
    if meta.get("answer") and meta["answer"] != answer:
        raise ValueError("Ambiguous training reference")
    traces = meta.get("rollout_traces") or []
    if traces and "output" in traces[-1].get("inference", {}):
        final_turn = traces[-1]["inference"]["output"]["response_text"]
    else:
        final_turn = sample.response.rsplit("<|im_start|>assistant\n", 1)[-1]
    last = final_turn.removesuffix("<|im_end|>").strip().rsplit("</think>", 1)[-1].strip()
    match = re.search(r"<answer>(.*?)</answer>", last, re.DOTALL)
    return dict(model=JUDGE, question=meta["question"], standard=answer, candidate=match.group(1).strip() if match else last)


async def reward_func(args, sample, **kwargs):
    """Preserve the raw accuracy digit. Add the training-only format and tool terms separately."""
    payload = reward_input(sample)
    url = os.environ["DEEPEYES_V1_JUDGE_URL"]
    if urlparse(url).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("Use an in-container judge endpoint or a local approved tunnel")
    async with httpx.AsyncClient(timeout=300, trust_env=False) as c:
        res = await c.post(url, json=payload)
        reply = res.raise_for_status().json()
    if reply["model"] != JUDGE or reply["raw"] not in ("0", "1"):
        raise ValueError("The expected judge did not return its binary decision")
    acc = float(reply["raw"])
    # Qwen3-VL-Thinking pre-fills the opening tag of the first assistant message.
    text = sample.response
    if sample.prompt.endswith("<think>\n"):
        text = "<think>\n" + text
    after_thinking = text.rsplit("</think>", 1)[-1]
    malformed = (
        text.count("<think>") != text.count("</think>")
        or text.count("<|vision_start|><|image_pad|>") != text.count("<|image_pad|><|vision_end|>")
        or after_thinking.count("<answer>") != after_thinking.count("</answer>")
    )
    # Keep the judge digit intact. Apply the length rule only to the training format term.
    malformed = malformed or len(payload["candidate"]) >= 1000
    tool = acc if "<|vision_start|><|image_pad|>" in text else 0.0
    fmt = -1.0 if malformed else 0.0
    if kwargs.get("evaluation", False):
        return dict(score=acc, acc=acc, judge_response=reply["raw"])
    return dict(score=0.8*acc+0.2*fmt+1.2*tool, acc=acc, format=fmt, tool=tool, judge_response=reply["raw"])
