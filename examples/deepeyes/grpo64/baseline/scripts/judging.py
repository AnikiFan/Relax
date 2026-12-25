"""Generate the binary decision with Qwen3.5-4B. No answer comparison is implemented here."""
from pathlib import Path
import os, hashlib, re, time
from protocol import CFG, PROMPTS, sha, ROOT

def answer_for_judge(turn):
    """Use the final answer text if present, otherwise forward the final turn. Never infer an option."""
    raw = turn.removesuffix("<|im_end|>").strip()
    final = raw.rsplit("</think>", 1)[-1].strip()
    match = re.search(r"<answer>(.*?)</answer>", final, flags=re.S)
    if match:
        return match.group(1).strip(), "answer"
    return final, "raw_final"

def messages(question, standard, candidate):
    prompt = PROMPTS["judge_template"].format(question=question.strip(),ground_truth=standard,predict_str=candidate)
    return [{"role":"system","content":PROMPTS["judge_system"]},{"role":"user","content":prompt}]

class BinaryJudge:
    def __init__(self):
        import torch,torch_npu
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
        self.torch = torch
        torch.npu.set_device(0)
        assert torch.npu.device_count()==1
        torch.manual_seed(CFG['seed'])
        torch.npu.manual_seed_all(CFG['seed'])
        path=ROOT/'models/judge'
        self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.model=Qwen3_5ForConditionalGeneration.from_pretrained(path,dtype=torch.bfloat16,
               local_files_only=True,attn_implementation="sdpa").eval().to("npu:0")
        assert self.model.config.model_type=="qwen3_5" and not self.model.training
        assert all(str(p.device)=="npu:0" for p in self.model.parameters())
        ids=[self.tok.encode(x,add_special_tokens=False) for x in CFG['judge']['choices']]
        assert len(ids)==2 and all(len(l)==1 for l in ids)
        self.allowed=[l[0] for l in ids]
        assert self.allowed[0]!=self.allowed[1]
        self.meta=dict(name=CFG['judge']['model'],weights_sha256=sha((ROOT/'evidence/judge.sha256').read_bytes()),
              model_class=type(self.model).__name__,tokenizer_class=type(self.tok).__name__,
              parameters=sum(p.numel() for p in self.model.parameters()),
              precision=str(self.model.dtype),attn=self.model.config.text_config._attn_implementation,
              device=torch.npu.get_device_name(0),allowed=self.allowed,generation_config=self.model.generation_config.to_dict())
        assert self.model.dtype==torch.bfloat16
    def verdict(self,conversation):
        torch=self.torch
        rendered=self.tok.apply_chat_template(conversation,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        batch=self.tok(rendered,return_tensors='pt',add_special_tokens=False)
        input_ids=batch.input_ids[0].tolist()
        assert len(input_ids)+1<self.model.config.text_config.max_position_embeddings
        started=time.time()
        torch.npu.reset_peak_memory_stats()
        with torch.inference_mode():
            output=self.model.generate(**batch.to("npu:0"),do_sample=False,num_beams=1,max_new_tokens=1,
                 prefix_allowed_tokens_fn=lambda index,ids:self.allowed,use_cache=True,
                 pad_token_id=self.tok.pad_token_id,return_dict_in_generate=True,output_scores=True)
        gen=output.sequences[0,len(input_ids):].tolist()
        assert len(gen)==1 and gen[0] in self.allowed
        token_scores=output.scores[0][0,self.allowed].float().cpu().tolist()
        assert all(__import__('math').isfinite(x) for x in token_scores)
        raw=self.tok.decode(gen,skip_special_tokens=False)
        assert raw in ('0','1')
        return dict(raw=raw,ids=gen,input_ids=input_ids,scores_01=token_scores,
                    rendered_sha256=sha(rendered.encode()),elapsed=time.time()-started,
                    peak_bytes=torch.npu.max_memory_allocated(),time=time.time())
