"""Stage 3: FRESH LoRA (r=8) on the untouched Qwen3.5-2B instruct, text-only data (no TTS/ASR).
Same prompt / loss masking as stage 2 (final JSON + EOS supervised only). 1 epoch, small rank to limit forgetting."""
from pathlib import Path as P
import random, hashlib, json, math, collections, sys, os
import torch, wandb
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
sys.path.insert(0, str(P(__file__).resolve().parents[2]))  # repo root: the runtime's own SYSTEM prompt
from runtime.dialogue import SYSTEM as system
D = P.cwd(); data = P(sys.argv[1]); raw = data.read_bytes(); digest = hashlib.sha256(raw).hexdigest()
assert torch.cuda.device_count() == 1
free = torch.cuda.mem_get_info()[0]; assert free > 20 * 2**30, free
seed = 42; random.seed(seed); torch.manual_seed(seed)
base = os.environ['QWEN_BASE']  # local snapshot of Qwen/Qwen3.5-2B @ 15852e8c16360a2fea060d615a32b45270f8a8fc
LR = 1e-4; MICRO = 8; EFF = 16; RANK = 8
TARGET = r'.*\.language_model\.layers\.\d+\.(linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'
tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
def dump(x): return json.dumps(x, ensure_ascii=False, separators=(',', ':'))
rows = [json.loads(l) for l in raw.splitlines()]; assert len(rows) == len({r['id'] for r in rows})
train, val = [], []; actions = collections.defaultdict(collections.Counter); maxlen = 0
for r in rows:
    h = r['history']; f = r['final']
    valid = int(hashlib.sha256(h[-1]['transcript'].encode()).hexdigest(), 16) % 20 == 0
    actions['val' if valid else 'train'][f['next_prompt'] or f['call']['name']] += 1
    prefix = tok.apply_chat_template([{'role': 'system', 'content': system}, {'role': 'user', 'content': dump({'history': h})}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    completion = dump(f) + tok.eos_token; p = tok.encode(prefix, add_special_tokens=False); ids = tok.encode(prefix + completion, add_special_tokens=False)
    assert ids[:len(p)] == p and tok.decode(ids[len(p):], skip_special_tokens=False) == completion and ids[-1] == tok.eos_token_id and len(ids) < 1024
    maxlen = max(maxlen, len(ids)); (val if valid else train).append((ids, [-100] * len(p) + ids[len(p):]))
steps = math.ceil(len(train) / EFF)
cfg = dict(sha256=digest, base=base, init_adapter=None, lora_r=RANK, lora_alpha=2 * RANK, lora_dropout=.05, seed=seed, train=len(train), val=len(val),
           max_tokens=maxlen, steps=steps, epochs=1, micro=MICRO, effective_batch=EFF, lr=LR, counts={k: dict(v) for k, v in actions.items()})
(D / 'manifest.json').write_text(dump(dict(cfg, base='Qwen/Qwen3.5-2B@15852e8c'))); print('DATA', dump(cfg), flush=True)
model = Qwen3_5ForConditionalGeneration.from_pretrained(base, local_files_only=True, dtype=torch.bfloat16, device_map={'': 'cuda:0'}); model.config.use_cache = False
model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=.05, target_modules=TARGET, task_type='CAUSAL_LM'))
model.print_trainable_parameters()
params = [p for p in model.parameters() if p.requires_grad]; assert params
opt = torch.optim.AdamW(params, lr=LR, weight_decay=.01); sch = get_cosine_schedule_with_warmup(opt, 8, steps)
run = wandb.init(entity=os.environ.get('WANDB_ENTITY'), project=os.environ.get('WANDB_PROJECT', 'aiot-fall-detection'), name='aiot-fall-llm-s3-text-fresh-r8', config=cfg)
(D / 'wandb-path').write_text(run.path); random.shuffle(train)
def loss(batch):
    n = max(len(i) for i, _ in batch); pad = tok.pad_token_id; X = []; Y = []; M = []
    for ids, ys in batch:
        k = n - len(ids); X.append(ids + [pad] * k); Y.append(ys + [-100] * k); M.append([1] * len(ids) + [0] * k)
    x, y, m = [torch.tensor(a, device='cuda') for a in (X, Y, M)]; return model(input_ids=x, labels=y, attention_mask=m, use_cache=False).loss
def val_loss():
    model.eval()
    with torch.no_grad(): return sum(loss(val[i:i + MICRO]).item() * len(val[i:i + MICRO]) for i in range(0, len(val), MICRO)) / len(val)
v0 = val_loss(); run.log({'val/loss': v0}, step=0); print('VAL0', v0, flush=True)
for step, start in enumerate(range(0, len(train), EFF), 1):
    b = train[start:start + EFF]; chunks = [b[i:i + MICRO] for i in range(0, len(b), MICRO)]; avg = 0.; model.train()
    for chunk in chunks:
        v = loss(chunk) / len(chunks); v.backward(); avg += v.detach().item()
    gn = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item(); opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
    met = {'train/loss': avg, 'train/grad_norm': gn, 'train/step': step}; assert math.isfinite(avg)
    if step % 40 == 0 or step == steps:
        met['val/loss'] = val_loss(); model.save_pretrained(D / f'adapter-{step}'); tok.save_pretrained(D / f'adapter-{step}')
    run.log(met, step=step); print('STEP', step, '/', steps, met, flush=True)
run.finish(); (D / 'finished.json').write_text(dump({'steps': steps, 'adapter': f'adapter-{steps}'}))
