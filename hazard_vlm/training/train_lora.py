"""V100-compatible LoRA finetuning entrypoint for StreamingVLM.

Forked from streaming-vlm/train.py. Deltas vs upstream (agent.md §8b):
  - torch.float16 (Volta has no bf16)
  - attn_implementation="sdpa" (no flash-attn-2 on Volta)
  - liger_kernel import removed (Ampere+ only)
  - PEFT LoRA wrap over all LLM linear projections, vision tower stays frozen

Requires STREAMINGVLM_ROOT on PYTHONPATH so the upstream modules import.
"""
import json
import os
from dataclasses import asdict, dataclass
from types import MethodType

import torch
import transformers
from peft import LoraConfig, get_peft_model
from torch.utils.data import WeightedRandomSampler
from transformers import (AutoConfig, AutoProcessor, HfArgumentParser, Trainer,
                          TrainingArguments, logging)

from streaming_vlm.data.lmm_dataset import (DataArguments, EvalDataArguments,
                                            LMMDataset)
from streaming_vlm.inference.qwen2_5.pos_emb import get_rope_index
from streaming_vlm.utils.patch_trainer import compute_loss_logging_labels
from models import ModelArguments  # streaming-vlm/models.py

logger = logging.get_logger(__name__)


@dataclass
class LoraArguments:
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    # Comma-separated leaf-name list. PEFT matches these as suffixes of
    # module paths, so any module ending in ".q_proj" / ".gate_proj" / ...
    # gets a LoRA adapter. WARNING: in Qwen2.5-VL the ViT MLP shares leaf
    # names with the LLM MLP (gate_proj, up_proj, down_proj), so this list
    # silently leaks LoRA into ViT MLP modules. Use lora_target_modules_regex
    # below to restrict to LLM-only modules. See §13 amendment 2026-04-29 #3.
    lora_target_modules: str = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    # When non-empty, takes precedence over `lora_target_modules`. Passed to
    # PEFT as a `str`, which it treats as a `re.fullmatch` pattern over each
    # module's full path within the unwrapped base model. Example for
    # LLM-only Qwen2.5-VL adaptation (no ViT MLP leakage):
    #   r"^model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)$"
    lora_target_modules_regex: str = ""
    # Path to a Stage 1 adapter checkpoint dir (contains adapter_model.safetensors
    # + adapter_config.json). When set, Stage 2 loads the trained adapters
    # instead of initialising fresh ones, but keeps a fresh optimizer/scheduler
    # so the annealing LR schedule (§8b) applies from step 0.
    resume_adapter_path: str = ""
    # Class-balanced sampling for Stage 2 annealing. Classifies each record
    # as pos / inside_stationary_neg / other_neg by parsing its text_stream,
    # then weights records so each class is equally likely per draw — keeps
    # positives and the inside-stationary hard negative in tension within
    # each gradient-accumulation window. Off for Stage 1.
    balanced_sampling: bool = False
    # Class-weighted CE on assistant-side decision tokens. When > 1.0, the
    # cross-entropy loss multiplies the per-position contribution by this
    # factor at positions where the target token is `true` (Qwen-2.5-VL
    # token id 1866). Unmasked `false`/digit/im_end positions stay at 1.0.
    # Combined with `decision_keys`, this attacks the train-prevalence
    # asymmetry (8.8 % positive) that makes every recipe converge toward
    # a precision-skewed, low-recall operating point.
    positive_class_weight: float = 1.0
    # Focal loss focusing parameter γ. When > 0, replaces standard CE with
    # FL = -(1 - p_t)^γ · log(p_t). Easy examples (model already confident-
    # right) contribute almost nothing; hard examples (uncertain or
    # confidently wrong) dominate the gradient. Direct attack on the
    # bimodal-saturated-logit distribution observed in the bias sweep.
    # Mutually exclusive with positive_class_weight (focal takes priority
    # when both set). γ = 2 is the textbook default.
    focal_gamma: float = 0.0
    # ─── Vision-tower LoRA (Stage 2 v5, §13 2026-04-29 #2/#3) ─────────────
    # When True, after the LLM adapter is wrapped/loaded, add a SECOND PEFT
    # adapter named "vision" targeting the ViT attention + merger linears.
    # Keeps the existing "default" adapter active too (LLM LoRA + the
    # accidental ViT MLP LoRA from PEFT leaf-name leakage), so we get an
    # additive effect at forward time. Save_pretrained writes both adapters
    # — "default" flat, "vision" under <ckpt>/vision/.
    vision_lora: bool = False
    vision_lora_r: int = 8
    vision_lora_alpha: int = 16
    # Targets for the vision adapter. Default covers ViT attention (qkv,
    # proj) and the merger projection (merger.mlp.0/2). Leaf names "0"/"2"
    # are unique to the merger linears in Qwen2.5-VL ViT, "qkv" is unique
    # to ViT attention, and "proj" only matches ViT attn.proj (LLM uses
    # o_proj). Verified by probing model.visual.named_modules() on
    # 2026-04-29 — no leaf-name collision with the LLM target list.
    vision_lora_target_modules: str = "qkv,proj,merger.mlp.0,merger.mlp.2"
    # Separate LR for the vision adapter param group. A pretrained ViT
    # trained at the LLM LoRA LR (1e-4) on 161 records would over-fit
    # instantly; 2e-5 is conservative ViT-LoRA practice.
    vision_lora_lr: float = 2e-5


def _classify_record(rec: list) -> str:
    """Tag a Stage-2 record by the dominant rule-composition case in its
    text_stream. Used for balanced sampling so the inside-stationary
    hard negative (the failing case in §13 2026-04-28 #5) gets equal
    representation alongside positives and easy negatives.

    For the forklift task, the bucket is `<camera_id>|<class>` so each
    (camera, class) pair gets equal sampling probability — a global
    pos/neg balance lets the camera with the most positive chunks (e.g.
    `금진 05`) dominate the gradient and other cameras to be ignored
    (forklift base eval 2026-05-07).
    """
    steps = [json.loads(item[2]) for item in rec[1]["content"][0]["text_stream"]]
    def hp(d: dict) -> str:
        if "alarm" in d:
            return "yes" if d["alarm"] else "no"
        return d.get("hp", d.get("hazard_present", "no"))

    def inside_worker(d: dict) -> bool:
        return d.get("zr") == "inside" or d.get("worker_in_workspace") == "yes"

    def object_state(d: dict) -> str:
        return d.get("os", d.get("object_state", ""))

    if any(hp(d) == "yes" for d in steps):
        cls = "pos"
    else:
        n_inside_stat = sum(
            1 for d in steps
            if hp(d) == "no" and inside_worker(d) and object_state(d) in {"stationary", "inactive"}
        )
        cls = "hard_neg" if n_inside_stat >= 4 else "other_neg"

    category = rec[0]["content"][1].get("category", "")
    if category == "forklift":
        from hazard_vlm.constants import detect_forklift_camera_id
        try:
            cam = detect_forklift_camera_id(rec[0]["content"][0]["video"])
        except ValueError:
            cam = "unknown"
        return f"{cam}|{cls}"
    return cls


def build_class_balanced_weights(dataset) -> list[float]:
    """One pass over LMMDataset.handles to derive per-record class weights
    such that WeightedRandomSampler draws each class with equal probability."""
    open_files: dict[str, "object"] = {}
    classes: list[str] = []
    try:
        for path, off in dataset.handles:
            f = open_files.setdefault(path, open(path))
            f.seek(off)
            classes.append(_classify_record(json.loads(f.readline())))
    finally:
        for f in open_files.values():
            f.close()
    counts = {c: classes.count(c) for c in set(classes)}
    print(f"[balanced] class counts: {counts}")
    n = len(counts)
    return [1.0 / (n * counts[c]) for c in classes]


class BalancedTrainer(Trainer):
    """Trainer that swaps in a class-balanced WeightedRandomSampler when
    `sampler_weights` is provided; otherwise behaves exactly like Trainer.

    Also supports a separate optimizer LR for vision-adapter parameters
    when `vision_lora_lr` is provided. PEFT names multi-adapter LoRA
    parameters like `...lora_A.<adapter_name>.weight`, so the vision group
    is identified by the substring `.vision.` in the parameter name."""
    def __init__(self, *args, sampler_weights=None, vision_lora_lr=None,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self._sampler_weights = sampler_weights
        self._vision_lora_lr = vision_lora_lr

    def _get_train_sampler(self):
        if self._sampler_weights is None or self.train_dataset is None:
            return super()._get_train_sampler()
        g = torch.Generator()
        g.manual_seed(self.args.seed)
        return WeightedRandomSampler(
            weights=self._sampler_weights,
            num_samples=len(self.train_dataset),
            replacement=True,
            generator=g,
        )

    def create_optimizer(self):
        if self._vision_lora_lr is None or self.optimizer is not None:
            return super().create_optimizer()
        opt_model = self.model
        decay = set(self.get_decay_parameter_names(opt_model))
        groups = []
        for is_vision in (False, True):
            for in_decay in (True, False):
                params = [
                    p for n, p in opt_model.named_parameters()
                    if p.requires_grad
                    and ((".vision." in n) is is_vision)
                    and ((n in decay) is in_decay)
                ]
                if not params:
                    continue
                groups.append({
                    "params": params,
                    "weight_decay": self.args.weight_decay if in_decay else 0.0,
                    "lr": self._vision_lora_lr if is_vision else self.args.learning_rate,
                })
        n_vis = sum(len(g["params"]) for g in groups
                    if abs(g["lr"] - self._vision_lora_lr) < 1e-12)
        n_llm = sum(len(g["params"]) for g in groups) - n_vis
        print(f"[vision-lr] LLM-group params: {n_llm}, vision-group params: {n_vis} "
              f"(LLM lr={self.args.learning_rate}, vision lr={self._vision_lora_lr})")
        cls, kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)
        # `lr` is set per-group; remove the global one to avoid AdamW warning.
        kwargs.pop("lr", None)
        self.optimizer = cls(groups, **kwargs)
        return self.optimizer


def make_focal_loss_compute(gamma: float):
    """Drop-in compute_loss using focal loss FL = -(1 - p_t)^γ · log(p_t).
    Operates over the same -100-masked positions as standard CE. Targets
    the bimodality observed in the bias sweep — easy/saturated examples
    contribute almost nothing, hard/uncertain ones dominate the gradient.
    """
    import torch.nn.functional as F

    def compute_loss_focal(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels", None)
        outputs = model(**inputs)
        logits = outputs.logits  # [batch, seq, vocab]
        if labels is None:
            raise RuntimeError("focal compute_loss expects labels in inputs")

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        vocab = shift_logits.shape[-1]

        flat_logits = shift_logits.float().view(-1, vocab)
        flat_labels = shift_labels.view(-1)
        valid = flat_labels != -100
        valid_logits = flat_logits[valid]
        valid_labels = flat_labels[valid]

        log_probs = F.log_softmax(valid_logits, dim=-1)
        log_p_t = log_probs.gather(1, valid_labels.unsqueeze(1)).squeeze(1)
        p_t = log_p_t.exp().clamp(min=1e-8, max=1.0 - 1e-8)
        focal_factor = (1.0 - p_t).pow(gamma)
        loss = -(focal_factor * log_p_t).mean()

        return (loss, outputs) if return_outputs else loss

    return compute_loss_focal


def make_class_weighted_compute_loss(true_token_id: int, positive_class_weight: float):
    """Drop-in replacement for `compute_loss_logging_labels` that applies
    a per-token-id weight in the CE loss: weight[true_token_id] = factor,
    every other token id stays at 1.0. Stacks on top of decision-token
    label masking (only positions where labels != -100 contribute, and
    among those, `true` targets get the factor multiplier).
    """
    import torch.nn.functional as F

    def compute_loss_class_weighted(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels", None)
        outputs = model(**inputs)
        logits = outputs.logits  # [batch, seq, vocab]
        if labels is None:
            raise RuntimeError("class-weighted compute_loss expects labels in inputs")

        # Standard causal-LM shift: predict token i from token i-1.
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        vocab = shift_logits.shape[-1]

        # fp32 for the loss to avoid fp16 numerical issues with the weight
        # tensor; logits get cast at the moment of CE call.
        weight = torch.ones(vocab, device=shift_logits.device, dtype=torch.float32)
        weight[true_token_id] = positive_class_weight

        loss = F.cross_entropy(
            shift_logits.float().view(-1, vocab),
            shift_labels.view(-1),
            weight=weight,
            ignore_index=-100,
            reduction="mean",
        )
        return (loss, outputs) if return_outputs else loss

    return compute_loss_class_weighted


def find_resume_checkpoint(run_name: str, output_dir: str):
    parent = os.path.dirname(os.path.abspath(output_dir))
    if not os.path.isdir(parent):
        return None
    run_dirs = sorted((d for d in os.listdir(parent) if d.startswith(run_name)),
                      reverse=True)
    for d in run_dirs:
        run_path = os.path.join(parent, d)
        if not os.path.isdir(run_path):
            continue
        ckpts = []
        for name in os.listdir(run_path):
            if not name.startswith("checkpoint-"):
                continue
            try: step = int(name.split("-", 1)[1])
            except ValueError: step = -1
            ckpts.append((step, os.path.join(run_path, name)))
        ckpts.sort(key=lambda x: x[0], reverse=True)
        for _, cp in ckpts:
            if os.path.isfile(os.path.join(cp, "trainer_state.json")):
                print(f"[resume] Resuming from {cp}")
                return cp
    print("[resume] No checkpoint found")
    return None


if __name__ == "__main__":
    training_args, model_args, data_args, eval_data_args, lora_args = (
        HfArgumentParser((TrainingArguments, ModelArguments, DataArguments,
                          EvalDataArguments, LoraArguments))
        .parse_args_into_dataclasses())

    resume_ckpt = find_resume_checkpoint(training_args.run_name, training_args.output_dir)

    config = AutoConfig.from_pretrained(
        model_args.pretrained_model_name_or_path, trust_remote_code=True)
    model = getattr(transformers, config.architectures[0]).from_pretrained(
        model_args.pretrained_model_name_or_path,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
    )
    model.get_rope_index = MethodType(get_rope_index, model)

    for m in ("visual", "vision_tower"):
        try:
            getattr(model, m).requires_grad_(False)
            print(f"Freezing module {m}")
        except AttributeError:
            print(f"Module {m} not found in model")

    # LoRA wrap — all LLM linear projections. Vision tower stays frozen.
    if lora_args.resume_adapter_path:
        from peft import PeftModel
        print(f"[lora] Loading adapters from {lora_args.resume_adapter_path}")
        model = PeftModel.from_pretrained(
            model, lora_args.resume_adapter_path, is_trainable=True)
    else:
        # PEFT distinguishes regex vs leaf-list by type: str → re.fullmatch
        # over module paths; list → suffix match on leaf names. The regex
        # form is the only way to exclude ViT MLP linears that share leaf
        # names with LLM MLP linears (§13 amendment 2026-04-29 #3).
        if lora_args.lora_target_modules_regex:
            target_modules = lora_args.lora_target_modules_regex
            print(f"[lora] Using regex target_modules: {target_modules}")
        else:
            target_modules = [m.strip() for m in
                              lora_args.lora_target_modules.split(",") if m.strip()]
            print(f"[lora] Using leaf-name target_modules: {target_modules}")
        lora_cfg = LoraConfig(
            r=lora_args.lora_r,
            lora_alpha=lora_args.lora_alpha,
            lora_dropout=lora_args.lora_dropout,
            bias="none",
            target_modules=target_modules,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
    # Without this, the frozen base model's checkpointed blocks see inputs with
    # requires_grad=False and backward can't reach the LoRA adapters, raising
    # "element 0 of tensors does not require grad and does not have a grad_fn".
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    # ─── Optional: add a second PEFT adapter on the ViT (Stage 2 v5) ────
    # The "default" adapter (LLM LoRA + the accidental ViT MLP LoRA carried
    # over from Stage 1, see §13 2026-04-29 #3) keeps training. A fresh
    # "vision" adapter is added on top, targeting ViT attention + merger
    # only. Both adapters are kept active simultaneously via set_adapter
    # so their LoRA contributions sum at forward time. Saving a checkpoint
    # writes "default" flat into the ckpt dir and "vision" under
    # <ckpt>/vision/ (PEFT 0.19 multi-adapter convention).
    if lora_args.vision_lora:
        vision_targets = [m.strip() for m in
                          lora_args.vision_lora_target_modules.split(",") if m.strip()]
        vision_cfg = LoraConfig(
            r=lora_args.vision_lora_r,
            lora_alpha=lora_args.vision_lora_alpha,
            lora_dropout=lora_args.lora_dropout,
            bias="none",
            target_modules=vision_targets,
        )
        print(f"[vision-lora] Adding adapter 'vision' r={lora_args.vision_lora_r} "
              f"alpha={lora_args.vision_lora_alpha} targets={vision_targets}")
        model.add_adapter("vision", vision_cfg)
        # Activate both adapters so their LoRA contributions add at forward.
        # PeftModel.set_adapter (peft 0.19) only accepts a single string —
        # the list-arg variant lives on the underlying LoraModel tuner, which
        # iterates LoraLayers and sets `_active_adapter` to the list.
        model.base_model.set_adapter(["default", "vision"])
        # add_adapter leaves the new adapter's params with requires_grad=True
        # by default (PEFT 0.19), but set_adapter can flip activation flags.
        # Re-assert requires_grad on every LoRA param so both groups train.
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.requires_grad = True
        model.print_trainable_parameters()

    if "Qwen2VL" in config.architectures[0]:
        processor = AutoProcessor.from_pretrained(
            "Qwen/Qwen2-VL-7B-Instruct", padding_side="right")
    else:
        processor = AutoProcessor.from_pretrained(
            model_args.pretrained_model_name_or_path,
            padding_side="right", trust_remote_code=True)
    # Per-frame resolution for V100 VRAM budget (agent.md §8b). The dedicated
    # `video_processor` attribute only exists on transformers >= 4.52; earlier
    # versions route video through `image_processor` and rely on the env-var
    # `VIDEO_MAX_PIXELS` (the livecc_utils.video_process_patch knob) for the
    # per-frame token budget — which is already set to 9633792 in the launcher.
    if hasattr(processor, "video_processor"):
        processor.video_processor.size = {"longest_edge": 448, "shortest_edge": 252}

    train_dataset = LMMDataset(**asdict(data_args), **asdict(training_args),
                               **asdict(model_args), processor=processor)
    eval_dataset = LMMDataset(**asdict(data_args), **asdict(eval_data_args),
                              **asdict(training_args), **asdict(model_args),
                              processor=processor)

    # Upstream embed-tokens property trick — apply to the underlying base
    # model so it survives the PEFT wrap.
    base = model.base_model.model if hasattr(model, "base_model") else model
    if hasattr(base, "llm_model_embed_tokens"):
        delattr(base, "llm_model_embed_tokens")
    setattr(type(base), "llm_model_embed_tokens",
            property(lambda self: self.llm.model.embed_tokens))

    sampler_weights = (build_class_balanced_weights(train_dataset)
                       if lora_args.balanced_sampling else None)

    trainer = BalancedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=train_dataset.data_collator,
        processing_class=processor,
        sampler_weights=sampler_weights,
        vision_lora_lr=(lora_args.vision_lora_lr if lora_args.vision_lora else None),
    )
    if lora_args.focal_gamma > 0.0:
        print(f"[focal] Applying focal loss with gamma={lora_args.focal_gamma}")
        trainer.compute_loss = MethodType(
            make_focal_loss_compute(lora_args.focal_gamma),
            trainer,
        )
    elif lora_args.positive_class_weight != 1.0:
        # Resolve the `true` token id once at startup so the closure captures it.
        true_id_candidates = processor.tokenizer.encode("true", add_special_tokens=False)
        assert len(true_id_candidates) == 1, (
            f"`true` should be a single token; got {true_id_candidates}"
        )
        true_id = true_id_candidates[0]
        print(f"[class-weight] Applying weight {lora_args.positive_class_weight} "
              f"to token id {true_id} (`true`); all others = 1.0")
        trainer.compute_loss = MethodType(
            make_class_weighted_compute_loss(true_id, lora_args.positive_class_weight),
            trainer,
        )
    else:
        trainer.compute_loss = MethodType(compute_loss_logging_labels, trainer)
    trainer.train(resume_from_checkpoint=resume_ckpt if resume_ckpt else False)
