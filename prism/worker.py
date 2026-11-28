"""Fresh-process entrypoints for the bundled original PRISM VLM runtime."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

from .bridge import activate_runtime, bind_router
from .configuration import read_config


def configure_environment(config):
    for name in list(os.environ):
        if name.startswith(("TFPMI_", "PURELORA_", "UC_PURELORA_", "PRISM_OSS_")):
            os.environ.pop(name)
    os.environ.update({
        "PRISM_OUTPUT_ROOT": config["output_root"], "PRISM_BACKBONE": "llava",
        "PRISM_BASE_MODEL": config["base_model"], "PRISM_VISION_TOWER": config["vision_tower"],
        "PRISM_ROUTING_TOWER": config["routing_tower"], "PRISM_TEXT_TOWER": config["text_tower"],
        "PRISM_MM_PROJECTOR": config.get("mm_projector", ""),
        "PRISM_INFER_PRECISION": config["generation"]["precision"],
        "PRISM_TRAIN_PRECISION": config["training"]["precision"],
    })
    activate_runtime()


def train(config, task_id, output, epochs, previous=None, parse_only=False):
    configure_environment(config)
    import torch
    from transformers import TrainerCallback, set_seed
    from core import load_config, load_model_for_train, make_supervised_data_module, save_model
    from backbone.shared.train.trainer import MLLMTrainer
    from method.base.callback import CLTrainerCallback
    from prism.losses import answer_mean_loss

    task = config["tasks"][task_id]
    options = config["training"]
    total_rank = len(config["tasks"]) * config["rank_per_expert"]
    flags = {
        "method": "purelora", "backbone": "llava", "benchmark": config["benchmark"],
        "task_num": len(config["tasks"]), "cur_task": task_id,
        "model_name_or_path": config["base_model"], "vision_tower": config["vision_tower"],
        "routing_vision_tower": config["routing_tower"], "text_tower": config["text_tower"],
        "data_path": task["train_file"], "image_folder": task["image_root"], "output_dir": output,
        "version": "v1", "mm_projector_type": "mlp2x_gelu", "mm_vision_select_layer": -2,
        "mm_use_im_start_end": False, "mm_use_im_patch_token": False,
        "image_aspect_ratio": "pad", "lora_enable": True, "freeze_mm_mlp_adapter": True,
        "lora_r": total_rank, "lora_alpha": len(config["tasks"]) * config["lora_alpha_per_expert"],
        "lora_dropout": options["lora_dropout"],
        "num_train_epochs": epochs, "per_device_train_batch_size": options["batch_size"],
        "gradient_accumulation_steps": options["gradient_accumulation_steps"],
        "learning_rate": options["learning_rate"], "model_max_length": options["model_max_length"],
        "dataloader_num_workers": options["dataloader_workers"], "lazy_preprocess": True,
        "gradient_checkpointing": True, "warmup_ratio": 0.03, "lr_scheduler_type": "cosine",
        "save_strategy": "no", "report_to": "none", "logging_steps": 10,
        "seed": config["seed"], "data_seed": config["seed"], options["precision"]: True,
    }
    if previous:
        flags["previous_task_model_path"] = previous
    elif config.get("mm_projector"):
        flags["pretrain_mm_mlp_adapter"] = config["mm_projector"]
    sys.argv = ["prism-train"] + [item for key,value in flags.items() for item in ("--" + key, str(value))]
    model_args, data_args, training_args = load_config()
    # HfArgumentParser cannot parse a dataclass field typed Any from argv.
    model_args.peft_target_modules = "attn_and_ffn"
    if parse_only:
        print(json.dumps({"parsed": True, "task": model_args.cur_task,
                          "total_rank": training_args.lora_r, "precision": options["precision"]}))
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Full VLM training requires a CUDA GPU; use --dry-run for configuration checks")
    set_seed(config["seed"])
    model, tokenizer, data_args = load_model_for_train(model_args, data_args, training_args)
    # The base, vision/text encoders, projector, and all old experts stay frozen.
    model.requires_grad_(False)
    trainable = []
    for name, parameter in model.named_parameters():
        match = re.search(r"\.lora[AB]\.(\d+)\.mlp\.weight$", name)
        if match and int(match.group(1)) == task_id:
            parameter.requires_grad_(True)
            trainable.append(name)
    if not trainable:
        raise RuntimeError("No current-task paired A/B factors were found")

    class AnswerMeanTrainer(MLLMTrainer):
        def create_scheduler(self, num_training_steps, optimizer=None):
            if self.lr_scheduler is None:
                from torch.optim.lr_scheduler import LambdaLR
                warmup = math.ceil(num_training_steps / epochs * options["warmup_epochs"])
                floor = options["min_learning_rate"] / options["learning_rate"]
                def multiplier(step):
                    if step < warmup:
                        return float(step) / max(1, warmup)
                    progress = min(1.0, (step - warmup) / max(1, num_training_steps - warmup))
                    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
                self.lr_scheduler = LambdaLR(optimizer or self.optimizer, multiplier)
            return self.lr_scheduler

        def compute_loss(self, wrapped_model, inputs, return_outputs=False):
            outputs = wrapped_model(**inputs)
            host = self.accelerator.unwrap_model(wrapped_model)
            labels = host.cl_context.forward_inputs["labels"]
            loss = answer_mean_loss(outputs.logits, labels)
            return (loss, outputs) if return_outputs else loss

    candidates = []

    class EpochSnapshots(TrainerCallback):
        def on_epoch_end(self, args, state, control, **kwargs):
            epoch = round(float(state.epoch), 6)
            if abs(epoch - round(epoch)) < 1e-4:
                epoch = float(round(epoch))
            elif abs(epoch - epochs) < 1e-3:
                epoch = float(epochs)
            if epoch not in {1.0, 2.0, 3.0, 3.5}:
                return
            destination = Path(output) / f"epoch_{epoch:g}"
            trainer.save_model(str(destination))
            candidates.append({"task": task_id, "epoch": epoch, "checkpoint": str(destination)})

    module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)
    callback = CLTrainerCallback(model_args, model)
    trainer = AnswerMeanTrainer(model=model, tokenizer=tokenizer, args=training_args,
                                callbacks=[callback, EpochSnapshots()], **module)
    callback.trainer = trainer
    trainer.train()
    trainer.save_state()
    save_model(model, training_args, trainer=trainer)
    Path(output, "candidates.json").write_text(json.dumps(candidates, indent=2) + "\n")
    Path(output, "host_training.json").write_text(json.dumps({
        "task": task["name"], "task_id": task_id, "epochs": epochs,
        "objective": "mean_QA(mean_answer_token_cross_entropy)",
        "trainable_parameters": trainable, "rank_per_expert": config["rank_per_expert"],
    }, indent=2) + "\n")


def generate(config, checkpoint, task_id, split, output, router_path=None, oracle=False):
    configure_environment(config)
    import torch
    from backbone.shared.eval.inference_engine import InferenceEngine
    from backbone.shared.eval.task_adapters import DefaultTaskAdapter

    if not torch.cuda.is_available():
        raise RuntimeError("Full VLM generation requires a CUDA GPU")
    if router_path and oracle:
        raise ValueError("ECS oracle validation and learned query routing are separate modes")
    task = config["tasks"][task_id]
    question_file = task.get(split + "_questions")
    if not question_file:
        raise ValueError(f"No {split} question file configured for {task['name']}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args = argparse.Namespace(
        model_path=str(checkpoint), model_base=config["base_model"], model_name=None,
        method="purelora", clmethod=None, backbone="llava", benchmark=config["benchmark"],
        cl_task_num=len(config["tasks"]), eval_task_id=task_id if oracle else None,
        oracle_expert_routing=bool(oracle), top1_expert_routing=False,
        text_tower=config["text_tower"], vision_tower=config["vision_tower"],
        routing_vision_tower=config["routing_tower"], question_file=question_file,
        answers_file=str(output), image_folder=task["image_root"], conv_mode="vicuna_v1",
        num_chunks=1, chunk_idx=0, temperature=0.0, top_p=None, num_beams=1,
        max_new_tokens=config["generation"]["max_new_tokens"], batch_size=1,
        num_workers=0, flush_each_line=True, load_8bit=False, load_4bit=False,
    )

    class RoutedEngine(InferenceEngine):
        def _load_model_components(self, arguments):
            components = super()._load_model_components(arguments)
            if router_path:
                from purelora_plus import Router
                bind_router(components[1], Router.load(router_path), [t["name"] for t in config["tasks"]])
            return components

    class CurrentQuestionAdapter(DefaultTaskAdapter):
        def on_model_ready(self, context):
            super().on_model_ready(context)
            if router_path:
                from .features import FrozenCLIPEncoder
                self.public_encoder = FrozenCLIPEncoder(config, "cuda")

        def infer_batch(self, samples, context):
            if router_path:
                if len(samples) != 1:
                    raise ValueError("Public routing uses generation batch size 1")
                sample = samples[0]
                image = self._resolve_image_path(sample["image"], context.args.image_folder) if sample.get("image") else None
                context.model._integration._public_query_features = self.public_encoder(sample["text"], image)
            return super().infer_batch(samples, context)

    RoutedEngine(adapter=CurrentQuestionAdapter(recursive_image_search=False,
                                                auto_mmtag_for_plain=False)).run(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "generate"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--previous")
    parser.add_argument("--checkpoint")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--router")
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--parse-only", action="store_true", help="Validate actual training arguments without loading a model")
    args = parser.parse_args()
    config = read_config(args.config)
    if args.action == "train":
        train(config, args.task, args.output, args.epochs, args.previous, args.parse_only)
    else:
        if not args.checkpoint:
            parser.error("generate requires --checkpoint")
        generate(config, args.checkpoint, args.task, args.split, args.output, args.router, args.oracle)


if __name__ == "__main__":
    main()
