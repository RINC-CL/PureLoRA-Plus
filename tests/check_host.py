#!/usr/bin/env python3
"""CPU-only host integration checks; fixture artifacts live in temporary storage."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prism.bridge import activate_runtime, bind_router
from prism.checkpoints import assemble, load_adapter
from prism.configuration import read_config
from prism.features import extract, select_rows, training_rows
from prism.losses import answer_mean_loss
from prism.scoring import score


def main():
    checks = []
    with tempfile.TemporaryDirectory(prefix="purelora_host_", dir=os.environ.get("TMPDIR", "/tmp")) as temp:
        work = Path(temp)
        (work / "images").mkdir()
        (work / "models").mkdir()
        tasks = []
        for task in range(2):
            records = [{"id": f"{task}-{i}", "unit_id": f"unit-{task}-{i}", "group_id": f"group-{task}-{i}",
                        "conversations": [{"from": "human", "value": f"<image>\nQuestion {i}?"},
                                          {"from": "gpt", "value": "private answer"}]} for i in range(30)]
            path = work / f"train{task}.json"
            path.write_text(json.dumps(records))
            tasks.append(dict(id=task, name=f"Task{task}", train_file=path.name, image_root="images", metric="exact"))
        config_path = work / "config.json"
        config_path.write_text(json.dumps(dict(benchmark="ucit", model_root="models", data_root=".",
            base_model=".", vision_tower=".", routing_tower=".", output_root="outputs", tasks=tasks)))
        config = read_config(config_path)
        assert config["training"]["gradient_accumulation_steps"] == 16
        assert config["training"]["lora_dropout"] == 0
        assert config["training"]["min_learning_rate"] == 2e-5
        rows = training_rows(config)
        selected = select_rows(rows, per_partition=3)
        assert len(selected) == 12
        assert all("private answer" not in str(row) for row in rows)
        checks.append("strict config, answer-free metadata and exact hash preselection")

        calls = []
        def mock_encoder(question, image):
            calls.append((question, image))
            return dict(image=np.zeros((1, 3), np.float32), text=np.asarray([[1, len(question), 2]], np.float32),
                        image_present=np.asarray([False]), text_present=np.asarray([True]))
        output = work / "features.npz"
        report = extract(config, output, per_partition=3, encoder=mock_encoder)
        assert report["rows"] == 12 and len(calls) == 12
        with np.load(output, allow_pickle=False) as arrays:
            assert arrays["unit_id"].dtype.kind == "U" and arrays["group_id"].dtype.kind == "U"
            assert set(arrays.files) == {"image", "text", "image_present", "text_present", "task", "unit_id", "group_id"}
        checks.append("mock frozen feature extraction produces core-compatible Unicode NPZ")

        logits = torch.tensor([[[2., 0.], [1., 0.], [0., 3.], [1., 1.]],
                               [[2., 1.], [3., 0.], [2., 1.], [0., 0.]]], requires_grad=True)
        labels = torch.tensor([[-100, 0, -100, -100], [-100, 1, 0, 1]])
        expected = (F.cross_entropy(logits[0, :1], labels[0, 1:2])
                    + F.cross_entropy(logits[1, :3], labels[1, 1:])) / 2
        actual = answer_mean_loss(logits, labels)
        assert torch.allclose(actual, expected)
        global_mean = F.cross_entropy(logits[:, :-1].reshape(-1, 2), labels[:, 1:].reshape(-1), ignore_index=-100)
        assert not torch.allclose(actual, global_mean)
        actual.backward()
        assert torch.equal(logits.grad[0, 1:], torch.zeros_like(logits.grad[0, 1:]))
        checks.append("per-QA answer-token mean differs from token-global mean and preserves ignore masks")

        activate_runtime()
        from accelerate.utils.operations import convert_outputs_to_fp32
        from method.base.cl_model import CLModel
        from transformers.modeling_outputs import CausalLMOutputWithPast
        class TinyBase(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(3, 2).to(dtype=torch.bfloat16)
            def forward(self, input_ids=None, **kwargs):
                return CausalLMOutputWithPast(logits=self.embedding(input_ids))
        null = SimpleNamespace(initialize_model=lambda model: None,
                               on_forward_start=lambda model, context: None,
                               on_forward_end=lambda model, output, context: output)
        tiny = TinyBase()
        wrapped = CLModel(tiny, null)
        wrapped._original_forward = wrapped.forward
        wrapped.forward = convert_outputs_to_fp32(wrapped.forward)
        assert "_original_forward" in wrapped.__dict__ and "_original_forward" not in tiny.__dict__
        tiny_output = wrapped(input_ids=torch.tensor([[1, 2]]))
        assert tiny_output.logits.dtype == torch.float32
        tiny_output.logits.sum().backward()
        assert tiny.embedding.weight.grad is not None
        assert tiny.forward.__func__ is TinyBase.forward
        checks.append("Accelerate AMP wraps CLModel without redirecting backbone forward or causing recursion")

        from PEFT.tuners.custom.purelora import PureLoRALinear, set_purelora_routing_weights, apply_purelora_expert_trainable_mask
        layer = PureLoRALinear("default", 3, 2, r=4, lora_alpha=4, lora_dropout=0,
                              expert_num=2, cur_task=0, train_signal=False, bias=False)
        torch.manual_seed(7)
        with torch.no_grad():
            layer.weight.normal_()
            for expert in layer.lora_A["default"].loraA:
                expert.mlp.weight.normal_()
            for expert in layer.lora_B["default"].loraB:
                expert.mlp.weight.normal_()
        layer.eval()
        q = torch.tensor([0.3, 0.7])
        set_purelora_routing_weights(layer, q)
        x = torch.randn(2, 3)
        a = [expert.mlp.weight for expert in layer.lora_A["default"].loraA]
        b = [expert.mlp.weight for expert in layer.lora_B["default"].loraB]
        paired = F.linear(x, layer.weight) + sum(q[i] * F.linear(F.linear(x, a[i]), b[i]) for i in range(2))
        crossed = F.linear(x, layer.weight) + F.linear(F.linear(x, sum(q[i]*a[i] for i in range(2))), sum(q[i]*b[i] for i in range(2)))
        assert torch.allclose(layer(x), paired, atol=1e-5)
        assert not torch.allclose(layer(x), crossed)
        layer.train()
        apply_purelora_expert_trainable_mask(layer, 0)
        optimizer = torch.optim.SGD([p for p in layer.parameters() if p.requires_grad], lr=0.1)
        frozen = [a[1].detach().clone(), b[1].detach().clone(), layer.weight.detach().clone()]
        before = a[0].detach().clone()
        layer(x).square().sum().backward()
        optimizer.step()
        assert torch.equal(a[1], frozen[0]) and torch.equal(b[1], frozen[1]) and torch.equal(layer.weight, frozen[2])
        assert not torch.equal(a[0], before)
        checks.append("actual paired LoRA algebra, current-slot update, and frozen base/old factors")

        seen = []
        class RouterFixture:
            tasks = 2
            dimensions = {"image": 3, "text": 3}
            def route(self, features):
                seen.append(set(features))
                return np.asarray([[0.25, 0.75]])
        class Integration:
            task_num = 2
            def _set_expert_mix(self, host, value):
                self.weights = value
        host = torch.nn.Linear(1, 1)
        host._integration = Integration()
        host._integration._public_query_features = mock_encoder("current question", None)
        bind_router(host, RouterFixture(), ["Task0", "Task1"])
        host._integration.on_input_prep(host, (), {}, SimpleNamespace(task_id=999))
        assert seen == [{"image", "text", "image_present", "text_present"}]
        assert torch.allclose(host._integration.weights, torch.tensor([0.25, 0.75]))
        assert not any(p.requires_grad for p in host.parameters())
        checks.append("Router hook accepts only current frozen features, ignoring supplied context task labels")

        checkpoints = []
        for epoch in (1, 3):
            checkpoint = work / f"epoch{epoch}"
            checkpoint.mkdir()
            state = {f"model.q_proj.lora_{factor}.lora{factor}.{task}.mlp.weight":
                     torch.full((2, 2), float(epoch * 10 + task)) for factor in ("A", "B") for task in range(2)}
            torch.save(state, checkpoint / "adapter_model.bin")
            (checkpoint / "adapter_config.json").write_text(json.dumps(dict(peft_type="PURELORA", expert_num=2,
                r=4, lora_alpha=4, target_modules=["q_proj"], bias="none")))
            torch.save(dict(task_num=2, image_anchors=[torch.tensor([epoch, i]) for i in range(2)], cur_task=1), checkpoint / "purelora_state.pt")
            checkpoints.append(checkpoint)
        selected = [dict(task=0, epoch=1, checkpoint=str(checkpoints[0])), dict(task=1, epoch=3, checkpoint=str(checkpoints[1]))]
        assemble(selected, work / "assembled", 2)
        bank = load_adapter(work / "assembled")
        assert all(torch.equal(value, torch.full((2, 2), 10.0 if ".0." in name else 31.0)) for name,value in bank.items())
        checks.append("ECS assembly copies matching selected A/B pairs")

        annotations, predictions = work / "annotations.json", work / "predictions.jsonl"
        annotations.write_text(json.dumps([dict(question_id="one", answer="Yes"), dict(question_id="two", answer="No")]))
        predictions.write_text('\n'.join(json.dumps(dict(question_id=qid, text=text)) for qid,text in [("one","YES"),("two","no")]))
        assert score(annotations, predictions, "exact", work / "scores")["score"] == 100
        predictions.write_text(json.dumps(dict(question_id="one", text="YES")))
        try:
            score(annotations, predictions, "exact", work / "incomplete")
        except ValueError:
            pass
        else:
            raise AssertionError("Incomplete predictions accepted")
        checks.append("native exact-match scoring rejects incomplete populations")
        annotations.write_text(json.dumps([dict(question_id=0, answer="cat")]))
        predictions.write_text(json.dumps(dict(question_id=0, text="CAT")))
        assert score(annotations, predictions, "tfp:exact", work / "zero_id")["score"] == 100
        from utils.missing_images import filter_samples_with_existing_images
        try:
            filter_samples_with_existing_images([dict(image="missing.jpg")], str(work / "images"))
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("Missing image silently removed")
        checks.append("integer-zero question IDs score correctly and missing images fail explicitly")

        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        release = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = release
        for action in (None, "check", "train", "extract-features", "generate", "score", "ecs"):
            command = [sys.executable, "-B", "-m", "prism"] + ([action] if action else []) + ["--help"]
            subprocess.run(command, env=env, cwd=work, check=True, stdout=subprocess.DEVNULL)
        result = subprocess.check_output([sys.executable, "-B", "-m", "prism", "train", "--config", str(config_path), "--dry-run"], env=env, cwd=work, text=True)
        assert len(json.loads(result)["commands"]) == 2
        checks.append("all CLI help entrypoints and train dry-run work outside the original repository")
        result = subprocess.check_output([sys.executable, "-B", "-m", "prism.worker", "train", "--config", str(config_path),
            "--task", "0", "--output", str(work / "parse_only"), "--epochs", "1", "--parse-only"], env=env, cwd=work, text=True)
        assert json.loads(result)["parsed"] is True
        checks.append("actual HfArgumentParser training flags parse without loading a model")
    print(json.dumps({"status": "passed", "checks": checks, "gpu_training": False}, indent=2))


if __name__ == "__main__":
    main()
