# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["torch==2.6.0", "transformers==4.49.0"]
# ///
"""Follow one GPT-2 block return into the next block's first LayerNorm."""
import argparse
from contextlib import ExitStack
import os

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import GPT2Config, GPT2LMHeadModel


PROMPT = torch.tensor([[5, 8, 13]])
NEXT = torch.tensor([[21]])  # Fixed input, not a sample from the model.
FULL = torch.cat((PROMPT, NEXT), dim=1)
TARGET = PROMPT.size(1)  # Absolute position 3, counting from zero.
DELTA = 0.125


def layout(obj):
    if isinstance(obj, tuple):
        return tuple(layout(item) for item in obj)
    if isinstance(obj, torch.Tensor):
        return list(obj.shape)
    return type(obj).__name__


def inspect_returns(model, block):
    def report(module, args, output):
        print(f"cache={cache} attentions={attention}: {layout(output)}")

    with block.register_forward_hook(report):
        for cache, attention in [(True, False), (True, True), (False, True)]:
            model(PROMPT, use_cache=cache, output_attentions=attention)


def run(model, block=None, reader=None, arm="stock", extra_output=False):
    # Each instrumented forward must cross this edge once, in this order.
    rows, logits = {}, {}

    def capture(module, args, output):
        nonlocal before
        if before is not None:
            raise RuntimeError(f"{phase}: repeated block return")
        shapes = layout(output)
        if arm == "passive":
            print(f"{phase}: block returned {shapes}")
        kv = [1, model.config.n_head, start + ids.size(1),
              model.config.n_embd // model.config.n_head]
        if shapes != ([1, ids.size(1), model.config.n_embd], (kv, kv)):
            raise RuntimeError(f"{phase}: unsupported block return {shapes}")
        before = output[0].detach().clone()
        if arm == "passive" or start + ids.size(1) <= TARGET:
            return None
        changed = output[0].clone()
        changed[0, TARGET - start, 0] += DELTA if arm == "live" else 0.0
        return (changed, *output[1:])  # Keep the original keys and values.

    def observe(module, args):
        if before is None or phase in rows:
            raise RuntimeError(f"{phase}: unexpected consumer call")
        rows[phase] = args[0].detach().clone()

    with ExitStack() as hooks:
        if arm != "stock":
            hooks.callback(block.register_forward_hook(capture).remove)
            hooks.callback(reader.register_forward_pre_hook(observe).remove)

        past = None
        for phase, ids, start in [("prefill", PROMPT, 0), ("decode", NEXT, TARGET),
                                  ("fresh", FULL, 0)]:
            before = None
            out = model(ids, past_key_values=past if phase == "decode" else None,
                        use_cache=True, output_attentions=extra_output)
            if phase == "prefill":
                past = out.past_key_values
            if arm != "stock":
                if before is None or phase not in rows:
                    raise RuntimeError(f"{phase}: missing producer or consumer")
                expected = before
                if arm == "live" and phase != "prefill":
                    expected[0, -1, 0] += DELTA
                exact(rows[phase], expected, f"{arm} {phase}: wrong consumer input")
            logits[phase] = out.logits[0, -1].detach().clone()
    close(logits["decode"], logits["fresh"])
    return rows, logits


def exact(actual, expected, label):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0,
                               msg=lambda error: f"{label}\n{error}")


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--inspect", action="store_true", help="print three block returns only")
    modes.add_argument("--wrong-consumer", action="store_true", help="expect an edge mismatch")
    modes.add_argument("--extra-output", action="store_true", help="expect an unsupported return")
    options = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(7)
    config = GPT2Config(vocab_size=32, n_positions=8, n_layer=2, n_head=2,
                        n_embd=16, attn_implementation="eager")
    model = GPT2LMHeadModel(config).cpu().eval()
    modules = dict(model.named_modules())
    for name, module in modules.items():
        if name.startswith("transformer.h.") and name.count(".") <= 3:
            print(name, type(module).__name__)
    block = modules["transformer.h.0"]
    if options.inspect:
        inspect_returns(model, block)
        return
    reader = modules["transformer.h.1.ln_2" if options.wrong_consumer else "transformer.h.1.ln_1"]
    _, stock = run(model)
    try:
        for arm in ("passive", "armed zero", "live"):
            rows, logits = run(model, block, reader, arm, options.extra_output)
            close(rows["decode"][0, 0], rows["fresh"][0, -1])
            for phase, values in logits.items():
                if arm != "live" or phase == "prefill":
                    exact(values, stock[phase], f"{arm} {phase}: stock mismatch")
                elif torch.equal(values, stock[phase]):
                    raise RuntimeError(f"{phase}: live edit did not reach logits")
            difference = (logits["decode"] - stock["decode"]).abs().max().item()
            print(f"{arm}: consumer checked; max |decode logit change| = {difference:.6g}")
    finally:
        _, restored = run(model)
        for phase in stock:
            exact(restored[phase], stock[phase], f"{phase}: stock not restored")
        print("Hooks removed; stock logits restored.")


if __name__ == "__main__":
    main()
