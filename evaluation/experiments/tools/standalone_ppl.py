"""Shared record evaluation with inference-only, FP32 standalone-text PPL."""
from pathlib import Path
import argparse
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from evaluation.examples import assess_quality_from_records as shared


class StandalonePPL:
    def __init__(self, path, device):
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        kwargs = dict(torch_dtype=torch.float16 if device == 'cuda' else torch.float32)
        if device == 'cuda':
            kwargs['device_map'] = 'auto'
        self.model = AutoModelForCausalLM.from_pretrained(path, **kwargs).eval()
        if device != 'cuda':
            self.model.to(device)

    @torch.inference_mode()
    def analyze(self, text):
        ids = self.tokenizer(text, return_tensors='pt', add_special_tokens=False)['input_ids']
        if ids.shape[1] < 2:
            raise ValueError('PPL requires at least two tokens')
        ids = ids.to(self.model.get_input_embeddings().weight.device)
        logits = self.model(input_ids=ids, use_cache=False).logits[0]
        target = ids[0, 1:].to(logits.device)
        nll = torch.zeros((), dtype=torch.float32, device=logits.device)
        for start in range(0, target.numel(), 64):
            stop = min(start + 64, target.numel())
            nll += torch.nn.functional.cross_entropy(logits[start:stop].float(),
                                                      target[start:stop], reduction='sum')
        return float(torch.exp(nll / target.numel()))


_shared_build = shared._build_analyzers

def build_analyzers(*, metrics, ppl_model_path, bertscore_model_path, device):
    analyzers = _shared_build(metrics=[m for m in metrics if m != 'ppl'],
                             ppl_model_path=ppl_model_path,
                             bertscore_model_path=bertscore_model_path, device=device)
    if 'ppl' in metrics:
        analyzers['ppl'] = StandalonePPL(ppl_model_path, device)
    return analyzers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--metrics', default='auto')
    parser.add_argument('--data_path')
    parser.add_argument('--output_root', default='evaluation/results')
    parser.add_argument('--raw_text', action='store_true')
    parser.add_argument('--strip_prompt', choices=['auto','always','never'], default='auto')
    parser.add_argument('--max_records', type=int)
    parser.add_argument('--ppl_model_path')
    parser.add_argument('--bertscore_model_path')
    parser.add_argument('--device', choices=['cuda','cpu','mps','auto'], default='cuda')
    parser.add_argument('--no_progress', action='store_true')
    args = parser.parse_args()
    # Reuse record loading, reference lookup, metrics and reporting; specialize
    # only PPL to avoid half-precision loss and retain the audited scoring rule.
    shared._build_analyzers = build_analyzers
    with torch.inference_mode():
        shared.assess_quality_from_records(input_path=args.input, metrics=args.metrics,
            data_path=args.data_path, output_root=args.output_root,
            use_edited_text=not args.raw_text, strip_prompt=args.strip_prompt,
            max_records=args.max_records, ppl_model_path=args.ppl_model_path,
            bertscore_model_path=args.bertscore_model_path, run_device=args.device,
            show_progress=not args.no_progress)

if __name__ == '__main__':main()
