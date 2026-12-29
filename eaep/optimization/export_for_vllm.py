from pathlib import Path
import json,hashlib
from eaep.optimization.benchmark import merged_model
from eaep.optimization.lora import tokenizer_for_model,MODEL,REVISION
def export():
    import torch
    from transformers import AutoModelForCausalLM
    root=Path("artifacts/adaptation/support-route-merged-v1");model=merged_model();t=tokenizer_for_model()
    root.mkdir(parents=True,exist_ok=True);model.save_pretrained(root,safe_serialization=True);t.save_pretrained(root)
    restored=AutoModelForCausalLM.from_pretrained(root,local_files_only=True).eval();x=t("Route:",return_tensors="pt")
    with torch.inference_mode():torch.testing.assert_close(model(**x).logits,restored(**x).logits,rtol=1e-5,atol=1e-5)
    manifest={"base":MODEL,"revision":REVISION,"files":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file() and p.name!="eaep_manifest.json"},"vllm_verified":False}
    (root/"eaep_manifest.json").write_text(json.dumps(manifest,indent=2));return manifest
if __name__=="__main__":print(export())
