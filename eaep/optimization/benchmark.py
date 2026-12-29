import argparse,json,time,statistics,platform,sys,os
from pathlib import Path
from eaep.optimization.lora import base_model,tokenizer_for_model,ADAPTER,load_rows,evaluate
def merged_model():
    from peft import PeftModel
    if not (ADAPTER/"eaep_manifest.json").exists():raise FileNotFoundError("Train and verify adapter first")
    return PeftModel.from_pretrained(base_model(),str(ADAPTER)).merge_and_unload().cpu().float().eval()
def benchmark(variant):
    import torch
    from torch import nn
    from torch.ao.quantization import quantize_dynamic
    model=merged_model();t=tokenizer_for_model()
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise RuntimeError("CPU dynamic quantization requires an FP32 merged model")
    manifest=json.loads((ADAPTER/"eaep_manifest.json").read_text())
    stabilization=manifest.get("training_profile")=="stabilization-v1"
    rows=[r for r in load_rows() if r["split"]=="test"]
    v=[r for r in load_rows() if r["split"]=="validation"]
    selected_names=[];trials=[];review_margin=0.0
    if variant=="int8" and stabilization:
        from eaep.optimization.selective_quantization import choose_on_validation
        policy=json.loads(Path("eaep/optimization/release_policy.json").read_text())
        model,selected_names,review_margin,trials=choose_on_validation(model,t,v,policy)
    elif variant=="int8":
        quantize_dynamic(model.model,{nn.Linear},dtype=torch.qint8,inplace=True)
    quantized_layers = sum(isinstance(m, torch.ao.nn.quantized.dynamic.Linear) for m in model.modules())
    if (variant == "int8") != (quantized_layers > 0):
        raise RuntimeError("Unexpected quantized linear layer count")
    rows=[r for r in load_rows() if r["split"]=="test"]
    v=[r for r in load_rows() if r["split"]=="validation"]
    timings=[];tokens=0;agreement=True
    for batch_size in (1,4):
        prompt=[f'Classify as routine or review.\nSupport request: {r["text"]}\nRoute:' for r in rows[:batch_size]]
        t.padding_side="left";inputs=t(prompt,padding=True,return_tensors="pt")
        with torch.inference_mode():
            for _ in range(2):model.generate(**inputs,max_new_tokens=4,do_sample=False)
            for _ in range(5):
                start=time.perf_counter();out=model.generate(**inputs,max_new_tokens=4,do_sample=False,use_cache=True);elapsed=time.perf_counter()-start
                uncached=model.generate(**inputs,max_new_tokens=4,do_sample=False,use_cache=False)
                agreement &= torch.equal(out,uncached)
                timings.append((batch_size,elapsed*1000));tokens+=int(out.shape[0]*(out.shape[1]-inputs["input_ids"].shape[1]))
    import io
    b=io.BytesIO();torch.save(model.state_dict(),b)
    one=sorted(ms for n,ms in timings if n==1)
    report=dict(variant=variant,scope="reconstructed_cpu_fixture",input_dtype="float32",quantized_linear_layers=quantized_layers,heldout=evaluate(model,t,rows,review_margin),validation=evaluate(model,t,v,review_margin),batch1_cached_p95_ms=one[-1],timings_ms=timings,generated_tokens=tokens,throughput_tokens_per_second=tokens/(sum(ms for _,ms in timings)/1000),serialized_state_bytes=b.tell(),cached_uncached_agree=agreement,production_approved=False)
    manifest=json.loads((ADAPTER/"eaep_manifest.json").read_text())
    report["training_profile"]=manifest.get("training_profile","original-v1")
    report["quantized_module_names"]=selected_names
    report["validation_quantization_trials"]=trials
    report["review_margin"]=review_margin
    report["adapter_manifest_sha256"]=__import__("hashlib").sha256((ADAPTER/"eaep_manifest.json").read_bytes()).hexdigest()
    if report["training_profile"]=="stabilization-v1":
        from eaep.optimization.stability_data import stabilization_splits, data_identity
        if manifest["stability_data_sha256"]!=data_identity():
            raise ValueError("Stabilization dataset identity mismatch")
        splits=stabilization_splits(load_rows())
        for split in ("stability_holdout","final_holdout","release_holdout"):
            report[split]=evaluate(model,t,splits[split],review_margin)
        report["stability_data_sha256"]=data_identity()
    report["batch1_cached_p50_ms"]=statistics.median(one)
    report["runtime"]={"platform":platform.platform(),"machine":platform.machine(),"python":sys.version.split()[0],"torch":torch.__version__,"cpu_threads":torch.get_num_threads(),"logical_cpus":os.cpu_count()}
    # Process-lifetime RSS high-water, not accelerator memory or an allocation delta.
    try:
        import resource
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["peak_process_rss_bytes"]=peak if sys.platform=="darwin" else peak*1024 if sys.platform.startswith("linux") else None
    except ImportError:report["peak_process_rss_bytes"]=None
    Path(f"reports/benchmark_{variant}.json").write_text(json.dumps(report,indent=2))
    import hashlib
    files=[Path(f"reports/benchmark_{v}.json") for v in ("fp32","int8")]
    if all(p.exists() for p in files):
        Path("reports/benchmark_manifest.json").write_text(json.dumps({"scope":"reconstructed_cpu","files":{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},"production_approved":False},indent=2))
    return report
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--variant",choices=["fp32","int8"],required=True);print(json.dumps(benchmark(p.parse_args().variant),indent=2))
