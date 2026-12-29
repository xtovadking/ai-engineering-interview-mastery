"""Optional GPU setup; no GPU result asserted."""
def prepare():
    import torch
    from transformers import AutoModelForCausalLM,BitsAndBytesConfig
    from peft import prepare_model_for_kbit_training,LoraConfig,get_peft_model
    from eaep.optimization.lora import MODEL,REVISION
    if not torch.cuda.is_available():raise RuntimeError("Compatible CUDA hardware required")
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.float16)
    base=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,quantization_config=q,device_map={"":0},local_files_only=True)
    return get_peft_model(prepare_model_for_kbit_training(base),LoraConfig(task_type="CAUSAL_LM",r=8,lora_alpha=16,target_modules=["q_proj","v_proj"]))
