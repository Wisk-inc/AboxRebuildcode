"""Post-training compression of large language models.

    gptq       calibrated low-bit quantization of one weight matrix (GPTQ), codebook fitting
    pipeline   block-by-block calibration of a Hugging Face causal LM: one block in memory
    recover    block-wise distillation of a quantized block against the float block
    store      compressed model directories (save / load without the float weights)
    pager      tiered LRU cache that pages mixture-of-experts experts in and out of memory
    mxfp4      the MXFP4 microscaling format (read and write)
    plan       what fits where: sizes, placement and paging estimates from hub metadata

The quantized layers themselves are bantamtrain.qweights ("c2" / "c3" / "c4" codes into a
per-tensor codebook, plus the older int8 / int4 / NF4), so a compressed model is an
ordinary Bantam quantized model: it fine-tunes with LoRA and runs in `bantam chat`.
"""
