import torch, time, json, numpy as np
from diffusers import AutoencoderKLWan, WanPipeline
M="Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
vae=AutoencoderKLWan.from_pretrained(M,subfolder="vae",torch_dtype=torch.float32)
pipe=WanPipeline.from_pretrained(M,vae=vae,torch_dtype=torch.bfloat16).to("cuda")
P="A red fox walking through fresh snow in a pine forest at golden hour, cinematic"
g=torch.Generator("cuda").manual_seed(0)
lat=pipe(prompt=P,height=480,width=832,num_frames=33,num_inference_steps=20,generator=g,output_type="latent").frames
mean=torch.tensor(vae.config.latents_mean).view(1,-1,1,1,1).to(lat.device)
std=1.0/torch.tensor(vae.config.latents_std).view(1,-1,1,1,1).to(lat.device)
def dec(dtype,tiled=False):
    pipe.vae.to(dtype)
    if tiled: pipe.vae.enable_tiling()
    else: pipe.vae.disable_tiling()
    z=(lat.to(dtype)/std.to(dtype)+mean.to(dtype))
    ts=[]
    for i in range(3):
        torch.cuda.synchronize(); t=time.time()
        with torch.no_grad(): v=pipe.vae.decode(z,return_dict=False)[0]
        torch.cuda.synchronize(); ts.append(time.time()-t)
    return sorted(ts)[1], v.float().clamp(-1,1)
R={}
t32,v32=dec(torch.float32); R["fp32"]={"decode_s":round(t32,3)}
for name,dt,tl in [("bf16",torch.bfloat16,False),("fp32_tiled",torch.float32,True),("bf16_tiled",torch.bfloat16,True)]:
    try:
        t,v=dec(dt,tl); mse=((v-v32)**2).mean().item()*0.25  # [-1,1] -> [0,1] scale
        R[name]={"decode_s":round(t,3),"psnr_vs_fp32":round(10*np.log10(1/max(mse,1e-12)),2)}
    except Exception as e: R[name]={"error":f"{type(e).__name__}: {str(e)[:200]}"}
    print(name,R[name],flush=True)
R["fp32"]["note"]="median of 3 decodes, same latents, 480x832x33"
json.dump(R,open("out16b/16_wan_vae_dtype.json","w"),indent=1); print("VAE16",json.dumps(R))
