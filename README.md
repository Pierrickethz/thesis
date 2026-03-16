# Thesis Workspace


# Thesis Workspace

#im Local geändert 
git add . 
git commit -m "MESSAGE"
git push

#im Euler von Github runterladen
git pull


#im euler runnen
source ../myenv/bin/activate
python3 "/cluster/home/pdeboer/thesis/my_code/intermediate_model/model_a_direct_sdf_portable.py"


-----------------------------------------
When should you switch GPU type?

Use 4090 if:

your model fits in 24 GB
you want fast single-GPU training
your software stack is standard CUDA/PyTorch
Use A100 40G/80G if:

you hit GPU OOM
you need bigger batch sizes
you need more VRAM than 24 GB
you want a more datacenter-style GPU
Use 3090 / Titan RTX / Quadro RTX 6000 only if:

4090 queue is too busy
your code does not need the best performance
you just need a fallback GPU with 24 GB
