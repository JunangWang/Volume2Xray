# Volume2Xray 
This repository aims to generate 3D Artifacts dataset with TIGRE and .nii volumes
05/09/2025 Guixiang Zhang zhang.guixiang@qubot.com

## set up

~~~bash
# Create a virtual environment that support blender.
conda create -n ls2mesh python=3.10
python3 -m pip install -U monai -i https://pypi.tuna.tsinghua.edu.cn/simple
python3 -m pip install -U tyro -i https://pypi.tuna.tsinghua.edu.cn/simple
python3 -m pip install -U tifffile -i https://pypi.tuna.tsinghua.edu.cn/simple
python3 -m pip install -U imagecodecs -i https://pypi.tuna.tsinghua.edu.cn/simple
python3 -m pip install -U h5py -i https://pypi.tuna.tsinghua.edu.cn/simple
python3 -m pip install -U scipy -i https://pypi.tuna.tsinghua.edu.cn/simple
python3 -m pip install -U pyyaml -i https://pypi.tuna.tsinghua.edu.cn/simple
python3 -m pip install -U opencv-python -i https://pypi.tuna.tsinghua.edu.cn/simple
python3 -m pip install -U torch torchvision torchaudio -i https://pypi.tuna.tsinghua.edu.cn/simple
git clone https://github.com/CERN/TIGRE.git
cd TIGRE/Python/  
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install . -i https://pypi.tuna.tsinghua.edu.cn/simple
CUDA_VISIBLE_DEVICES=3 python main.py multi
~~~