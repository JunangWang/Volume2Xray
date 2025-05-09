#Volume2Xray
options:
num_augments: the number of applying deform and affine to the volume
shuffle_num: the number of shuffling per DSA image 
projection_num: number of projections per volume
projection_angle_range: the angle range of the projections
data_dir: the folder contains nii files
workspace: the folder save tiff or png
save_proj_type: png or tiff


```bash
python main.py multi
```
