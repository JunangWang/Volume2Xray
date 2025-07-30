import os
import torch
import numpy as np
from tqdm import tqdm
from monai.data import MetaTensor
from monai.transforms import (
    Compose,
    LoadImage,
    EnsureChannelFirst,
    Orientation,
    Spacing,
    ScaleIntensityRange,
    RandAffine,
    Rand3DElastic,
    RandGridDistortion,
    SpatialPad,
    ToTensor,
    Transpose
)
from core.options import Options
from core.volumeProj import projector
from core.shuffled_patches import image_shuffler

class XrayGenerator:
    def __init__(self,  opt:Options):
        '''
        sample_dir: str dataset directory contains skull.nii, brain.nii, vessel.nii etc.
        '''
        self.opt = opt
        self.device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.preprocess()
        self.set_angles()
        self.projector = projector()
        self.proj_shuffer = image_shuffler(opt.patch_size) 
        self.DSO = self.projector.geo.DSO
        self.origin_image = None 
    
    def set_angles(self):
        start_angle, end_angle = self.opt.projection_angle_range
        self.angles = np.linspace(start_angle, end_angle, self.opt.projection_num)

    def preprocess(self):
        if self.opt.image_order == 'HWD':
            self.preprocess_ = Compose([
                LoadImage(image_only=True),
                EnsureChannelFirst(),  
                Orientation(axcodes="RAS"),
                Spacing(pixdim= self.opt.voxel_spacing, mode="bilinear"),
                ScaleIntensityRange(
                    a_min= 0,
                    a_max= 1,
                    b_min=0.0,
                    b_max=1.0,
                    clip=True
                ),
                SpatialPad(spatial_size= self.opt.image_size, mode="constant"),
                ToTensor(device=self.device)
            ])

            self.preprocess_origin = Compose([
                LoadImage(image_only=True),
                EnsureChannelFirst(),
                Orientation(axcodes="RAS"),
                Spacing(pixdim= self.opt.voxel_spacing, mode="bilinear"),
                SpatialPad(spatial_size= self.opt.image_size, mode="constant"),
                ToTensor(device=self.device),
            ])

        elif self.opt.image_order == 'DHW':
            self.preprocess_ = Compose([
                LoadImage(image_only=True),
                EnsureChannelFirst(),
                Transpose(indices=(0,2,3,1)),
                Orientation(axcodes="RAS"),
                Spacing(pixdim= self.opt.voxel_spacing, mode="bilinear"),
                ScaleIntensityRange(
                    a_min= 0,
                    a_max= 1,
                    b_min=0.0,
                    b_max=1.0,
                    clip=True
                ),
                SpatialPad(spatial_size= self.opt.image_size, mode="constant"),
                ToTensor(device=self.device)
            ])

            self.preprocess_origin = Compose([
                LoadImage(image_only=True),
                EnsureChannelFirst(),
                Transpose(indices=(0,2,3,1)),
                Orientation(axcodes="RAS"),
                Spacing(pixdim= self.opt.voxel_spacing, mode="bilinear"),
                SpatialPad(spatial_size= self.opt.image_size, mode="constant"),
                ToTensor(device=self.device),
            ])

    # deine function load a single NIfTI file and apply transformations
    def process_nifti_file(self, nifti_path:str):
        """
        nifti_path: str nifti path
        """
        preprocessed_image = self.preprocess_origin(nifti_path)
        preprocessed_image[preprocessed_image == 0] = preprocessed_image.min()
        preprocessed_image = preprocessed_image - preprocessed_image.min()
        self.origin_image = preprocessed_image
        self.projector.geo.DSO = self.DSO / np.random.uniform(0.8, 2.)

        preprocessed_image = preprocessed_image.permute(0,3,2,1)
        preprocessed_image.affine[:3,-1] = torch.tensor([-60*torch.rand(1),0,0])
        translation = preprocessed_image.affine[:3, -1]
        
        self.projector.geo.nVoxel = np.array(preprocessed_image.shape[1:])
        print(f"translation: {translation}")

        transforms = {
            "original": lambda x: x,
            "combined": Compose([
                RandAffine(
                    prob=1.0,
                    rotate_range= self.opt.affine_rotate_range,
                    scale_range= self.opt.affine_scale_range,
                    translate_range= None,
                    padding_mode="border",
                    mode="bilinear",
                    device = self.device
                ),
                Rand3DElastic(
                    prob=1.0,
                    sigma_range= self.opt.elastic_sigma_range,
                    magnitude_range= self.opt.elastic_magnitude_range,
                    padding_mode="border",
                    mode="bilinear",
                    device = self.device
                ),
            ])
        }
        if self.opt.affine_prob !=0:
            transforms['affine'] = RandAffine(
                prob= self.opt.affine_prob,  
                rotate_range= self.opt.affine_rotate_range,
                scale_range= self.opt.affine_scale_range,
                translate_range= None,
                padding_mode="border",
                mode="bilinear",
                device= self.device
            )
        
        if self.opt.elastic_prob !=0:
            transforms['elastic'] = Rand3DElastic(
                prob= self.opt.elastic_prob,
                sigma_range= self.opt.elastic_sigma_range,
                magnitude_range= self.opt.elastic_magnitude_range,
                padding_mode="border",
                mode="bilinear",
                device = self.device
            )

        if self.opt.grid_prob !=0:
            transforms['grid'] = RandGridDistortion(
                prob= self.opt.grid_prob,
                num_cells= self.opt.grid_num_cells,
                distort_limit= self.opt.grid_distort_limit,
                mode="bilinear",
                padding_mode="border",
                device = self.device
            )

        results = {}
        for name, transform in transforms.items():
            if name == "original":
                results[name] = preprocessed_image
            else:
                image = MetaTensor(preprocessed_image.array.copy(), meta= preprocessed_image.meta.copy())
                if name == 'affine':
                    image.meta['affine'] = image.meta['affine'].clone()
                    image.meta['affine'][:3, -1] = translation + 2*torch.tensor(self.opt.affine_translate_range) * torch.rand(3) - torch.tensor(self.opt.affine_translate_range)
                    if torch.rand(1) > 0.5:
                        image = transform(image)
                else:
                    image = transform(image)

                results[name] = image

        return results
    
    def project(self, noise:bool, sample_images:dir, idx:int):
        projection_output_dir = self.opt.workspace+"images/projection/"
        os.makedirs(projection_output_dir, exist_ok=True)
        shuffled_projection_output_dir = self.opt.workspace+"images/shuffled_projection/"
        os.makedirs(shuffled_projection_output_dir, exist_ok=True)

        for name, augmented_image in tqdm(sample_images.items()):
            translation = augmented_image.affine[:3, -1]
            self.projector.geo.offOrigin = translation.numpy()
            if name == 'original':
                original_proj = self.projector.projection(augmented_image.array, self.angles, noise= noise)
            else:
                augmented_proj = self.projector.projection(augmented_image.array, self.angles, noise= noise)
                augmented_proj = augmented_proj - original_proj

            if self.opt.save_proj_type == 'png':
                if name != 'original':
                    self.projector.save_png(projection_output_dir+f'DSA_sample_{name}_{str(idx).zfill(4)}', augmented_proj)
                    
                    for i in range(self.opt.shuffle_num):
                        shuffled_proj = self.proj_shuffer.shuffle_image(augmented_proj)
                        self.projector.save_png(shuffled_projection_output_dir+f'DSA_sample_{name}_{str(idx).zfill(4)}_rand_{str(i).zfill(2)}', shuffled_proj)
                else:
                    self.projector.save_png(projection_output_dir+f'DSA_sample_{name}_{str(idx).zfill(4)}', original_proj)

                    for i in range(self.opt.shuffle_num):
                        shuffled_proj = self.proj_shuffer.shuffle_image(original_proj)
                        self.projector.save_png(shuffled_projection_output_dir+f'DSA_sample_{name}_{str(idx).zfill(4)}_rand_{str(i).zfill(2)}', shuffled_proj)

            elif self.opt.save_proj_type == 'tiff':
                if name != 'original':
                    self.projector.save_tiff(projection_output_dir+f'DSA_sample_{name}_{str(idx).zfill(4)}', augmented_proj)
                    
                    for i in range(self.opt.shuffle_num):
                        shuffled_proj = self.proj_shuffer.shuffle_image(augmented_proj)
                        self.projector.save_tiff(shuffled_projection_output_dir+f'DSA_sample_{name}_{str(idx).zfill(4)}_rand_{str(i).zfill(2)}', shuffled_proj)
                else:
                    self.projector.save_tiff(projection_output_dir+f'DSA_sample_{name}_{str(idx).zfill(4)}', original_proj)

                    for i in range(self.opt.shuffle_num):
                        shuffled_proj = self.proj_shuffer.shuffle_image(original_proj)
                        self.projector.save_tiff(shuffled_projection_output_dir+f'DSA_sample_{name}_{str(idx).zfill(4)}_rand_{str(i).zfill(2)}', shuffled_proj)