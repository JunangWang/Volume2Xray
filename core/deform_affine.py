import os
import numpy as np
import torch
import matplotlib.pyplot as plt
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
from monai.data import MetaTensor
from monai.utils import set_determinism
from core.options import Options
from core.volumeProj import projector
from core.shuffled_patches import image_shuffler
import nibabel as nib
from tqdm import tqdm
import copy
# 设置随机种子以确保可重复性
# set_determinism(seed=0)

class XrayGenerator:

    def __init__(self,  opt:Options):
        '''
        sample_dir: str dataset directory contains skull.nii, brain.nii, vessel.nii etc.
        '''
        self.opt = opt
        self.device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(self.device)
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
            # 基本预处理转换
            self.preprocess_ = Compose([
                LoadImage(image_only=True),  # 加载NIfTI文件
                EnsureChannelFirst(),        # 确保数据格式为[C, H, W，D]
                Orientation(axcodes="RAS"),  # 标准化方向
                Spacing(pixdim= self.opt.voxel_spacing, mode="bilinear"),  # 重采样到标准间距
                ScaleIntensityRange(
                    a_min= 0,              # input min and max
                    a_max= 1,
                    b_min=0.0,            # ouput min and max
                    b_max=1.0,
                    clip=True
                ),
                SpatialPad(spatial_size= self.opt.image_size, mode="constant"),  # 填充到标准大小
                ToTensor(device=self.device)
            ])

            self.preprocess_origin = Compose([
                LoadImage(image_only=True),
                EnsureChannelFirst(),
                Orientation(axcodes="RAS"),
                Spacing(pixdim= self.opt.voxel_spacing, mode="bilinear"),  # 重采样到标准间距
                SpatialPad(spatial_size= self.opt.image_size, mode="constant"),  # 填充到标准大小
                ToTensor(device=self.device),
            ])

        elif self.opt.image_order == 'DHW':
            self.preprocess_ = Compose([
            LoadImage(image_only=True),  # 加载NIfTI文件
            EnsureChannelFirst(),        # 确保数据格式为[C, D, H，W]
            Transpose(indices=(0,2,3,1)), # 确保数据格式为[C, H，W，D]
            Orientation(axcodes="RAS"),  # 标准化方向
            Spacing(pixdim= self.opt.voxel_spacing, mode="bilinear"),  # 重采样到标准间距
            ScaleIntensityRange(
                a_min= 0,              # input min and max
                a_max= 1,
                b_min=0.0,            # ouput min and max
                b_max=1.0,
                clip=True
            ),
            SpatialPad(spatial_size= self.opt.image_size, mode="constant"),  # 填充到标准大小
            ToTensor(device=self.device)
        ])

            self.preprocess_origin = Compose([
                LoadImage(image_only=True),
                EnsureChannelFirst(),
                Transpose(indices=(0,2,3,1)),
                Orientation(axcodes="RAS"),
                Spacing(pixdim= self.opt.voxel_spacing, mode="bilinear"),  # 重采样到标准间距
                SpatialPad(spatial_size= self.opt.image_size, mode="constant"),  # 填充到标准大小
                ToTensor(device=self.device),
            ])


    def process_origin_nifti_file(self, nifti_path:str):
        nii_name = os.path.basename(nifti_path).split('.')[0]
        if nii_name == 'origin':    
            preprocessed_image = self.preprocess_origin(nifti_path)
            preprocessed_image = preprocessed_image
            self.origin_image = preprocessed_image
    # deine function load a single NIfTI file and apply transformations
    def process_nifti_file(self, nifti_path:str):
        """
        nifti_path: str nifti path
        """
        
        # 应用预处理
        nii_name = os.path.basename(nifti_path).split('.')[0]
        nii_folder = os.path.dirname(nifti_path)
        if nii_name == 'origin':
            preprocessed_image = self.preprocess_origin(nifti_path)
            preprocessed_image[preprocessed_image == 0] = preprocessed_image.min()
            preprocessed_image = preprocessed_image - preprocessed_image.min()
            self.origin_image = preprocessed_image
            self.projector.geo.DSO = self.DSO /  np.random.uniform(0.8, 2.)
        elif nii_name != 'origin':
            if self.origin_image is None:
                try:
                    self.process_origin_nifti_file(nii_folder+'/origin.nii')
                except:
                    print(f'origin.nii not found in {nii_folder}')
                    raise ValueError(f'origin.nii not found in {nii_folder}')
            mask = self.preprocess_(nifti_path)
            preprocessed_image = self.origin_image * mask


            self.projector.geo.DSO = self.DSO 
            # self.projector.geo.DSO = self.DSO / np.random.uniform(1., 2.)
        # print('shape:', preprocessed_image.shape)
        # print('spacing:', preprocessed_image.meta['pixdim'][1:4])
        # print('max, min:', preprocessed_image.max(), preprocessed_image.min())
        preprocessed_image = preprocessed_image.permute(0,3,2,1)
        preprocessed_image.affine[:3,-1] = torch.tensor([-60*torch.rand(1),0,0])
        translation = preprocessed_image.affine[:3, -1]
        
        self.projector.geo.nVoxel = np.array(preprocessed_image.shape[1:])
        print(translation)

        
        # 定义不同类型的变换
        transforms = {
            "original": lambda x: x,  # 原始图像，不做变换

                        # 组合变换 - 先仿射，再弹性变形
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
                rotate_range= self.opt.affine_rotate_range,  # 旋转范围：±15度
                scale_range= self.opt.affine_scale_range,                  # 缩放范围：±10%
                translate_range= None,                  # 平移范围, x,y,z translation pixel wise
                padding_mode="border",
                mode="bilinear",
                device= self.device
            )
        
        if self.opt.elastic_prob !=0:
            transforms['elastic'] = Rand3DElastic(
                prob= self.opt.elastic_prob,
                sigma_range= self.opt.elastic_sigma_range,         # 控制变形平滑度
                magnitude_range= self.opt.elastic_magnitude_range,  # 控制变形幅度
                padding_mode="border",
                mode="bilinear",
                device = self.device
            )
        if self.opt.grid_prob !=0:
            transforms['grid'] = RandGridDistortion(
                prob= self.opt.grid_prob,
                num_cells= self.opt.grid_num_cells,                # 网格单元数量
                distort_limit= self.opt.grid_distort_limit,        # 扭曲限制范围
                mode="bilinear",
                padding_mode="border",
                device = self.device
            )


        
        # 应用各种变换并收集结果
        results = {}
        for name, transform in tqdm(transforms.items()):
            # 对于原始图像，不需要应用变换
            if name == "original":
                results[name] = preprocessed_image
                # image = preprocessed_image.array
                # translation = preprocessed_image.affine[3, :3]
                # self.projector.geo.offOrigin = translation.numpy()
                # self.projector.projection(image, self.angles)

            else:
                # 确保复制数据以避免修改原始数据
                image = MetaTensor(preprocessed_image.array.copy(), meta= preprocessed_image.meta.copy())
                
                # image = copy.deepcopy(preprocessed_image)
                # 应用变换
                

                if name == 'affine':
                    image.meta['affine'] = image.meta['affine'].clone()
                    image.meta['affine'][:3, -1] = translation + 2*torch.tensor(self.opt.affine_translate_range) * torch.rand(3) - torch.tensor(self.opt.affine_translate_range)
                    if torch.rand(1) > 0.5:
                        image = transform(image)
                else:
                    image = transform(image)
                
                # translation = image.affine[3, :3]
                # self.projector.geo.offOrigin = translation.numpy()
                # self.projector.projection(image.array, self.angles)

                results[name] = image


        return results
    
    def project(self, noise:bool, sample_images:dir, idx:int):

        print('projecting images')
        projection_output_dir = self.opt.workspace+"images/projection/"
        os.makedirs(projection_output_dir, exist_ok=True)
        shuffled_projection_output_dir = self.opt.workspace+"images/shuffled_projection/"
        os.makedirs(shuffled_projection_output_dir, exist_ok=True)

        for name, augmented_image in tqdm(sample_images.items()):
            translation = augmented_image.affine[:3, -1]
            print(name, translation)
            self.projector.geo.offOrigin = translation.numpy()
            if name == 'original':
                original_proj = self.projector.projection(augmented_image.array, self.angles, noise= noise)
            else:
                augmented_proj = self.projector.projection(augmented_image.array, self.angles, noise= noise)
                augmented_proj = augmented_proj - original_proj
            if self.opt.save_proj_type == 'png':
                
                self.projector.save_png(projection_output_dir+f'sample_{name}_{str(idx).zfill(4)}')
                if name != 'original':
                    self.projector.save_png(projection_output_dir+f'DSA_sample_{name}_{str(idx).zfill(4)}', augmented_proj)
                    
                    for i in range(self.opt.shuffle_num):
                        shuffled_proj = self.proj_shuffer.shuffle_image(augmented_proj)
                        self.projector.save_png(shuffled_projection_output_dir+f'DSA_sample_{name}_{str(idx).zfill(4)}_rand_{str(i).zfill(2)}', shuffled_proj)
            elif self.opt.save_proj_type == 'tiff':
                self.projector.save_tiff(projection_output_dir+f'sample_{name}_{str(idx).zfill(4)}')
                if name != 'original':
                    self.projector.save_tiff(projection_output_dir+f'DSA_sample_{name}_{str(idx).zfill(4)}', augmented_proj)
                    
                    for i in range(self.opt.shuffle_num):
                        shuffled_proj = self.proj_shuffer.shuffle_image(augmented_proj)
                        self.projector.save_tiff(shuffled_projection_output_dir+f'DSA_sample_{name}_{str(idx).zfill(4)}_rand_{str(i).zfill(2)}', shuffled_proj)


    # 可视化函数
    def visualize_augmentations(self, augmented_images, sample_idx):

        output_dir = self.opt.workspace+"images/slices"
        os.makedirs(output_dir, exist_ok=True)
        """可视化不同增强方法的效果"""
        # 获取所有变换名称
        transform_names = list(augmented_images.keys())
        num_transforms = len(transform_names)
        
        # 创建图形
        fig, axes = plt.subplots(num_transforms, 3, figsize=(15, 5 * num_transforms))
        
        # 对于每种变换
        for i, name in enumerate(transform_names):
            

            # 获取图像
            image = augmented_images[name]
            if isinstance(image, MetaTensor):
                image = image.array
            
            # 确保是numpy数组
            if torch.is_tensor(image):
                image = image.numpy()
            
            # 获取中心切片索引
            d, h, w = image.shape[1:]  # 跳过通道维度
            slice_d, slice_h, slice_w = d // 2, h // 2, w // 2
            
            # 显示三个正交平面的切片
            axes[i, 0].imshow(image[0, slice_d], cmap="gray")
            axes[i, 0].set_title(f"{name} - Axial")
            axes[i, 0].axis("off")
            
            axes[i, 1].imshow(image[0, :, slice_h], cmap="gray")
            axes[i, 1].set_title(f"{name} - Coronal")
            axes[i, 1].axis("off")
            
            axes[i, 2].imshow(image[0, :, :, slice_w], cmap="gray")
            axes[i, 2].set_title(f"{name} - Sagittal")
            axes[i, 2].axis("off")
        
        plt.tight_layout()
        # save image to png
        plt.savefig(os.path.join(output_dir, f"augmentations_{str(sample_idx).zfill(4)}.png"))

    # 保存增强后的图像
    def save_augmented_images(self, augmented_images, sample_idx):
        """将增强后的图像保存为NIfTI文件"""
        
        # 创建输出目录
        output_dir = self.opt.workspace+"images/augmented_image"
        os.makedirs(output_dir, exist_ok=True)
        
        # 对于每种变换
        for name, image in augmented_images.items():
            # 如果是MetaTensor，提取元数据
            if isinstance(image, MetaTensor):
                # 获取原始的仿射矩阵和头信息
                affine = image.meta.get("affine", np.eye(4))
                # 转换为numpy数组
                image_data = image.array
            elif torch.is_tensor(image):
                # 如果是PyTorch张量，转换为numpy
                image_data = image
                affine = np.eye(4)  # 默认仿射矩阵
            else:
                # 已经是numpy数组
                image_data = image
                affine = np.eye(4)  # 默认仿射矩阵
            
            # 去除批次维度如果存在
            if image_data.shape[0] == 1:
                image_data = image_data[0]
            
            # 创建NIfTI对象
            nifti_image = nib.Nifti1Image(image_data, affine)
            
            # 保存文件
            output_path = os.path.join(output_dir, f"augmented_{name}_{str(sample_idx).zfill(4)}.nii.gz")
            nib.save(nifti_image, output_path)
            print(f"Saved {name} augmentation to {output_path}")


