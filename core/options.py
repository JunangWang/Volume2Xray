import tyro
from dataclasses import dataclass
from typing import Tuple, Dict, Optional, Literal
import numpy as np

@dataclass
class Options:

    # data directory
    data_dir: str = '/home/ubuntu/giant/junang/nii_files/'
    # voxel spacing
    voxel_spacing: Tuple[float, float, float] = (0.52, 0.52, 0.52)
    # image HWD or DHW
    image_order: Literal['HWD', 'DHW'] = 'HWD'
    # image size [H, W, D]
    image_size: Tuple[int, int, int] = (512, 512, 704)
    # projection angle range
    projection_angle_range: Tuple[float, float] = (0, 2*np.pi)
    # number of projections
    projection_num: int = 180

    # affine transfrom
    # probablity of applying affine transform
    affine_prob: float = 1.0
    # affine rotate_range alonge x, y, z direction
    # affine_rotate_range: Tuple[float, float, float] = (np.pi/720, np.pi/720, np.pi/720)
    affine_rotate_range: Tuple[float, float, float] = (np.pi/10, np.pi/10, np.pi/10)
    # affine scale_range alonge x, y, z direction
    affine_scale_range: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    # affine_translate_range in the unit of mm along x, y, z direction
    # affine_translate_range: Tuple[float, float, float] = (0.3, 0.3, 0.3)
    affine_translate_range: Tuple[float, float, float] = (1., 1., 1.)

    # elastic deformation
    # probablity of applying elastic deformation
    elastic_prob: float = 1.0
    # elastic sigma_range: how soomth the deformation is
    elastic_sigma_range: Tuple[float, float] = (5, 7)
    # elastic magnitude_range: how much the deformation is
    elastic_magnitude_range: Tuple[float, float] = (50, 150)

    # grid distortion
    # probablity of applying grid distortion
    grid_prob: float = 0.0
    # grid distortion num_cells: number of cells in the grid
    grid_num_cells: Tuple[int, int, int] = (5, 5, 5)
    # grid distortion limit
    grid_distort_limit: Tuple[float, float] = (-0.05, 0.05)

    # workspace
    workspace: str = '/home/junang/qubot/volume2xray/v2/'

    # save image
    save_augmented_images: bool = False
    save_proj_type: Literal['png', 'tiff'] = 'png'
    noise: bool = False

    # num of augmented images
    num_augments: int = 1

    # patch_size
    patch_size: int = 32

    # shuffle num
    shuffle_num: int = 1




config_defaults: Dict[str, Options] = {}
config_doc: Dict[str, str] = {}

config_defaults['default'] = Options()
config_doc['default'] = "Default options"

config_defaults['multi'] = Options(
    noise = True,
    data_dir = '/home/ubuntu/giant/junang/nii_50files/',
    num_augments=10,
    shuffle_num=1,
    workspace = '/home/junang/qubot/volume2xray/v6/',
    save_proj_type='tiff',
    image_order='HWD'
)
config_doc['multi'] = "multi augmentations options"

config_defaults['single'] = Options(
    data_dir= '/data1/junang/nii_50files',
    noise = True,
    projection_num = 10,
    num_augments=2,
    shuffle_num=1,
    workspace = '/home/junang/qubot/volume2xray/test/',
    save_proj_type='png'
)
config_doc['single'] = "single augmentations options"

config_defaults['single_v2'] = Options(
    data_dir= '/home/junang/Volume2Xray/nii_files_v2',
    noise = True,
    projection_num = 10,
    num_augments=2,
    shuffle_num=1,
    workspace = '/home/junang/qubot/volume2xray/test_v2/',
    save_proj_type='png',
    image_order='HWD'
)
config_doc['single_v2'] = "single augmentations options" 

config_defaults['origin'] = Options(
    data_dir= '/data1/junang/nii_50files/',
    noise = True,
    projection_num = 40,
    num_augments=10,
    shuffle_num=1,
    workspace = '/home/junang/qubot/volume2xray/origin_v1/',
    save_proj_type='tiff',
    image_order='HWD',
    affine_prob=1.0,
    elastic_prob=1.0,
    grid_prob=0.0
)
config_doc['origin'] = "single augmentations options" 

AllConfigs = tyro.extras.subcommand_type_from_defaults(config_defaults, config_doc)