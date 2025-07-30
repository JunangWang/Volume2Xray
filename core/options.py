import tyro
import numpy as np
from dataclasses import dataclass
from typing import Tuple, Dict, Literal
@dataclass
class Options:
    # data directory
    data_dir: str = '/home/ubuntu/giant/junang/nii_files/'
    # voxel spacing
    voxel_spacing: Tuple[float, float, float] = (0.54296875, 0.54296875, 0.54296875)
    # image HWD or DHW
    image_order: Literal['HWD', 'DHW'] = 'HWD'
    # image size [H, W, D]
    image_size: Tuple[int, int, int] = (512, 512, 704)
    # projection angle range
    projection_angle_range: Tuple[float, float] = (0, 2*np.pi)
    # number of projections
    projection_num: int = 36

    # affine transfrom
    # probablity of applying affine transform
    affine_prob: float = 1.0
    # affine rotate_range alonge x, y, z direction
    affine_rotate_range: Tuple[float, float, float] = (np.pi/720, np.pi/720, np.pi/720)
    # affine scale_range alonge x, y, z direction
    affine_scale_range: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    # affine_translate_range in the unit of mm along x, y, z direction
    affine_translate_range: Tuple[float, float, float] = (0.3, 0.3, 0.3)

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
    patch_size: int = 128

    # shuffle num
    shuffle_num: int = 1


config_defaults: Dict[str, Options] = {}
config_doc: Dict[str, str] = {}

config_defaults['default'] = Options()
config_doc['default'] = "Default options"

config_defaults['multi'] = Options(
    noise=True,
    data_dir='/data1/guixiang/dataset_arts/segmentation-all50cases',
    num_augments=10,
    shuffle_num=1,
    workspace='/data2/guixiang/dataset_arts/arts/',
    save_proj_type='tiff',
    image_order='HWD'
)
config_doc['multi'] = "multi augmentations options"

AllConfigs = tyro.extras.subcommand_type_from_defaults(config_defaults, config_doc)