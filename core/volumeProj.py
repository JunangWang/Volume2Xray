import numpy as np
import tigre
import torch
import tigre.algorithms as algs
import tigre.utilities.gpu as gpu
from tigre.utilities.geometry import Geometry
from tigre.utilities.pytorch_bindings import A, At
from tigre.utilities.pytorch_bindings import create_pytorch_operator
from tigre.utilities.Ax import Ax
from tigre.utilities import CTnoise
from core.utils import load_config
import tifffile
from core import geo_config_path
import cv2
import kornia
from core.shuffled_patches import image_shuffler



class ConeGeometry(Geometry):

    def __init__(self, data):
        Geometry.__init__(self)

        self.DSD = data["DSD"]                                     # Distance Source Detector      (mm)
        self.DSO = data["DSO"]                                    # Distance Source Origin        (mm)
        # Detector parameters
        self.nDetector = np.array(data['nDetector'])               # number of pixels              (px)
        self.dDetector = np.array(data['sPixel'])               # size of each pixel            (mm)
        self.sDetector = self.nDetector * self.dDetector    # total size of the detector    (mm)
        # Image parameters
        self.nVoxel = np.array(data['nVoxel'])             # number of voxels              (vx)
        self.dVoxel = np.array(data['sVoxel'])               # size of each voxel            (mm)
        self.sVoxel = self.nVoxel*self.dVoxel            # total size of the image       (mm)
        # Offsets
        self.offOrigin = np.array((0, 0, 0))                # Offset of image from origin   (mm)
        self.offDetector = np.array((0, 0))                 # Offset of Detector            (mm)

        # Auxiliary
        self.accuracy = 0.5                                 # Accuracy of FWD proj          (vx/sample)
        # Mode
        self.mode = 'cone'                                  # parallel, cone  

class projector:

    def __init__(self, config_path = geo_config_path):
        '''
        config_path: yaml file
        '''
        cfg = load_config(config_path)
        self.geo = ConeGeometry(cfg)
        self.DSO = self.geo.DSO

    def projection(self, image, angles, noise= False, device='cuda'):
        '''
        image: numpy array of image
        angles: numpy array of angles in radians
        noise: boolean, add noise or not
        '''
        # angles = np.linspace(0, np.pi/2, 2)
# you can now just create operators that are pytorch compatible as:
# ax, atb = create_pytorch_operator(geo, angles)
# You may however want to have some level of control on which GPU TIGRE will be using, which you can just define as:
        tigre_devices   = gpu.getGpuIds()
        if len(tigre_devices) == 0:
            raise ValueError("No GPU devices found, please check your installation and configuration.")
        # print(tigre_devices)
        tigre_devices = tigre_devices[-1]
        # print(tigre_devices)

        ax, atb = create_pytorch_operator(self.geo, angles, tigre_devices)

        if len(image.shape) == 3:
            image = torch.from_numpy(image).to(device=device).unsqueeze(0)
        else:
            image = torch.from_numpy(image).to(device=device)
        # image = torch.nn.functional.interpolate(
        #     image.unsqueeze(1),
        #     scale_factor = 2,
        #     mode='trilinear',
        #     align_corners=True
        # ).squeeze(1)
        sinogram = ax(image.float())
        # sinogram = kornia.filters.gaussian_blur2d(
        #             sinogram, 
        #             kernel_size=(5, 5), 
        #             sigma=(1, 1),
        #             border_type='reflect'
        #         )
        if noise:
            sinogram = self.add_noise(sinogram.cpu().numpy(), Poisson=1e5, Gaussian=np.array([0, 10]))
            self.sinogram = sinogram
        else:
            self.sinogram = sinogram.cpu().numpy()
        return self.sinogram
    
    def add_noise(self, projections, Poisson=2e4, Gaussian=np.array([0, 10])):
        '''
        Add realistic noise. Adds photon scattering noise ('Poisson') and
        electronic noise of the detector ('Gaussian').
        
        'Poisson' is related to the maximum photon count in the detector. 1e5 is
        a standard clinical number, reduce it for more noise
        'Gaussian' is related to possible electronic noise in the detector. mean
        of 0 and std of 10 is common in clinical scenario. Increase std for more
        noise.
        '''
        # if Poisson is None:
        #     Poisson = torch.ceil(torch.log2(torch.amax(projections, dim=(1,2,3), keepdim=True)))
        
        # if Gaussian is None:
        #     Gaussian = np.array([0, 10])
        
        # max_proj = torch.amax(projections, dim=(1,2,3), keepdim=True)
        # projections = Poisson * torch.exp(-projections/max_proj)

        # projections = projections + (torch.randn_like(projections) + Gaussian[0]) * Gaussian[1]

        # projections = - torch.log(projections / Poisson) * max_proj
        if len(projections.shape) == 4:

            projections_0 = projections[0]
            projections = CTnoise.add(projections_0, Poisson=Poisson, Gaussian=Gaussian)

            projections = np.expand_dims(projections, axis=0)
        else:
            projections = CTnoise.add(projections, Poisson=Poisson, Gaussian=Gaussian)


        return projections

    def save_tiff(self, save_path, projections=None):
        if projections is None:
            projections = self.sinogram
        for i in range(projections.shape[1]):
            tifffile.imsave(save_path + f"_{str(i).zfill(3)}.tiff", np.flip(projections[0][i]))
            
    def save_png(self, save_path, projections=None):
        if projections is None:
            projections = self.sinogram
        for i in range(projections.shape[1]):
            projections_cv = 255- cv2.normalize(np.flip(projections[0,i]), None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            cv2.imwrite(save_path + f"_{str(i).zfill(3)}.png", projections_cv)


# Note: TIGRE pytorch operators take a batched tensor, i.e. a 4D tensor for 2D tomography and a 5D tensor for 3D tomography.
