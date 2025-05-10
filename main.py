import os
import tyro
import torch
import numpy as np
from core.deform_affine import XrayGenerator
from core.options import AllConfigs

def main():
    opt = tyro.cli(AllConfigs)
    sample_list = os.listdir(opt.data_dir)
    sample_list = [sample for sample in sample_list if sample.startswith('sample_')]
    generator = XrayGenerator(opt)

    for k in range(opt.num_augments):
        for sample in sample_list:
            # sample idx
            idx = int(sample.split('_')[-1])
            if idx > 45:
                continue
            nii_path = os.path.join(opt.data_dir, sample, 'origin.nii')
            print(f'Processing {nii_path}, id {k + opt.num_augments * idx}')

            sample_images = {}
            augmented_images = generator.process_nifti_file(nii_path)
            for augmented_name, augmented_image in augmented_images.items():
                # orignal, affine, elastic, combined
                if augmented_name == 'original':
                    hu = 1
                else:
                    if np.random.random() < 0.5:
                        hu = np.random.uniform(0.85, 0.95)
                    else:
                        hu = 1
                sample_images[f'{augmented_name}'] = hu * augmented_image

            generator.project(opt.noise, sample_images, k + opt.num_augments * idx)
            torch.cuda.empty_cache()

if __name__ == '__main__':
    main()
            


