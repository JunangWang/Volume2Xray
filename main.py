import numpy as np
import os
import torch
from core.deform_affine import XrayGenerator
from core.options import Options, AllConfigs
from core.shuffled_patches import image_shuffler
import tyro
from tqdm import tqdm

def main():

    opt = tyro.cli(AllConfigs)
    sample_list = os.listdir(opt.data_dir)

    generator = XrayGenerator(opt)

    HU_list ={'parenchyma': 30,
         "skull": 800,
         "soft_matter": 50,
         "vessel": 15}

    for k in range(opt.num_augments):
        for sample in sample_list:

            # sample idx
            idx = int(sample.split('_')[-1])

            nii_list = os.listdir(os.path.join(opt.data_dir, sample))


            sample_images = {}

            for nii_path in nii_list:
                print(f'Processing {nii_path}')
                HU = HU_list[nii_path.split('.')[0]]
                nii_path_ = os.path.join(opt.data_dir, sample, nii_path)
                augmented_images = generator.process_nifti_file(nii_path_)

                for name, augmented_image in tqdm(augmented_images.items()):
                    # orignal, affine, elastic, combined
                    # if dict key f'name' is empty, add
                    if nii_path.split('.')[0] == 'vessel' and name != 'original':
                        hu = HU
                        print(f'{nii_path} {name} HU: {hu}')
                    else:
                        hu = HU
                        print(f'{nii_path} {name} HU: {hu}')
                    if name in sample_images:
                    
                        sample_images[f'{name}'] += hu*augmented_image
                    
                    else:
                        sample_images[f'{name}'] = hu*augmented_image
                    
            generator.project(opt.noise, sample_images, (idx+1)*k)





            generator.visualize_augmentations(sample_images, (idx+1)*k)

            if opt.save_augmented_images:
                generator.save_augmented_images(sample_images, (idx+1)*k)

if __name__ == '__main__':
    main()
            


