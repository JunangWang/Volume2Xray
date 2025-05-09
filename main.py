import os
import tyro
import numpy as np
from tqdm import tqdm
from core.deform_affine import XrayGenerator
from core.options import AllConfigs

def main():
    opt = tyro.cli(AllConfigs)
    sample_list = os.listdir(opt.data_dir)
    generator = XrayGenerator(opt)

    for k in range(opt.num_augments):
        
        for sample in sample_list:
            # sample idx
            idx = int(sample.split('_')[-1])

            # get file list with .nii
            nii_list = [f for f in os.listdir(os.path.join(opt.data_dir, sample)) if f.endswith('.nii')]
            sample_images = {}

            for nii_part_path in nii_list:
                print(f'Processing {nii_part_path}, id {idx}')
                nii_path_ = os.path.join(opt.data_dir, sample, nii_part_path)
                augmented_images = generator.process_nifti_file(nii_path_) # return a dict with keys: original, affine, elastic, combined

                for augmented_name, augmented_image in tqdm(augmented_images.items()):
                    # orignal, affine, elastic, combined
                    if augmented_name == 'original':
                        hu = 1
                        print(f'{nii_part_path} {augmented_name} HU: {hu}')
                    else:
                        if np.random.random() < 0.5:
                            hu = np.random.uniform(0.85, 0.95)
                        else:
                            hu = 1
                        print(f'{nii_part_path} {augmented_name} HU: {hu}')
                    print(f'{augmented_name} shape: {augmented_image.shape}')
                    sample_images[f'{augmented_name}'] = hu*augmented_image

            generator.project(opt.noise, sample_images, k + opt.num_augments*idx)
            print(f'index: {k + opt.num_augments*idx}')

if __name__ == '__main__':
    main()
            


