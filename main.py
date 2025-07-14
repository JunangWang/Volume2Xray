import numpy as np
import os
import torch
from core.deform_affine import XrayGenerator
from core.options import Options, AllConfigs
from core.shuffled_patches import image_shuffler
import tyro
import gc
from tqdm import tqdm

def main():

    opt = tyro.cli(AllConfigs)
    sample_list = os.listdir(opt.data_dir)

    generator = XrayGenerator(opt)
    sample_list.sort()

    

    for k in range(opt.num_augments):
        
        for sample in sample_list:
            HU_list ={'parenchyma': np.random.uniform(0.75, 1.25), # 40
            "skull": np.random.uniform(0.75, 1.25), # 800
            "soft_matter": np.random.uniform(0.75, 1.25),# 60
            "vessel": np.random.uniform(0.75, 1.25), # 15
            'segmentation': 1,
            'origin': 1,}
            # sample idx
            print(f'processing on {sample}')
            idx = int(sample.split('_')[-1])

            # get file list with .nii
            nii_list = [f for f in os.listdir(os.path.join(opt.data_dir, sample)) if f.endswith('.nii')]
            # nii_list = os.listdir(os.path.join(opt.data_dir, sample))
            # remove origin.nii
            # nii_list.remove( 'origin.nii')
            # nii_list.remove( 'parenchyma.nii')
            # nii_list.remove('soft_matter.nii')
            # nii_list.remove( 'skull.nii')
            # nii_list.remove( 'segmentation.nii')
            # nii_list.remove( 'soft_matter.nii')
            print(nii_list)
            torch.cuda.empty_cache()
            gc.collect()
            # print memory usage
            print(f'Memory usage: {torch.cuda.memory_allocated()/1024**2} MB')


            sample_images = {}

            for nii_part_path in nii_list:
                print(f'Processing {nii_part_path}, id {idx}')
                HU = HU_list[nii_part_path.split('.')[0]]
                nii_path_ = os.path.join(opt.data_dir, sample, nii_part_path)
                augmented_images = generator.process_nifti_file(nii_path_) # return a dict with keys: original, affine, elastic, combined

                for augmented_name, augmented_image in tqdm(augmented_images.items()):
                    # orignal, affine, elastic, combined
                    # if dict key f'name' is empty, add
                    if nii_part_path.split('.')[0] == 'vessel' and augmented_name != 'original':
                        hu = HU
                        print(f'{nii_part_path} {augmented_name} HU: {hu}')
                    elif augmented_name == 'original':
                        hu = HU
                        print(f'{nii_part_path} {augmented_name} HU: {hu}')
                    else:
                        if np.random.random() < 0.5:
                            hu = np.random.uniform(0.85, 0.95)*HU
                        else:
                            hu = HU
                        print(f'{nii_part_path} {augmented_name} HU: {hu}')
                    print(f'{augmented_name} shape: {augmented_image.shape}')
                    if augmented_name in sample_images:
                    
                        sample_images[f'{augmented_name}'] += hu*augmented_image
                        pass
                    
                    else:
                        sample_images[f'{augmented_name}'] = hu*augmented_image
            torch.cuda.empty_cache()
            gc.collect()
            print(f'Memory usage: {torch.cuda.memory_allocated()/1024**2} MB') 
            generator.project(opt.noise, sample_images, k + opt.num_augments*idx)
            # k: index of augments, idx: index of sample
            print(f'index: {k + opt.num_augments*idx}')





            generator.visualize_augmentations(sample_images, k + opt.num_augments*idx)

            torch.cuda.empty_cache()
            gc.collect()
            # print memory usage
            print(f'Memory usage: {torch.cuda.memory_allocated()/1024**2} MB')

            if opt.save_augmented_images:
                generator.save_augmented_images(sample_images, k + opt.num_augments*idx)

if __name__ == '__main__':
    main()
            


