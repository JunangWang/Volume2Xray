import numpy as np

class image_shuffler:
    def __init__(self, patch_size=16):

        
        self.patch_size = patch_size
        

    def split_image_into_patches_vectorized(self, image):

        self.batch_size, self.num_anlges, self.image_h, self.image_w = image.shape
        self.n_h, self.n_w = self.image_h // self.patch_size, self.image_w // self.patch_size
        
        patches = image.reshape(self.batch_size, self.num_anlges,self.n_h, self.patch_size, self.n_w, self.patch_size)
        patches = patches.transpose(0, 1, 2, 4, 3, 5).reshape(self.batch_size, self.num_anlges, -1, self.patch_size, self.patch_size)
        
        
        return patches

    # 打乱patches的顺序
    def shuffle_patches_vectorized(self, patches):
        n_patches = patches.shape[2]
        indices = np.arange(n_patches)
        np.random.shuffle(indices)
        
        shuffled_patches = patches[:, :, indices]
        return shuffled_patches, indices

    # 重建图像（打乱的）
    def reconstruct_shuffled_image_vectorized(self, shuffled_patches):
        '''
        patches: (number_of_patches, patch_size, patch_size)
        '''
        shuffled_patches = shuffled_patches.reshape(self.batch_size, self.num_anlges, self.n_h, self.n_w, self.patch_size, self.patch_size)
        shuffled_image = shuffled_patches.transpose(0,1, 2, 4, 3, 5).reshape(self.batch_size, self.num_anlges, self.image_h, self.image_w)
        
        
        return shuffled_image
    
    def shuffle_image(self, image):

        patches = self.split_image_into_patches_vectorized(image)
        shuffled_patches, indices = self.shuffle_patches_vectorized(patches)
        shuffled_image = self.reconstruct_shuffled_image_vectorized(shuffled_patches)

        return shuffled_image
