import numpy as np
import cv2

class Difference_of_Gaussian(object):
    def __init__(self, threshold):
        self.threshold = threshold
        self.sigma = 2**(1/4)
        self.num_octaves = 2
        self.num_DoG_images_per_octave = 4
        self.num_guassian_images_per_octave = self.num_DoG_images_per_octave + 1

    def get_keypoints(self, image):
        """
        Detect DoG keypoints from a grayscale image.

        Args:
            image (np.ndarray): Input grayscale image with shape (H, W) (np.float64).

        Returns:
            keypoints (np.ndarray): Array with shape (N, 2)
        """
        # TODO:
        gaussian_images = []
        dog_images = []

        # Step 1: Build Gaussian pyramid (2 octaves, 5 Gaussian images per octave)
        # - Use cv2.GaussianBlur(src, ksize=(0, 0), sigmaX=self.sigma**k).
        # - Octave 1 image shape: (H, W).
        # - Octave 2 base image: downsample octave 1's last image (sigma**4) by 2 using
        #   cv2.resize(..., interpolation=cv2.INTER_NEAREST),
        #   so shape becomes (H//2, W//2).
        first_octave = []
        first_octave.append(image)
        for i in range(1, self.num_guassian_images_per_octave):
            sigma_i = self.sigma ** i
            blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma_i)
            first_octave.append(blurred)
        gaussian_images.append(first_octave)

        DSImage = cv2.resize(first_octave[-1],
                            (image.shape[1] // 2, image.shape[0] // 2),
                            interpolation=cv2.INTER_NEAREST)

        second_octave = []
        second_octave.append(DSImage)
        for i in range(1, self.num_guassian_images_per_octave):
            sigma_i = self.sigma ** i
            blurred = cv2.GaussianBlur(DSImage, (0, 0), sigmaX=sigma_i)
            second_octave.append(blurred)
        gaussian_images.append(second_octave)    
            
        # Step 2: Build DoG pyramid (2 octaves, 4 DoG images per octave)
        # - For each octave, subtract adjacent Gaussian images:
        #   DoG_i = Gaussian_{i+1} - Gaussian_i.
        # - Use cv2.subtract(second_image, first_image).
        # - DoG image shape is the same as its corresponding Gaussian image.
        for octave_gaussians in gaussian_images:
            octave_dogs = []
            for i in range(len(octave_gaussians) - 1):
                dog = cv2.subtract(octave_gaussians[i + 1], octave_gaussians[i])
                octave_dogs.append(dog)
            dog_images.append(octave_dogs)

        # Step 3: Threshold and find 3D local extrema in DoG volume
        # - Ignore 1-pixel image border.
        # - For each valid pixel in DoG images 1,2 of each octave, compare against
        #   its 26 neighbors in a 3x3x3 neighborhood.
        # - Keep [y, x] as a keypoint if:
        #   (1) it is a local maximum or minimum (>= max or <= min), and
        #   (2) abs(DoG value) > self.threshold.
        # - Coordinates stored in keypoints must be in original image scale:
        #   octave 1 -> [y, x], octave 2 -> [2*y, 2*x].
        keypoints = []
        for octave_idx, octave_dogs in enumerate(dog_images):
            H, W = octave_dogs[0].shape
            for dog_idx in range(1, len(octave_dogs) - 1):
                dog_img = octave_dogs[dog_idx]
                for y in range(1, H - 1):
                    for x in range(1, W - 1):
                        val = dog_img[y, x]
                        if abs(val) < self.threshold:
                            continue
                        neighbors = []
                        for dz in [-1, 0, 1]:
                            for dy in [-1, 0, 1]:
                                for dx in [-1, 0, 1]:
                                    if dz == 0 and dy == 0 and dx == 0:
                                        continue
                                    neighbors.append(octave_dogs[dog_idx + dz][y + dy, x + dx])
                        if val >= max(neighbors) or val <= min(neighbors):
                            if octave_idx == 0:
                                keypoints.append([y, x])
                            else:
                                keypoints.append([2 * y, 2 * x])

        # Step 4: Remove duplicate keypoints
        # - Use np.unique(..., axis=0).
        # - Expected shape after this step: (N, 2).
        keypoints = np.unique(np.array(keypoints), axis=0)

        # Sort points using np.lexsort((col, row)) -> primary key col, secondary key row.
        keypoints = keypoints[np.lexsort((keypoints[:,1],keypoints[:,0]))]
        return keypoints