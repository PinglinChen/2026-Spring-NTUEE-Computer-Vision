import numpy as np
import cv2
import argparse
from DoG import Difference_of_Gaussian


def plot_keypoints(img_gray, keypoints, save_path):
    img = np.repeat(np.expand_dims(img_gray, axis = 2), 3, axis = 2)
    for y, x in keypoints:
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
    cv2.imwrite(save_path, img)

def main():
    parser = argparse.ArgumentParser(description='main function of Difference of Gaussian')
    parser.add_argument('--threshold', default=5.0, type=float, help='threshold value for feature selection')
    parser.add_argument('--image_path', default='./testdata/1.png', help='path to input image')
    args = parser.parse_args()

    print('Processing %s ...'%args.image_path)
    img = cv2.imread(args.image_path, 0).astype(np.float32)

    ### TODO ###
    DoG = Difference_of_Gaussian(args.threshold)

    gaussian_images = []

    first_octave = []
    first_octave.append(img)
    for i in range(1, DoG.num_guassian_images_per_octave):
        sigma_i = DoG.sigma ** i
        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma_i)
        first_octave.append(blurred)
    gaussian_images.append(first_octave)

    DSImage = cv2.resize(first_octave[-1],
                        (img.shape[1] // 2, img.shape[0] // 2),
                        interpolation=cv2.INTER_NEAREST)

    second_octave = []
    second_octave.append(DSImage)
    for i in range(1, DoG.num_guassian_images_per_octave):
        sigma_i = DoG.sigma ** i
        blurred = cv2.GaussianBlur(DSImage, (0, 0), sigmaX=sigma_i)
        second_octave.append(blurred)
    gaussian_images.append(second_octave)

    for octave_idx, octave_gaussians in enumerate(gaussian_images):
        for j in range(len(octave_gaussians)-1):
            dog = cv2.subtract(octave_gaussians[j+1], octave_gaussians[j])
            M, m = dog.max(), dog.min()
            norm = ((dog - m) * 255 / (M - m)).astype(np.uint8)
            cv2.imwrite(f'./DoG{octave_idx+1}-{j+1}.png', norm)

    img2 = cv2.imread('./testdata/2.png', 0).astype(np.float32)
    keypoints_2 = DoG.get_keypoints(img2)
    plot_keypoints(img2, keypoints_2, './Image_with_keypoints.png')


if __name__ == '__main__':
    main()