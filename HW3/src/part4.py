import numpy as np
import cv2
import random
from tqdm import tqdm
from utils import solve_homography, warping

random.seed(999)

def panorama(imgs):
    """
    Image stitching with estimated homograpy between consecutive
    :param imgs: list of images to be stitched
    :return: stitched panorama
    """
    h_max = max([x.shape[0] for x in imgs])
    w_max = sum([x.shape[1] for x in imgs])

    # create the final stitched canvas
    dst = np.zeros((h_max, w_max, imgs[0].shape[2]), dtype=np.uint8)
    dst[:imgs[0].shape[0], :imgs[0].shape[1]] = imgs[0]
    last_best_H = np.eye(3)
    out = None

    # for all images to be stitched:
    for idx in tqdm(range(len(imgs)-1)):
        im1 = imgs[idx]
        im2 = imgs[idx + 1]

        # TODO: 1.feature detection & matching
        orb = cv2.ORB_create()
        kp1, des1 = orb.detectAndCompute(im1, None)
        kp2, des2 = orb.detectAndCompute(im2, None)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)
        matches = sorted(matches, key = lambda x: x.distance)[:100]
        dst_pts = np.array([kp1[m.queryIdx].pt for m in matches])
        src_pts = np.array([kp2[m.trainIdx].pt for m in matches])

        # TODO: 2. apply RANSAC to choose best H
        threshold = 0.3
        num_iter = 3000
        ransac_sample_size = 4
        max_inliers = 0

        for _ in range(num_iter):
            idxs = random.sample(range(len(src_pts)), ransac_sample_size)
            H = solve_homography(src_pts[idxs], dst_pts[idxs])
            src_homo = np.concatenate((src_pts.T, np.ones((1, src_pts.shape[0]))), axis=0)
            proj = np.dot(H, src_homo).T
            proj = proj[:, :2] / proj[:, 2][:, None]
            distance = proj - dst_pts
            error = np.linalg.norm(distance, axis=1)
            inliers = (error < threshold).sum()

            if inliers > max_inliers:
                max_inliers = inliers
                best_H = H.copy()

        # TODO: 3. chain the homographies
        last_best_H = np.dot(last_best_H, best_H)

        # TODO: 4. apply warping
        out = warping(im2, dst, last_best_H, 0, h_max, 0, w_max, direction='b')

    return out 

if __name__ == "__main__":
    # ================== Part 4: Panorama ========================
    # TODO: change the number of frames to be stitched
    FRAME_NUM = 3
    imgs = [cv2.imread('../resource/frame{:d}.jpg'.format(x)) for x in range(1, FRAME_NUM + 1)]
    output4 = panorama(imgs)
    cv2.imwrite('output4.png', output4)