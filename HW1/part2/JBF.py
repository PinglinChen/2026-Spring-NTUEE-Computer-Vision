import numpy as np
import cv2

class Joint_bilateral_filter(object):
    def __init__(self, sigma_s, sigma_r):
        self.sigma_r = sigma_r
        self.sigma_s = sigma_s
        self.wndw_size = 6*sigma_s+1
        self.pad_w = 3*sigma_s
    
    def joint_bilateral_filter(self, img, guidance):
        """
        Parameters
        ----------
        img : ndarray
            The image to be filtered.

        guidance : ndarray
            The guidance image used to compute range weights.
            It can be either:
              - grayscale: shape (H, W)
              - color:     shape (H, W, C)

        Returns
        -------
        output : ndarray
            The filtered result with the same shape as img.
        """
        BORDER_TYPE = cv2.BORDER_REFLECT
        padded_img = cv2.copyMakeBorder(img, self.pad_w, self.pad_w, self.pad_w, self.pad_w, BORDER_TYPE).astype(np.int32)
        padded_guidance = cv2.copyMakeBorder(guidance, self.pad_w, self.pad_w, self.pad_w, self.pad_w, BORDER_TYPE).astype(np.int32)

        ### TODO ###
        # Note: Pixel values should be normalized to [0, 1] (divided by 255) to construct range kernel.
        h, w = img.shape[:2]
        gs_lut = np.exp(-(np.arange(self.pad_w+1)**2) / (2 * self.sigma_s**2))
        gr_lut = np.exp(-(np.arange(256) / 255)**2 / (2 * self.sigma_r**2))
        weighted_sum = np.zeros_like(img, dtype=np.float64)
        total_weight = np.zeros_like(img, dtype=np.float64)

        for x in range(-self.pad_w, self.pad_w+1):
            for y in range(-self.pad_w, self.pad_w+1):
                gs = gs_lut[np.abs(x)] * gs_lut[np.abs(y)]
                neighbor_guid = padded_guidance[self.pad_w+y : self.pad_w+y+h, self.pad_w+x : self.pad_w+x+w]
        
                diff_idx = np.abs(neighbor_guid - guidance).astype(np.int32)
                rw_all_channels = gr_lut[diff_idx]
                gr = np.prod(rw_all_channels, axis=2) if guidance.ndim == 3 else rw_all_channels

                prod = gs * gr
                neighbor_img = padded_img[self.pad_w+y : self.pad_w+y+h, self.pad_w+x : self.pad_w+x+w]
                if img.ndim == 3:
                    for channel in range(img.shape[2]):
                        weighted_sum[:, :, channel] += neighbor_img[:, :, channel] * prod
                        total_weight[:, :, channel] += prod
                else:
                    weighted_sum += neighbor_img * prod
                    total_weight += prod
        output = weighted_sum / total_weight
        return np.clip(output, 0, 255).astype(np.uint8)