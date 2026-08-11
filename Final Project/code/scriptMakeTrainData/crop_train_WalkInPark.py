import numpy as np
import cv2
from tqdm import tqdm
from yuvProc import *

yuvFileListBaseOdd = ['../bitstream/base/odd_H2_WalkInPark_27_0_4.layer0.yuv', '../bitstream/base/odd_H2_WalkInPark_32_0_4.layer0.yuv', '../bitstream/base/odd_H2_WalkInPark_37_0_4.layer0.yuv', '../bitstream/base/odd_H2_WalkInPark_42_0_4.layer0.yuv']
yuvFileListEnhanceEven = ['../bitstream/enhance/even_H2_WalkInPark_27_0_4.layer1.yuv', '../bitstream/enhance/even_H2_WalkInPark_32_0_4.layer1.yuv', '../bitstream/enhance/even_H2_WalkInPark_37_0_4.layer1.yuv', '../bitstream/enhance/even_H2_WalkInPark_42_0_4.layer1.yuv']   # yuv files after processing, from best quality to worst quality
resultPathListBase = ['../bitstream/train/H2_WalkInPark/bl_27.yuv', '../bitstream/train/H2_WalkInPark/bl_32.yuv', '../bitstream/train/H2_WalkInPark/bl_37.yuv', '../bitstream/train/H2_WalkInPark/bl_42.yuv']
resultPathListEnhance = ['../bitstream/train/H2_WalkInPark/el_27', '../bitstream/train/H2_WalkInPark/el_32', '../bitstream/train/H2_WalkInPark/el_37', '../bitstream/train/H2_WalkInPark/el_42']

frameCount = 49
bytesPerPel = 2
N_FHD_patch = 64
N_4K_patch = 128

for j in range(4):
    yuvFileBaseOdd = yuvFileListBaseOdd[j]
    yuvFileEnhanceEven = yuvFileListEnhanceEven[j]
    resultPathBase = resultPathListBase[j]
    resultPathEnhance = resultPathListEnhance[j]

    for i in tqdm(range(frameCount)):
        frame = getOneFrame(yuvFileBaseOdd, 1920, 1080, bytesPerPel, i)
        frame_EL_prev = getOneFrame(yuvFileEnhanceEven, 3840, 2160, bytesPerPel, i)
        frame_EL_next = getOneFrame(yuvFileEnhanceEven, 3840, 2160, bytesPerPel, i+1)

        y = frame['y']
        u = frame['u']
        v = frame['v']
        y_EL_prev = frame_EL_prev['y']
        u_EL_prev = frame_EL_prev['u']
        v_EL_prev = frame_EL_prev['v']
        y_EL_next = frame_EL_next['y']
        u_EL_next = frame_EL_next['u']
        v_EL_next = frame_EL_next['v']

        y = np.reshape(y, (1080, 1920))
        u = np.reshape(u, (1080//2, 1920//2))
        v = np.reshape(v, (1080//2, 1920//2))
        y_EL_prev = np.reshape(y_EL_prev, (2160, 3840))
        u_EL_prev = np.reshape(u_EL_prev, (2160//2, 3840//2))
        v_EL_prev = np.reshape(v_EL_prev, (2160//2, 3840//2))
        y_EL_next = np.reshape(y_EL_next, (2160, 3840))
        u_EL_next = np.reshape(u_EL_next, (2160//2, 3840//2))
        v_EL_next = np.reshape(v_EL_next, (2160//2, 3840//2))
        
        # u = cv2.resize(u, (1920, 1080), interpolation=cv2.INTER_LANCZOS4)
        # v = cv2.resize(v, (1920, 1080), interpolation=cv2.INTER_LANCZOS4)

        # zero pad those last rows to form full-sized patch
        y = np.concat([y, np.zeros((8, 1920))])
        u = np.concat([u, np.zeros((4, 960))])
        v = np.concat([v, np.zeros((4, 960))])
        y_EL_prev = np.concat([y_EL_prev, np.zeros((16, 3840))])
        u_EL_prev = np.concat([u_EL_prev, np.zeros((8, 1920))])
        v_EL_prev = np.concat([v_EL_prev, np.zeros((8, 1920))])
        y_EL_next = np.concat([y_EL_next, np.zeros((16, 3840))])
        u_EL_next = np.concat([u_EL_next, np.zeros((8, 1920))])
        v_EL_next = np.concat([v_EL_next, np.zeros((8, 1920))])

        # construct frame data
        for patch_i in range(17):
            for patch_j in range(30):
                # base layer
                a = patch_i*N_FHD_patch
                b = patch_j*N_FHD_patch
                y_patch = y[a:a+N_FHD_patch,b:b+N_FHD_patch]
                u_patch = u[a//2:a//2+N_FHD_patch//2,b//2:b//2+N_FHD_patch//2]
                v_patch = v[a//2:a//2+N_FHD_patch//2,b//2:b//2+N_FHD_patch//2]
                y_patch = y_patch.reshape(-1)
                u_patch = u_patch.reshape(-1)
                v_patch = v_patch.reshape(-1)
                out_yuv = {'y': y_patch.astype(np.uint16), 'u': u_patch.astype(np.uint16), 'v': v_patch.astype(np.uint16)}
                saveOneFrameYUV(out_yuv, N_FHD_patch, N_FHD_patch, bytesPerPel, resultPathBase, appendToYUV=(False if i+patch_i+patch_j==0 else True))

                # enhance layer
                a = patch_i*N_4K_patch
                b = patch_j*N_4K_patch
                y_patch = y_EL_prev[a:a+N_4K_patch,b:b+N_4K_patch]
                u_patch = u_EL_prev[a//2:a//2+N_4K_patch//2,b//2:b//2+N_4K_patch//2]
                v_patch = v_EL_prev[a//2:a//2+N_4K_patch//2,b//2:b//2+N_4K_patch//2]
                y_patch = y_patch.reshape(-1)
                u_patch = u_patch.reshape(-1)
                v_patch = v_patch.reshape(-1)
                out_yuv = {'y': y_patch.astype(np.uint16), 'u': u_patch.astype(np.uint16), 'v': v_patch.astype(np.uint16)}
                saveOneFrameYUV(out_yuv, N_4K_patch, N_4K_patch, bytesPerPel, resultPathEnhance+'_prev.yuv', appendToYUV=(False if i+patch_i+patch_j==0 else True))
                
                y_patch = y_EL_next[a:a+N_4K_patch,b:b+N_4K_patch]
                u_patch = u_EL_next[a//2:a//2+N_4K_patch//2,b//2:b//2+N_4K_patch//2]
                v_patch = v_EL_next[a//2:a//2+N_4K_patch//2,b//2:b//2+N_4K_patch//2]
                y_patch = y_patch.reshape(-1)
                u_patch = u_patch.reshape(-1)
                v_patch = v_patch.reshape(-1)
                out_yuv = {'y': y_patch.astype(np.uint16), 'u': u_patch.astype(np.uint16), 'v': v_patch.astype(np.uint16)}
                saveOneFrameYUV(out_yuv, N_4K_patch, N_4K_patch, bytesPerPel, resultPathEnhance+'_next.yuv', appendToYUV=(False if i+patch_i+patch_j==0 else True))
                