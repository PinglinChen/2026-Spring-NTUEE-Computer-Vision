import numpy as np
import cv2
from tqdm import tqdm
from yuvProc import *

yuvFileOrgList = ['../orgYUV/odd_H2_H3_AMS05_3840x2160_10bit_420_HLG.yuv', '../orgYUV/odd_H2_WalkInPark_3840x2160_10_60fps_HLG.yuv', '../orgYUV/odd_Procession_3840x2160_60fps_10bit_420.yuv', '../orgYUV/odd_Zombie-Climbing2_3840x2160_24fps_10bit_420.yuv']
resultPathList = ['../bitstream/train/H2_H3_AMS05/org.yuv', '../bitstream/train/H2_WalkInPark/org.yuv', '../bitstream/train/Procession/org.yuv', '../bitstream/train/ZombieClimbing2/org.yuv']

frameCount = 49
bytesPerPel = 2
N_FHD_patch = 64
N_4K_patch = 128

for j in range(4):
    for i in tqdm(range(frameCount)):
        yuvFileOrg = yuvFileOrgList[j]
        resultPath = resultPathList[j] 
        
        frame = getOneFrame(yuvFileOrg, 3840, 2160, bytesPerPel, i)

        y_org = frame['y']
        u_org = frame['u']
        v_org = frame['v']

        y_org = np.reshape(y_org, (2160, 3840))
        u_org = np.reshape(u_org, (2160//2, 3840//2))
        v_org = np.reshape(v_org, (2160//2, 3840//2))
        
        # u = cv2.resize(u, (1920, 1080), interpolation=cv2.INTER_LANCZOS4)
        # v = cv2.resize(v, (1920, 1080), interpolation=cv2.INTER_LANCZOS4)

        # zero pad those last rows to form full-sized patch
        y_org = np.concat([y_org, np.zeros((16, 3840))])
        u_org = np.concat([u_org, np.zeros((8, 1920))])
        v_org = np.concat([v_org, np.zeros((8, 1920))])

        # construct frame data
        for patch_i in range(17):
            for patch_j in range(30):
                a = patch_i*N_4K_patch
                b = patch_j*N_4K_patch
                y_patch = y_org[a:a+N_4K_patch,b:b+N_4K_patch]
                u_patch = u_org[a//2:a//2+N_4K_patch//2,b//2:b//2+N_4K_patch//2]
                v_patch = v_org[a//2:a//2+N_4K_patch//2,b//2:b//2+N_4K_patch//2]
                y_patch = y_patch.reshape(-1)
                u_patch = u_patch.reshape(-1)
                v_patch = v_patch.reshape(-1)
                out_yuv = {'y': y_patch.astype(np.uint16), 'u': u_patch.astype(np.uint16), 'v': v_patch.astype(np.uint16)}
                saveOneFrameYUV(out_yuv, N_4K_patch, N_4K_patch, bytesPerPel, resultPath, appendToYUV=(False if i+patch_i+patch_j==0 else True))