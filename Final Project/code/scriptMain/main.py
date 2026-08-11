import numpy as np
import cv2
from tqdm import tqdm
import torch
import torchvision.transforms as transforms

from yuvProc import *
from model import ESPCN, SRCNN

yuvFileListBaseOdd = ['../bitstream/base/odd_H2_H3_AMS05_27_0_5.layer0.yuv', '../bitstream/base/odd_H2_H3_AMS05_32_0_5.layer0.yuv', '../bitstream/base/odd_H2_H3_AMS05_37_0_5.layer0.yuv', '../bitstream/base/odd_H2_H3_AMS05_42_0_5.layer0.yuv',
                      '../bitstream/base/odd_H2_WalkInPark_27_0_4.layer0.yuv', '../bitstream/base/odd_H2_WalkInPark_32_0_4.layer0.yuv', '../bitstream/base/odd_H2_WalkInPark_37_0_4.layer0.yuv', '../bitstream/base/odd_H2_WalkInPark_42_0_4.layer0.yuv',
                      '../bitstream/base/odd_Procession_25_0_4.layer0.yuv', '../bitstream/base/odd_Procession_30_0_4.layer0.yuv', '../bitstream/base/odd_Procession_35_0_4.layer0.yuv', '../bitstream/base/odd_Procession_40_0_4.layer0.yuv',
                      '../bitstream/base/odd_ZombieClimbing2_27_0_4.layer0.yuv', '../bitstream/base/odd_ZombieClimbing2_32_0_4.layer0.yuv', '../bitstream/base/odd_ZombieClimbing2_37_0_4.layer0.yuv', '../bitstream/base/odd_ZombieClimbing2_42_0_4.layer0.yuv']
yuvFileListEnhanceEven = ['../bitstream/enhance/even_H2_H3_AMS05_27_0_5.layer1.yuv', '../bitstream/enhance/even_H2_H3_AMS05_32_0_5.layer1.yuv', '../bitstream/enhance/even_H2_H3_AMS05_37_0_5.layer1.yuv', '../bitstream/enhance/even_H2_H3_AMS05_42_0_5.layer1.yuv',
                          '../bitstream/enhance/even_H2_WalkInPark_27_0_4.layer1.yuv', '../bitstream/enhance/even_H2_WalkInPark_32_0_4.layer1.yuv', '../bitstream/enhance/even_H2_WalkInPark_37_0_4.layer1.yuv', '../bitstream/enhance/even_H2_WalkInPark_42_0_4.layer1.yuv',
                          '../bitstream/enhance/even_Procession_25_0_4.layer1.yuv', '../bitstream/enhance/even_Procession_30_0_4.layer1.yuv', '../bitstream/enhance/even_Procession_35_0_4.layer1.yuv', '../bitstream/enhance/even_Procession_40_0_4.layer1.yuv',
                          '../bitstream/enhance/even_ZombieClimbing2_27_0_4.layer1.yuv', '../bitstream/enhance/even_ZombieClimbing2_32_0_4.layer1.yuv', '../bitstream/enhance/even_ZombieClimbing2_37_0_4.layer1.yuv', '../bitstream/enhance/even_ZombieClimbing2_42_0_4.layer1.yuv']
resultPathList = ['../result/odd_H2_H3_AMS05_27_0_5_res.yuv', '../result/odd_H2_H3_AMS05_32_0_5_res.yuv', '../result/odd_H2_H3_AMS05_37_0_5_res.yuv', '../result/odd_H2_H3_AMS05_42_0_5_res.yuv',
                  '../result/odd_H2_WalkInPark_27_0_4_res.yuv', '../result/odd_H2_WalkInPark_32_0_4_res.yuv', '../result/odd_H2_WalkInPark_37_0_4_res.yuv', '../result/odd_H2_WalkInPark_42_0_4_res.yuv',
                  '../result/odd_Procession_25_0_4_res.yuv', '../result/odd_Procession_30_0_4_res.yuv', '../result/odd_Procession_35_0_4_res.yuv', '../result/odd_Procession_40_0_4_res.yuv',
                  '../result/odd_ZombieClimbing2_27_0_4_res.yuv', '../result/odd_ZombieClimbing2_32_0_4_res.yuv', '../result/odd_ZombieClimbing2_37_0_4_res.yuv', '../result/odd_ZombieClimbing2_42_0_4_res.yuv']

frameCount = 49
bytesPerPel = 2

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# device = torch.device('cpu')
print('Device:', device)

model = SRCNN().to(device)
model.load_state_dict(torch.load('./model/model_best.pth'))

for j in range(16):
    yuvFileBaseOdd = yuvFileListBaseOdd[j]
    yuvFileEnhanceEven = yuvFileListEnhanceEven[j]
    resultPath = resultPathList[j]

    frame_EL_next = getOneFrame(yuvFileEnhanceEven, 3840, 2160, bytesPerPel, 0)
    for i in tqdm(range(frameCount)):
        frame = getOneFrame(yuvFileBaseOdd, 1920, 1080, bytesPerPel, i)
        frame_EL_prev = frame_EL_next
        frame_EL_next = getOneFrame(yuvFileEnhanceEven, 3840, 2160, bytesPerPel, i+1)

        y = (frame['y'].reshape((1080, 1920))/1023).astype(np.float32)
        u = (frame['u'].reshape((1080//2, 1920//2))/1023).astype(np.float32)
        v = (frame['v'].reshape((1080//2, 1920//2))/1023).astype(np.float32)
        y_EL_prev = (frame_EL_prev['y'].reshape((2160, 3840))/1023).astype(np.float32)
        u_EL_prev = (frame_EL_prev['u'].reshape((2160//2, 3840//2))/1023).astype(np.float32)
        v_EL_prev = (frame_EL_prev['v'].reshape((2160//2, 3840//2))/1023).astype(np.float32)
        y_EL_next = (frame_EL_next['y'].reshape((2160, 3840))/1023).astype(np.float32)
        u_EL_next = (frame_EL_next['u'].reshape((2160//2, 3840//2))/1023).astype(np.float32)
        v_EL_next = (frame_EL_next['v'].reshape((2160//2, 3840//2))/1023).astype(np.float32)

        y = cv2.resize(y, (3840, 2160), interpolation=cv2.INTER_LANCZOS4)
        u = cv2.resize(u, (3840//2, 2160//2), interpolation=cv2.INTER_LANCZOS4)
        v = cv2.resize(v, (3840//2, 2160//2), interpolation=cv2.INTER_LANCZOS4)

        # model inference
        t = transforms.ToTensor()
        y = t(y).to(device).unsqueeze(0)
        u = t(u).to(device).unsqueeze(0)
        v = t(v).to(device).unsqueeze(0)
        y_EL_prev = t(y_EL_prev).to(device).unsqueeze(0)
        u_EL_prev = t(u_EL_prev).to(device).unsqueeze(0)
        v_EL_prev = t(v_EL_prev).to(device).unsqueeze(0)
        y_EL_next = t(y_EL_next).to(device).unsqueeze(0)
        u_EL_next = t(u_EL_next).to(device).unsqueeze(0)
        v_EL_next = t(v_EL_next).to(device).unsqueeze(0)
        y, u, v = model(y, y_EL_prev, y_EL_next, u, u_EL_prev, u_EL_next, v, v_EL_prev, v_EL_next)

        y = y[0,0,:,:].detach().cpu().numpy()*1023
        u = u[0,0,:,:].detach().cpu().numpy()*1023
        v = v[0,0,:,:].detach().cpu().numpy()*1023

        y = np.clip(y, 0, 1023).reshape(-1)
        u = np.clip(u, 0, 1023).reshape(-1)
        v = np.clip(v, 0, 1023).reshape(-1)

        out_yuv = {'y': y.astype(np.uint16), 'u': u.astype(np.uint16), 'v': v.astype(np.uint16)}
        saveOneFrameYUV(out_yuv, 3840, 2160, bytesPerPel, resultPath, appendToYUV=(False if i==0 else True))