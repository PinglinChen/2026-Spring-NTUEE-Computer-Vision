import os
import torch
import torchvision.transforms as transforms
from torch.utils.data.dataset import Dataset
from torch.utils.data import DataLoader, random_split, ConcatDataset
from PIL import Image
import matplotlib.pyplot as plt
import cv2
from yuvProc import *

yuvFileBaseList = ['../bitstream/train/H2_H3_AMS05/bl_42.yuv', '../bitstream/train/H2_WalkInPark/bl_32.yuv', '../bitstream/train/Procession/bl_35.yuv', '../bitstream/train/ZombieClimbing2/bl_27.yuv']
yuvFileEnhancePrevList = ['../bitstream/train/H2_H3_AMS05/el_42_prev.yuv', '../bitstream/train/H2_WalkInPark/el_32_prev.yuv', '../bitstream/train/Procession/el_35_prev.yuv', '../bitstream/train/ZombieClimbing2/el_27_prev.yuv']
yuvFileEnhanceNextList = ['../bitstream/train/H2_H3_AMS05/el_42_next.yuv', '../bitstream/train/H2_WalkInPark/el_32_next.yuv', '../bitstream/train/Procession/el_35_next.yuv', '../bitstream/train/ZombieClimbing2/el_27_next.yuv']
yuvFileOrgList = ['../bitstream/train/H2_H3_AMS05/org.yuv', '../bitstream/train/H2_WalkInPark/org.yuv', '../bitstream/train/Procession/org.yuv', '../bitstream/train/ZombieClimbing2/org.yuv']

frameCount = 49
bytesPerPel = 2
N_FHD_patch = 64
N_4K_patch = 128

def get_dataloader(batch_size: int = 1):
    '''
    - Returns:
        - dataloader: torch.utils.data.DataLoader
    '''

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    dataset = TripletDataset(
        base_dir = yuvFileBaseList[0],
        en_prev_dir = yuvFileEnhancePrevList[0],
        en_next_dir = yuvFileEnhanceNextList[0],
        org_dir = yuvFileOrgList[0],
        transform=transform)
    train_set, val_set = random_split(dataset, [23000, 1990], generator=torch.Generator().manual_seed(111))
    for i in range(1,4):
        dataset = TripletDataset(
            base_dir = yuvFileBaseList[i],
            en_prev_dir = yuvFileEnhancePrevList[i],
            en_next_dir = yuvFileEnhanceNextList[i],
            org_dir = yuvFileOrgList[i],
            transform=transform)
        t, v = random_split(dataset, [23000, 1990], generator=torch.Generator().manual_seed(111+222*i))
        train_set = ConcatDataset([train_set, t])
        val_set = ConcatDataset([val_set, v])

    dataset = VimeoDataset('../bitstream/train/Vimeo/', transform=transform)
    t, v = random_split(dataset, [40000, 8000], generator=torch.Generator().manual_seed(777))
    train_set = ConcatDataset([train_set, t])
    val_set = ConcatDataset([val_set, v])

    train_loader = DataLoader(train_set,
                            batch_size=batch_size,
                            shuffle=True,
                            num_workers=4,
                            pin_memory=True)
    
    val_loader = DataLoader(val_set,
                            batch_size=batch_size,
                            shuffle=False,
                            num_workers=4,
                            pin_memory=True)

    return train_loader, val_loader

class TripletDataset(Dataset):
    def __init__(self, base_dir, en_prev_dir, en_next_dir, org_dir, transform=None):
        super(TripletDataset).__init__()
        self.base_dir = base_dir
        self.en_prev_dir = en_prev_dir
        self.en_next_dir = en_next_dir
        self.org_dir = org_dir
        self.transform = transform

    def __len__(self):
        return 24990
    
    def __getitem__(self, index):
        frame = getOneFrame(self.base_dir, N_FHD_patch, N_FHD_patch, bytesPerPel, index)
        frame_EL_prev = getOneFrame(self.en_prev_dir, N_4K_patch, N_4K_patch, bytesPerPel, index)
        frame_EL_next = getOneFrame(self.en_next_dir, N_4K_patch, N_4K_patch, bytesPerPel, index)
        frame_golden = getOneFrame(self.org_dir, N_4K_patch, N_4K_patch, bytesPerPel, index)

        y = (frame['y'].reshape((N_FHD_patch, N_FHD_patch))/1023).astype(np.float32)
        u = (frame['u'].reshape((N_FHD_patch//2, N_FHD_patch//2))/1023).astype(np.float32)
        v = (frame['v'].reshape((N_FHD_patch//2, N_FHD_patch//2))/1023).astype(np.float32)
        y_EL_prev = (frame_EL_prev['y'].reshape((N_4K_patch, N_4K_patch))/1023).astype(np.float32)
        u_EL_prev = (frame_EL_prev['u'].reshape((N_4K_patch//2, N_4K_patch//2))/1023).astype(np.float32)
        v_EL_prev = (frame_EL_prev['v'].reshape((N_4K_patch//2, N_4K_patch//2))/1023).astype(np.float32)
        y_EL_next = (frame_EL_next['y'].reshape((N_4K_patch, N_4K_patch))/1023).astype(np.float32)
        u_EL_next = (frame_EL_next['u'].reshape((N_4K_patch//2, N_4K_patch//2))/1023).astype(np.float32)
        v_EL_next = (frame_EL_next['v'].reshape((N_4K_patch//2, N_4K_patch//2))/1023).astype(np.float32)
        y_golden = (frame_golden['y'].reshape((N_4K_patch, N_4K_patch))/1023).astype(np.float32)
        u_golden = (frame_golden['u'].reshape((N_4K_patch//2, N_4K_patch//2))/1023).astype(np.float32)
        v_golden = (frame_golden['v'].reshape((N_4K_patch//2, N_4K_patch//2))/1023).astype(np.float32)

        y = cv2.resize(y, (N_4K_patch, N_4K_patch), interpolation=cv2.INTER_LANCZOS4)
        u = cv2.resize(u, (N_4K_patch//2, N_4K_patch//2), interpolation=cv2.INTER_LANCZOS4)
        v = cv2.resize(v, (N_4K_patch//2, N_4K_patch//2), interpolation=cv2.INTER_LANCZOS4)

        # if (index == 10):
        #     print(y.shape, y_golden.shape)
        #     plt.imshow(y, cmap='gray')
        #     plt.show()
        #     print('test')
        #     plt.imshow(y_golden, cmap='gray')
        #     plt.show()

        if self.transform is not None:
            y = self.transform(y)
            u = self.transform(u)
            v = self.transform(v)
            y_EL_prev = self.transform(y_EL_prev)
            u_EL_prev = self.transform(u_EL_prev)
            v_EL_prev = self.transform(v_EL_prev)
            y_EL_next = self.transform(y_EL_next)
            u_EL_next = self.transform(u_EL_next)
            v_EL_next = self.transform(v_EL_next)
            y_golden = self.transform(y_golden)
            u_golden = self.transform(u_golden)
            v_golden = self.transform(v_golden)
        
        # print(y.shape)

        return {'y': y,
                'u': u,
                'v': v,
                'y_prev': y_EL_prev,
                'u_prev': u_EL_prev,
                'v_prev': v_EL_prev,
                'y_next': y_EL_next,
                'u_next': u_EL_next,
                'v_next': v_EL_next,
                'y_golden': y_golden,
                'u_golden': u_golden,
                'v_golden': v_golden}
    

class VimeoDataset(Dataset):
    def __init__(self, base_dir, transform=None):
        super(VimeoDataset).__init__()
        self.base_dir = base_dir
        self.transform = transform

    def __len__(self):
        return 48000
    
    def __getitem__(self, index):
        patch_i = index%2
        patch_j = index//2%3
        seq_i = index//6%1000
        seq_j = index//6000

        path = self.base_dir + f'{seq_j+1}/{seq_i+1:04d}/'

        frame = cv2.imread(path+'im2.png') #[256, 448, 3]
        frame_prev = cv2.imread(path+'im1.png')
        frame_next = cv2.imread(path+'im3.png')

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
        frame_prev = cv2.cvtColor(frame_prev, cv2.COLOR_BGR2YUV)
        frame_next = cv2.cvtColor(frame_next, cv2.COLOR_BGR2YUV)

        frame = frame[patch_i*N_4K_patch: (patch_i+1)*N_4K_patch, patch_j*N_4K_patch:(patch_j+1)*N_4K_patch, :]
        frame_prev = frame_prev[patch_i*N_4K_patch: (patch_i+1)*N_4K_patch, patch_j*N_4K_patch:(patch_j+1)*N_4K_patch, :]
        frame_next = frame_next[patch_i*N_4K_patch: (patch_i+1)*N_4K_patch, patch_j*N_4K_patch:(patch_j+1)*N_4K_patch, :]

        frame = frame.astype(np.float32)/255
        frame_prev = frame_prev.astype(np.float32)/255
        frame_next = frame_next.astype(np.float32)/255

        y = frame[::2,::2,0]
        u = frame[::4,::4,1]
        v = frame[::4,::4,2]
        y_EL_prev = frame_prev[:,:,0]
        u_EL_prev = frame_prev[::2,::2,1]
        v_EL_prev = frame_prev[::2,::2,2]
        y_EL_next = frame_next[:,:,0]
        u_EL_next = frame_next[::2,::2,1]
        v_EL_next = frame_next[::2,::2,2]
        y_golden = frame[:,:,0]
        u_golden = frame[::2,::2,1]
        v_golden = frame[::2,::2,2]

        y = cv2.resize(y, (N_4K_patch, N_4K_patch), interpolation=cv2.INTER_LANCZOS4)
        u = cv2.resize(u, (N_4K_patch//2, N_4K_patch//2), interpolation=cv2.INTER_LANCZOS4)
        v = cv2.resize(v, (N_4K_patch//2, N_4K_patch//2), interpolation=cv2.INTER_LANCZOS4)

        # if (index == 10):
        #     print(y.shape, y_golden.shape)
        #     plt.imshow(y, cmap='gray')
        #     plt.show()
        #     print('test')
        #     plt.imshow(y_golden, cmap='gray')
        #     plt.show()

        if self.transform is not None:
            y = self.transform(y)
            u = self.transform(u)
            v = self.transform(v)
            y_EL_prev = self.transform(y_EL_prev)
            u_EL_prev = self.transform(u_EL_prev)
            v_EL_prev = self.transform(v_EL_prev)
            y_EL_next = self.transform(y_EL_next)
            u_EL_next = self.transform(u_EL_next)
            v_EL_next = self.transform(v_EL_next)
            y_golden = self.transform(y_golden)
            u_golden = self.transform(u_golden)
            v_golden = self.transform(v_golden)

        return {'y': y,
                'u': u,
                'v': v,
                'y_prev': y_EL_prev,
                'u_prev': u_EL_prev,
                'v_prev': v_EL_prev,
                'y_next': y_EL_next,
                'u_next': u_EL_next,
                'v_next': v_EL_next,
                'y_golden': y_golden,
                'u_golden': u_golden,
                'v_golden': v_golden}