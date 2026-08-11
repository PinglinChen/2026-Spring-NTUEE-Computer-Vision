import torch
import torch.nn as nn

class SRCNN(nn.Module):
    def __init__(self):
        super(SRCNN, self).__init__()
        print("Using SRCNN model")
        self.y_net = nn.Sequential( # ~ 65k MAC
            nn.Conv2d(3, 64, kernel_size = 5, padding = 2), # 4800
            nn.LeakyReLU(),
            nn.Conv2d(64, 64, kernel_size = 3, padding = 1), # 36864
            nn.LeakyReLU(),

            nn.Conv2d(64, 32, kernel_size = 3, padding = 1), # 18432
            nn.LeakyReLU(),

            nn.Conv2d(32, 16, kernel_size = 3, padding = 1), # 4608
            nn.LeakyReLU(),

            nn.Conv2d(16, 1, kernel_size = 1, padding = 0),
        )

        self.uv_net = nn.Sequential( # ~33k MAC
            nn.Conv2d(6, 64, kernel_size = 5, padding = 2), # 9600
            nn.LeakyReLU(),

            nn.Conv2d(64, 32, kernel_size = 3, padding = 1), # 18432
            nn.LeakyReLU(),

            nn.Conv2d(32, 16, kernel_size = 3, padding = 1), # 4608
            nn.LeakyReLU(),

            nn.Conv2d(16, 2, kernel_size = 1, padding = 0), # 32
        )

    def forward(self, y, y_prev, y_next, u, u_prev, u_next, v, v_prev, v_next):
        y = torch.cat((y, y_prev, y_next), dim=1)
        uv = torch.cat((u, v, u_prev, v_prev, u_next, v_next), dim=1)
        y = self.y_net(y)
        uv = self.uv_net(uv)
        u, v = torch.split(uv, 1, dim=1) # [N, 2, size_x, size_y] to 2*[N, 1, size_x, size_y]
        return y, u, v

class ESPCN(nn.Module):
    def __init__(self):
        super(ESPCN, self).__init__()
        print("Using ESPCN model")

        self.unshuffle = nn.PixelUnshuffle(2)

        self.y_net = nn.Sequential( # ~ 65k MAC
            nn.Conv2d(9, 64, kernel_size = 5, padding = 2), # 14400
            nn.LeakyReLU(),
            nn.Conv2d(64, 64, kernel_size = 3, padding = 1), # 36864
            nn.LeakyReLU(),
            nn.Conv2d(64, 64, kernel_size = 3, padding = 1), # 36864
            nn.LeakyReLU(),
            nn.Conv2d(64, 64, kernel_size = 3, padding = 1), # 36864
            nn.LeakyReLU(),

            nn.Conv2d(64, 32, kernel_size = 3, padding = 1), # 18432
            nn.LeakyReLU(),
            nn.Conv2d(32, 32, kernel_size = 3, padding = 1), # 9216
            nn.LeakyReLU(),
            nn.Conv2d(32, 32, kernel_size = 3, padding = 1), # 9216
            nn.LeakyReLU(),


            nn.Conv2d(32, 16, kernel_size = 3, padding = 1), # 4608
            nn.LeakyReLU(),

            nn.PixelShuffle(2),

            nn.Conv2d(4, 1, kernel_size = 1, padding = 0),
        )

        self.uv_net = nn.Sequential( # ~33k MAC
            nn.Conv2d(18, 64, kernel_size = 5, padding = 2), # 28800
            nn.LeakyReLU(),
            nn.Conv2d(64, 64, kernel_size = 3, padding = 1), # 36864
            nn.LeakyReLU(),
            nn.Conv2d(64, 64, kernel_size = 3, padding = 1), # 36864
            nn.LeakyReLU(),
            nn.Conv2d(64, 64, kernel_size = 3, padding = 1), # 36864
            nn.LeakyReLU(),

            nn.Conv2d(64, 32, kernel_size = 3, padding = 1), # 18432
            nn.LeakyReLU(),
            nn.Conv2d(32, 32, kernel_size = 3, padding = 1), # 9216
            nn.LeakyReLU(),
            nn.Conv2d(32, 32, kernel_size = 3, padding = 1), # 9216
            nn.LeakyReLU(),

            nn.Conv2d(32, 16, kernel_size = 3, padding = 1), # 4608
            nn.LeakyReLU(),

            nn.PixelShuffle(2),

            nn.Conv2d(4, 2, kernel_size = 1, padding = 0),
        )

    def forward(self, y, y_prev, y_next, u, u_prev, u_next, v, v_prev, v_next):
        y_prev = self.unshuffle(y_prev) # [N, 1, x, y] -> [N, 4, x/2, y/2]
        y_next = self.unshuffle(y_next)
        u_prev = self.unshuffle(u_prev)
        u_next = self.unshuffle(u_next)
        v_prev = self.unshuffle(v_prev)
        v_next = self.unshuffle(v_next)

        y = torch.cat((y, y_prev, y_next), dim=1) # ([N, 1, x/2, y/2], [N, 4, x/2, y/2], [N, 4, x/2, y/2]) -> [N, 9, x/2, y/2]
        u = torch.cat((u, v, u_prev, v_prev, u_next, v_next), dim=1) # [N, 18, x/2, y/2]

        y = self.y_net(y)
        u = self.uv_net(u)
        u, v = torch.split(u, 1, dim=1) # [N, 2, x, y] to 2*[N, 1, x, y]
        return y, u, v