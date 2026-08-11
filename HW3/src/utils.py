import numpy as np

def solve_homography(u, v):
    """
    This function should return a 3-by-3 homography matrix,
    u, v are N-by-2 matrices, representing N corresponding points for v = T(u)
    :param u: N-by-2 source pixel location matrices
    :param v: N-by-2 destination pixel location matrices
    :return:
    """
    N = u.shape[0]
    H = None

    if v.shape[0] is not N:
        print('u and v should have the same size')
        return None
    if N < 4:
        print('At least 4 points should be given')

    # TODO: 1.forming A
    A = []
    for i in range(N):
        x, y = u[i]
        xp, yp = v[i]
        A.append([x, y, 1, 0, 0, 0, -x * xp, -y * xp, -xp])
        A.append([0, 0, 0, x, y, 1, -x * yp, -y * yp, -yp])
    A = np.array(A)

    # TODO: 2.solve H with A
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    H = H / H[2, 2]
    return H


def warping(src, dst, H, ymin, ymax, xmin, xmax, direction='b'):
    """
    Perform forward/backward warpping without for loops. i.e.
    for all pixels in src(xmin~xmax, ymin~ymax),  warp to destination
          (xmin=0,ymin=0)  source                       destination
                         |--------|              |------------------------|
                         |        |              |                        |
                         |        |     warp     |                        |
    forward warp         |        |  --------->  |                        |
                         |        |              |                        |
                         |--------|              |------------------------|
                                 (xmax=w,ymax=h)

    for all pixels in dst(xmin~xmax, ymin~ymax),  sample from source
                            source                       destination
                         |--------|              |------------------------|
                         |        |              | (xmin,ymin)            |
                         |        |     warp     |           |--|         |
    backward warp        |        |  <---------  |           |__|         |
                         |        |              |             (xmax,ymax)|
                         |--------|              |------------------------|

    :param src: source image
    :param dst: destination output image
    :param H:
    :param ymin: lower vertical bound of the destination(source, if forward warp) pixel coordinate
    :param ymax: upper vertical bound of the destination(source, if forward warp) pixel coordinate
    :param xmin: lower horizontal bound of the destination(source, if forward warp) pixel coordinate
    :param xmax: upper horizontal bound of the destination(source, if forward warp) pixel coordinate
    :param direction: indicates backward warping or forward warping
    :return: destination output image
    """

    h_src, w_src, ch = src.shape
    h_dst, w_dst, ch = dst.shape
    H_inv = np.linalg.inv(H)

    # TODO: 1.meshgrid the (x,y) coordinate pairs
    xx, yy = np.meshgrid(np.arange(xmin, xmax), np.arange(ymin, ymax))

    # TODO: 2.reshape the destination pixels as N x 3 homogeneous coordinate
    coords = np.concatenate(([xx.flatten()], [yy.flatten()], [np.ones((xmax - xmin) * (ymax - ymin))]), axis=0)

    if direction == 'b':
        # TODO: 3.apply H_inv to the destination pixels and retrieve (u,v) pixels, then reshape to (ymax-ymin),(xmax-xmin)
        V = np.dot(H_inv, coords)
        V = (V / V[2])
        Vx, Vy = V[0].reshape(ymax-ymin, xmax-xmin), V[1].reshape(ymax-ymin, xmax-xmin)

        # TODO: 4.calculate the mask of the transformed coordinate (should not exceed the boundaries of source image)
        mask = (Vx >= 0) & (Vx < w_src - 1) & (Vy >= 0) & (Vy < h_src - 1)

        # TODO: 5.sample the source image with the masked and reshaped transformed coordinates
        Vx_masked, Vy_masked = Vx[mask], Vy[mask]
        Vx_mi, Vy_mi = np.floor(Vx_masked).astype(int), np.floor(Vy_masked).astype(int)
        Vx_mi1, Vy_mi1 = np.clip(Vx_mi + 1, 0, w_src - 1), np.clip(Vy_mi + 1, 0, h_src - 1)
        dX = (Vx_masked - Vx_mi).reshape(-1, 1)
        dY = (Vy_masked - Vy_mi).reshape(-1, 1)

        top = (1 - dX) * src[Vy_mi, Vx_mi] + dX * src[Vy_mi, Vx_mi1]
        bottom = (1 - dX) * src[Vy_mi1, Vx_mi] + dX * src[Vy_mi1, Vx_mi1]
        p = np.zeros((h_src, w_src, ch))
        p[Vy_mi, Vx_mi] += (1 - dY) * top + dY * bottom

        # TODO: 6. assign to destination image with proper masking
        dst[ymin:ymax, xmin:xmax][mask] = p[Vy_mi, Vx_mi]

    elif direction == 'f':
        # TODO: 3.apply H to the source pixels and retrieve (u,v) pixels, then reshape to (ymax-ymin),(xmax-xmin)
        V = np.dot(H, coords)
        V = V / V[2]
        Vx, Vy = V[0].reshape(ymax-ymin, xmax-xmin), V[1].reshape(ymax-ymin, xmax-xmin)

        # TODO: 4.calculate the mask of the transformed coordinate (should not exceed the boundaries of destination image)
        mask = (Vx >= 0) & (Vx < w_dst) & (Vy >= 0) & (Vy < h_dst)

        # TODO: 5.filter the valid coordinates using previous obtained mask
        Vx_masked, Vy_masked = Vx[mask].astype(int), Vy[mask].astype(int)

        # TODO: 6. assign to destination image using advanced array indicing
        dst[Vy_masked, Vx_masked, :] = src[mask]

    return dst 
