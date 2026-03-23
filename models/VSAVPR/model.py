import torch


class FHRR:
    def __init__(self, d, device="cuda"):
        self.d = d
        self.device = device

    def getRandomVecs(self, n):
        return torch.rand((n, self.d), device=self.device) * 2 * torch.pi

    def bind(self, vecs):
        # sum of phases (circular convolution in FHRR)
        return torch.remainder(torch.stack(vecs).sum(dim=0), 2 * torch.pi)

    def bundle(self, vecs):
        vecs = torch.stack(vecs)
        sin = torch.sin(vecs)
        cos = torch.cos(vecs)

        sin_sum = sin.sum(dim=0)
        cos_sum = cos.sum(dim=0)

        angle = torch.atan2(sin_sum, cos_sum)
        return angle, sin_sum, cos_sum

    def bundleComplex(self, sin, cos, weights):
        weights = weights.view(-1, 1)

        sin_sum = (sin * weights).sum(dim=0)
        cos_sum = (cos * weights).sum(dim=0)

        return torch.atan2(sin_sum, cos_sum)

    def encode(self, base, value, scale):
        return torch.remainder(base * value * scale, 2 * torch.pi)


_PP = None


def preprocess_appearance_features_torch(Y, params, device):
    global _PP

    D = torch.tensor(Y["descriptors_pca"], device=device, dtype=torch.float32)

    if _PP is None:
        torch.manual_seed(102)
        PP = torch.randn(D.shape[1], params["nDims"], device=device)
        _PP, _ = torch.linalg.qr(PP)

    D = D @ _PP

    D = D - D.mean(dim=0, keepdim=True)

    AF = torch.angle(torch.fft.fft(D, dim=1))
    return AF


def encode_grad_stat_torch(vsa, gradStat, v):
    w = torch.tensor(gradStat.flatten(), device=vsa.device)
    return vsa.bundleComplex(v["sinHistCellEnc"], v["cosHistCellEnc"], w)


def shape_from_grid_torch(vsa, pixelList, v, nx, ny, h, w):
    pixelList = torch.tensor(pixelList, device=vsa.device)

    xStep = w / nx
    yStep = h / ny

    xIdx = torch.clamp((pixelList[:, 0] / xStep).long(), max=nx - 1)
    yIdx = torch.clamp((pixelList[:, 1] / yStep).long(), max=ny - 1)

    GCC = torch.zeros((ny, nx), device=vsa.device)
    GCC.index_put_(
        (yIdx, xIdx), torch.ones_like(xIdx, dtype=torch.float), accumulate=True
    )

    GCC /= xStep * yStep

    w = GCC.flatten()
    return vsa.bundleComplex(v["gridSin"], v["gridCos"], w)


def encode_local_features_torch(
    vsa,
    keypoints,
    delfDf,
    pixelList,
    v,
    nxFB,
    nyFB,
    h,
    w,
):
    device = vsa.device

    # Convert inputs to tensors
    keypoints = torch.tensor(keypoints, device=device)
    pixelList = torch.tensor(pixelList, device=device)

    # Create mask of entity pixels
    mask = torch.zeros((h, w), dtype=torch.bool, device=device)
    mask[pixelList[:, 1], pixelList[:, 0]] = True  # (y, x)

    # Find keypoints inside entity
    kp_x = keypoints[:, 1].long()
    kp_y = keypoints[:, 0].long()
    valid = (kp_x >= 0) & (kp_x < w) & (kp_y >= 0) & (kp_y < h)
    kp_x = kp_x[valid]
    kp_y = kp_y[valid]
    kp_indices = torch.nonzero(valid).squeeze(1)
    inside = mask[kp_y, kp_x]
    entityKP = kp_indices[inside]

    n = entityKP.numel()
    if n == 0:
        return torch.zeros(vsa.d, device=device), 0

    # Positions relative to centroid
    kp = keypoints[entityKP]
    x = kp[:, 1]
    y = kp[:, 0]

    xPos = vsa.encode(v["baseX"], x, 1 / (w / nxFB))
    yPos = vsa.encode(v["baseY"], y, 1 / (h / nyFB))

    # Stack features: shape (n, d)
    feats = torch.stack([xPos, yPos, delfDf[entityKP]], dim=0)  # (3, n, d)
    LKP = feats.sum(dim=0)  # simple bind via element-wise sum (FHRR)

    # Bundle all keypoints at once
    F, _, _ = vsa.bundle(LKP)

    return F, n


def encode_entities(E, Y, params, device="cuda"):
    vsa = FHRR(4096, device=device)

    nc = len(params["relevantClasses"])
    nx, ny = 5, 5
    nxFB, nyFB = 4, 6

    # ----------------------------
    # Random vectors
    # ----------------------------
    torch.manual_seed(0)
    v = {}
    v["gradDir"] = vsa.getRandomVecs(8)

    torch.manual_seed(1)
    v["classLabels"] = vsa.getRandomVecs(nc)

    torch.manual_seed(2)
    v["grid"] = vsa.getRandomVecs(nx * ny)
    v["gridSin"] = torch.sin(v["grid"])
    v["gridCos"] = torch.cos(v["grid"])

    # histCellEnc (vectorized)
    grad = v["gradDir"].repeat_interleave(nc, dim=0)
    cls = v["classLabels"].repeat(8, 1)
    v["histCellEnc"] = vsa.bind([cls, grad])

    v["sinHistCellEnc"] = torch.sin(v["histCellEnc"])
    v["cosHistCellEnc"] = torch.cos(v["histCellEnc"])

    torch.manual_seed(100)
    v["baseX"] = vsa.getRandomVecs(1)[0]

    torch.manual_seed(101)
    v["baseY"] = vsa.getRandomVecs(1)[0]

    # ----------------------------
    # preprocess appearance
    # ----------------------------
    AF = preprocess_appearance_features_torch(Y, params, device)

    encEsin, encEcos = [], []
    weights = []

    for e in E:
        C = v["classLabels"][e["Class"]]

        N = encode_grad_stat_torch(vsa, e["GradStat"], v)

        S = shape_from_grid_torch(
            vsa, e["PixelList"], v, nx, ny, e["ImageSize"][0], e["ImageSize"][1]
        )

        SSI = vsa.bind([C, S, N])

        F, nKP = encode_local_features_torch(
            vsa,
            Y["keypoints"],
            AF,
            e["PixelList"],
            v,
            nxFB,
            nyFB,
            e["ImageSize"][0],
            e["ImageSize"][1],
        )

        if nKP > 0:
            _, sin, cos = vsa.bundle([SSI, F])
        else:
            _, sin, cos = vsa.bundle([SSI])

        encEsin.append(sin)
        encEcos.append(cos)
        weights.append(torch.sqrt(torch.tensor(e["Area"], device=device)))

    encEsin = torch.stack(encEsin)
    encEcos = torch.stack(encEcos)
    weights = torch.stack(weights)

    EE = vsa.bundleComplex(encEsin, encEcos, weights)
    return EE


class VSAVPR:
    pass
