from torchvision.io import read_image

def load_texture(path, device='cuda'):
    texture = read_image(path)
    texture = texture.permute(1, 2, 0)
    texture = texture.float() / 255.0
    texture = texture.to(device)
    return texture

def sample(texture, samples):
    i = samples[:, 1].unsqueeze(-1)
    j = samples[:, 0].unsqueeze(-1)
    
    si = (texture.shape[1] - 1) * i
    sj = (texture.shape[0] - 1) * j
    
    i0 = si.floor().long()
    j0 = sj.floor().long()
    
    i1 = i0 + 1
    j1 = j0 + 1
    
    id = si - i0.float()
    jd = sj - j0.float()
    
    i0_idx = i0.squeeze(-1)
    j0_idx = j0.squeeze(-1)
    i1_idx = i1.squeeze(-1)
    j1_idx = j1.squeeze(-1)
    
    c00 = texture[i0_idx, j0_idx]
    c01 = texture[i0_idx, j1_idx]
    c10 = texture[i1_idx, j0_idx]
    c11 = texture[i1_idx, j1_idx]
    
    c0 = c00 * (1 - id) + c10 * id
    c1 = c01 * (1 - id) + c11 * id
    c = c0 * (1 - jd) + c1 * jd
    
    return c