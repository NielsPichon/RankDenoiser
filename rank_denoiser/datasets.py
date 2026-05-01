import torch
from torch.utils import data


def t_logit_normal_sampling(batch_size: int,
                            device: torch.device,
                            dtype=torch.float32,
                            mean=0,
                            var=1):
    u = torch.randn((batch_size, 1), device=device, dtype=dtype) * var + mean
    return torch.sigmoid(u)


class RankDataset(data.Dataset):
    def __init__(self,
                 weight_size: int,
                 min_rank: float,
                 max_w_noise: float,
                 num_items: int):
        super().__init__()
        self.weight_size = weight_size
        self.min_rank = (int)(weight_size * min_rank)
        self.max_w_noise = max_w_noise
        self._len = num_items

    def __len__(self):
        return self._len

    def __getitem__(self, index):
        r = torch.randint(self.min_rank, self.weight_size, (1,))

        # we generate zero-padded A and B to allow efficient batching but will
        # later only use the relevant sub-matrix

        A = torch.zeros((self.weight_size, self.weight_size))
        # orthogonal matrix
        A_ = torch.randn(self.weight_size, r)
        Q, _ = torch.linalg.qr(A_, mode='reduced')
        A[:, :r] = Q

        B_ = torch.zeros((r, self.weight_size))
        # triangular sup
        idx = torch.triu_indices(r.item(), r.item())
        B_[idx[0], idx[1]] = torch.randn(idx.shape[1])
        scale = torch.sqrt(self.weight_size / (1 + torch.arange(r.item())))
        B_[:, :r] = B_[:, :r] * scale[None, :]
        # Remaining columns are fully free
        B_[:, r:] = (torch.randn(r, self.weight_size - r)
                     * (self.weight_size / r) ** 0.5)
        B = torch.zeros((self.weight_size, self.weight_size))
        B[:r, :] = B_

        # ensure positivity of B for unicity
        signs = torch.sign(torch.diag(B[:r, :r]))
        A[:, :r] = A[:, :r] * signs.unsqueeze(0)
        B[:r, :] = B[:r, :] * signs.unsqueeze(1)

        W = torch.matmul(A[:, :r], B[:r, :])

        W_hat = (W + torch.randn((self.weight_size, self.weight_size))
                 * self.max_w_noise * torch.rand((1, 1)))
        t = t_logit_normal_sampling(1, 'cpu', torch.float32).squeeze(0)

        return {"W_hat": W_hat, "W": W, "A": A, "B": B, "t": t, "r": r}
