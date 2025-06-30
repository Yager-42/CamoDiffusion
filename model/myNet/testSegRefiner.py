from segRefinerBase import SegRefiner
import torch

segRefiner = SegRefiner()
img = torch.rand((1, 3, 64, 64))
coarseMap = torch.rand((1, 1, 64, 64))
refineMap = torch.rand((1, 1, 64, 64))
res, _ = segRefiner.p_sample_loop([[img, coarseMap, None]])
a = 1
