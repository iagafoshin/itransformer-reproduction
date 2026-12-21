import torch
import torch.nn as nn
from layers.StandardNorm import Normalize


class Model(nn.Module):
    """
    RLinear: один линейный слой по времени + RevIN.
    Paper link: https://arxiv.org/abs/2305.10721 (Li et al., 2023)

    repro: в TSLib этой модели нет. Файл добавлен нами.
    Повторяет models/RLinear.py из github.com/plumprc/RTSF (коммит 0fec001), вариант без individual:
    RevIN (с обучаемыми affine-параметрами) -> dropout -> Linear(seq_len, pred_len) -> обратный RevIN.
    RevIN взят из layers/StandardNorm.py TSLib (класс Normalize, совпадает с layers/Invertible.py из RTSF).
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.Linear = nn.Linear(configs.seq_len, configs.pred_len)
        self.dropout = nn.Dropout(configs.dropout)
        self.rev = Normalize(configs.enc_in, affine=True)

    def forecast(self, x_enc):
        # x_enc: [B, L, N]
        x = self.rev(x_enc, 'norm')
        x = self.dropout(x)
        pred = self.Linear(x.transpose(1, 2)).transpose(1, 2)  # [B, S, N]
        pred = self.rev(pred, 'denorm')
        return pred

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc)
            return dec_out[:, -self.pred_len:, :]  # [B, S, N]
        return None
