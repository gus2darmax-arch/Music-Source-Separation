import torch
import torch.nn as nn

# Model menggabungkan CNN, encoder-decoder U-Net, skip connection, dan Stripe Self-Attention
# Menggabungkan dua convolution layer untuk ekstraksi fitur citra spectrogram
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


# Menerapkan attention secara terpisah pada dimensi frekuensi dan waktu
class StripeSelfAttention(nn.Module):
    def __init__(
        self,
        channels=256,
        freq_size=64,
        time_size=19,
        num_heads=8,
        ffn_mult=2,
        dropout=0.1
    ):
        super().__init__()

        # Positional embedding untuk dimensi frekuensi dan waktu
        self.freq_pos = nn.Parameter(
            torch.zeros(1, channels, freq_size, 1)
        )

        self.time_pos = nn.Parameter(
            torch.zeros(1, channels, 1, time_size)
        )

        # Menginisialisasi positional embedding dengan distribusi normal terpotong
        nn.init.trunc_normal_(self.freq_pos, std=0.02)
        nn.init.trunc_normal_(self.time_pos, std=0.02)

        # Normalisasi dan multi-head attention pada dimensi frekuensi
        self.norm_f = nn.LayerNorm(channels)
        self.attn_f = nn.MultiheadAttention(
            channels,
            num_heads,
            dropout=dropout,
            batch_first=True
        )

        # Normalisasi dan multi-head attention pada dimensi waktu
        self.norm_t = nn.LayerNorm(channels)
        self.attn_t = nn.MultiheadAttention(
            channels,
            num_heads,
            dropout=dropout,
            batch_first=True
        )

        # Normalisasi dan feed-forward network
        self.norm_ffn = nn.LayerNorm(channels)

        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * ffn_mult, channels)
        )

    def forward(self, x):
        B, C, F_, T = x.shape

        # Menambahkan informasi posisi frekuensi dan waktu pada feature map
        x = x + self.freq_pos + self.time_pos

        # Attention sepanjang frekuensi pada setiap frame waktu
        s = x.permute(0, 3, 2, 1).reshape(B * T, F_, C)
        h = self.norm_f(s)
        h, _ = self.attn_f(h, h, h, need_weights=False)

        # Residual connection setelah frequency attention
        s = s + h
        x = s.reshape(B, T, F_, C).permute(0, 3, 2, 1)

        # Attention sepanjang waktu pada setiap bin frekuensi
        s = x.permute(0, 2, 3, 1).reshape(B * F_, T, C)
        h = self.norm_t(s)
        h, _ = self.attn_t(h, h, h, need_weights=False)

        # Residual connection setelah time attention
        s = s + h
        x = s.reshape(B, F_, T, C).permute(0, 3, 1, 2)

        # Feed-forward network dengan residual connection
        s = x.permute(0, 2, 3, 1)
        s = s + self.ffn(self.norm_ffn(s))

        return s.permute(0, 3, 1, 2).contiguous()


# Arsitektur utama untuk memisahkan vocal dari audio mixture
class StripeUNet(nn.Module):
    def __init__(
        self,
        in_channels=2,
        base=16,
        bottleneck_channels=256,
        num_heads=8
    ):
        super().__init__()

        # Menentukan jumlah channel fitur pada setiap tingkat encoder
        c1, c2, c3, c4 = (
            base,
            base * 2,
            base * 4,
            base * 8
        )

        # Encoder untuk mengekstraksi fitur spectrogram secara bertahap
        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)

        # Mengurangi dimensi spasial feature map
        self.pool = nn.MaxPool2d(2)

        # Bottleneck untuk memperdalam representasi fitur sebelum attention
        self.bottleneck_conv = nn.Sequential(
            nn.Conv2d(
                c4,
                bottleneck_channels,
                3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(bottleneck_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # Memproses fitur bottleneck menggunakan Stripe Self-Attention
        self.stripe_attn = StripeSelfAttention(
            bottleneck_channels,
            64,
            19,
            num_heads
        )

        # Decoder untuk mengembalikan dimensi feature map
        # Skip connection menggabungkan fitur encoder dengan decoder
        self.up4 = nn.ConvTranspose2d(
            bottleneck_channels, c4, 2, stride=2
        )
        self.dec4 = DoubleConv(c4 * 2, c4)

        self.up3 = nn.ConvTranspose2d(
            c4, c3, 2, stride=2
        )
        self.dec3 = DoubleConv(c3 * 2, c3)

        self.up2 = nn.ConvTranspose2d(
            c3, c2, 2, stride=2
        )
        self.dec2 = DoubleConv(c2 * 2, c2)

        self.up1 = nn.ConvTranspose2d(
            c2, c1, 2, stride=2
        )
        self.dec1 = DoubleConv(c1 * 2, c1)

        # Menghasilkan vocal mask dengan nilai antara 0 sampai 1
        self.head = nn.Sequential(
            nn.Conv2d(c1, in_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Proses encoder dan penyimpanan fitur untuk skip connection
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Memproses fitur terdalam menggunakan bottleneck dan attention
        b = self.bottleneck_conv(self.pool(e4))
        b = self.stripe_attn(b)

        # Proses decoder dengan penggabungan fitur encoder
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        # Menghasilkan mask prediksi untuk setiap channel input
        return self.head(d1)