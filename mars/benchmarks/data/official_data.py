"""Official A100 80GB SXM4 / H100 80GB SXM5 forward+backward TFLOPs/s (FA2 column),
transcribed from Dao-AILab/flash-attention assets:
  flash2_a100_fwd_bwd_benchmark.png / flash2_h100_fwd_bwd_benchmark.png
Values are 'FlashAttention-2' purple bars (fwd+bwd, TFLOPs/s).
"""
SEQS = [512, 1024, 2048, 4096, 8192, 16384]
A100_FA2 = {
 (64, 0): [132, 150, 162, 171, 175, 176],
 (64, 1): [88, 119, 140, 156, 165, 171],
 (128, 0): [152, 154, 187, 196, 201, 203],
 (128, 1): [99, 133, 155, 173, 182, 189],
}
H100_FA2 = {
 (64, 0): [215, 254, 274, 288, 294, 296],
 (64, 1): [141, 192, 232, 257, 273, 284],
 (128, 0): [248, 294, 320, 326, 335, 338],
 (128, 1): [163, 221, 265, 294, 308, 328],
}
