// Canonical per-token layout of the fused attention-input projection output (floats).
#define OFF_Q   0u      // 24 heads x 128
#define OFF_R   3072u   // 24 heads x 16 relative-position queries
#define OFF_S   3456u   // 24 sink logits
#define OFF_G   3480u   // 3072 output gate (pre-sigmoid)
#define OFF_K   6552u   // 8 kv heads x 128
#define OFF_KP  7576u   // 8 x 4 dynamic K conv taps (full-attention layers)
#define OFF_V   7608u   // 8 x 128
#define OFF_VP  8632u   // 8 x 4 dynamic V conv taps
#define QKV_STRIDE 8664u
#define N_HEAD 24u
#define N_KV 8u
#define HD 128u
#define N_REL 16u
#define CONV_CH 6656u   // ring channels: K 0, V 1024, attn-out 2048, ffn-out 4352
