/*
 * Copyright (c) 2026 Valogen BV
 * SPDX-License-Identifier: Apache-2.0
 *
 * tinylm: a very small Llama-style language model runner. Portable C with no
 * Zephyr dependency, so the same file is tested on a host computer.
 *
 * Weights are read in place from a const blob made by scripts/tinylm_pack.py.
 */
#ifndef HALO_TINYLM_H
#define HALO_TINYLM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TINYLM_MAX_LAYERS 8
#define TINYLM_BOS        1
#define TINYLM_EOS        2

/* A quantised matrix. Each row is n_groups half-float scales, then the packed
 * values (int8, or two int4 per byte with the first value in the low nibble).
 */
struct tinylm_mat {
	const uint8_t *data;
	uint16_t rows, cols;
	uint16_t groups;
	uint16_t stride;
	uint8_t bits;
};

struct tinylm_model {
	uint16_t dim, hidden, layers, heads, kv_heads, vocab, seq_len, group;
	uint16_t head_dim, kv_dim;
	uint8_t bits;
	uint8_t synthetic; /* random weights: right size, meaningless text */
	const float *tok_scores;
	const uint16_t *tok_offsets; /* vocab + 1 entries into tok_bytes */
	const uint8_t *tok_bytes;
	const float *rms_att, *rms_ffn, *rms_final;
	struct tinylm_mat emb;
	struct tinylm_mat wq[TINYLM_MAX_LAYERS], wk[TINYLM_MAX_LAYERS];
	struct tinylm_mat wv[TINYLM_MAX_LAYERS], wo[TINYLM_MAX_LAYERS];
	struct tinylm_mat w1[TINYLM_MAX_LAYERS], w2[TINYLM_MAX_LAYERS];
	struct tinylm_mat w3[TINYLM_MAX_LAYERS];
};

struct tinylm_state {
	const struct tinylm_model *m;
	int ctx;
	uint32_t rng;
	float *x, *xb, *xb2, *h1, *h2, *q, *att, *logits;
	int8_t *xq, *row;
	__fp16 *k_cache, *v_cache;
};

/** Parse a blob (4-byte aligned). Returns 0, or -1 if it is not valid. */
int tinylm_open(struct tinylm_model *m, const uint8_t *blob, size_t len);

/** Bytes of working memory needed for a context of ctx tokens. */
size_t tinylm_work_size(const struct tinylm_model *m, int ctx);

/** Set up a state in mem, which must be 8-byte aligned. */
void tinylm_start(struct tinylm_state *s, const struct tinylm_model *m,
		  void *mem, int ctx, uint32_t seed);

/** Run one token at position pos (0 <= pos < ctx). Returns vocab logits. */
const float *tinylm_forward(struct tinylm_state *s, int token, int pos);

/** Pick the next token from the last logits. temperature 0 is greedy. */
int tinylm_sample(struct tinylm_state *s, float temperature, float top_p);

/** Encode text (BOS first). Returns the token count, at most max. */
int tinylm_encode(const struct tinylm_model *m, const char *text, size_t len,
		  int *tokens, int max);

/** Text of a token. prev is the token before it. Returns the byte count. */
int tinylm_piece(const struct tinylm_model *m, int prev, int token,
		 char *out, size_t out_size);

#ifdef __cplusplus
}
#endif
#endif /* HALO_TINYLM_H */
