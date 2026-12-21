/*
 * Copyright (c) 2026 Valogen BV
 * SPDX-License-Identifier: Apache-2.0
 *
 * See halo/tinylm.h. The model shape and checkpoint are from Andrej Karpathy's
 * llama2.c project (MIT); see NOTICE.
 */
#include <math.h>
#include <string.h>
#include <halo/tinylm.h>

/* GCC 12 does not vectorise the int8 loops by itself */
#if defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 1)
#include <arm_mve.h>
#define TINYLM_HELIUM 1
#endif

#define ALIGN8(n) (((n) + 7u) & ~(size_t)7u)
#define MAX(a, b) ((a) > (b) ? (a) : (b))

struct tinylm_header {
	uint8_t magic[4];
	uint16_t dim, hidden, layers, heads, kv_heads, vocab, seq_len, group;
	uint8_t bits, emb_bits;
	uint16_t synthetic;
	uint32_t tok_bytes_len;
	uint32_t total_len;
};

static const uint8_t *map_mat(struct tinylm_mat *t, const uint8_t *p, int rows,
			      int cols, int group, int bits)
{
	t->data = p;
	t->rows = rows;
	t->cols = cols;
	t->bits = bits;
	t->groups = (cols + group - 1) / group;
	/* rows start on an even address: the scales are half floats */
	t->stride = (t->groups * 2 + (cols * bits + 7) / 8 + 1) & ~1;
	return p + (size_t)t->stride * rows;
}

int tinylm_open(struct tinylm_model *m, const uint8_t *blob, size_t len)
{
	const struct tinylm_header *h = (const struct tinylm_header *)blob;
	const uint8_t *p = blob + sizeof(*h);

	if (len < sizeof(*h) || memcmp(h->magic, "TLM1", 4) != 0 ||
	    h->total_len != len || h->layers == 0 ||
	    h->layers > TINYLM_MAX_LAYERS || h->heads == 0 || h->kv_heads == 0 ||
	    h->dim % h->heads || h->heads % h->kv_heads || h->group == 0 ||
	    (h->bits != 4 && h->bits != 8) ||
	    (h->emb_bits != 4 && h->emb_bits != 8)) {
		return -1;
	}

	m->dim = h->dim;
	m->hidden = h->hidden;
	m->layers = h->layers;
	m->heads = h->heads;
	m->kv_heads = h->kv_heads;
	m->vocab = h->vocab;
	m->seq_len = h->seq_len;
	m->group = h->group;
	m->bits = h->bits;
	m->synthetic = h->synthetic != 0;
	m->head_dim = h->dim / h->heads;
	m->kv_dim = m->head_dim * h->kv_heads;

	m->tok_scores = (const float *)p;
	p += 4u * m->vocab;
	m->rms_att = (const float *)p;
	p += 4u * m->layers * m->dim;
	m->rms_ffn = (const float *)p;
	p += 4u * m->layers * m->dim;
	m->rms_final = (const float *)p;
	p += 4u * m->dim;
	m->tok_offsets = (const uint16_t *)p;
	p += 2u * (m->vocab + 1u);
	m->tok_bytes = p;
	p += (h->tok_bytes_len + 1u) & ~1u;

	p = map_mat(&m->emb, p, m->vocab, m->dim, m->group, h->emb_bits);
	for (int l = 0; l < m->layers; l++) {
		p = map_mat(&m->wq[l], p, m->dim, m->dim, m->group, h->bits);
		p = map_mat(&m->wk[l], p, m->kv_dim, m->dim, m->group, h->bits);
		p = map_mat(&m->wv[l], p, m->kv_dim, m->dim, m->group, h->bits);
		p = map_mat(&m->wo[l], p, m->dim, m->dim, m->group, h->bits);
		p = map_mat(&m->w1[l], p, m->hidden, m->dim, m->group, h->bits);
		p = map_mat(&m->w2[l], p, m->dim, m->hidden, m->group, h->bits);
		p = map_mat(&m->w3[l], p, m->hidden, m->dim, m->group, h->bits);
	}
	return p <= blob + len && blob + len - p < 4 ? 0 : -1;
}

/* Lays out the working memory; with s NULL it only adds up the size. */
static size_t lay_out(struct tinylm_state *s, const struct tinylm_model *m,
		      uint8_t *mem, int ctx)
{
	size_t widest = MAX(m->dim, m->hidden);
	size_t cache = (size_t)m->layers * ctx * m->kv_dim * sizeof(__fp16);
	size_t at = 0;

#define PLACE(field, bytes)                                                    \
	do {                                                                   \
		if (s) {                                                       \
			s->field = (void *)(mem + at);                         \
		}                                                              \
		at += ALIGN8(bytes);                                           \
	} while (0)

	PLACE(x, m->dim * 4u);
	PLACE(xb, m->dim * 4u);
	PLACE(xb2, m->dim * 4u);
	PLACE(q, m->dim * 4u);
	PLACE(h1, m->hidden * 4u);
	PLACE(h2, m->hidden * 4u);
	PLACE(att, ctx * 4u);
	PLACE(logits, m->vocab * 4u);
	PLACE(xq, widest);
	PLACE(row, widest);
	PLACE(k_cache, cache);
	PLACE(v_cache, cache);
#undef PLACE
	return at;
}

size_t tinylm_work_size(const struct tinylm_model *m, int ctx)
{
	return lay_out(NULL, m, NULL, ctx);
}

void tinylm_start(struct tinylm_state *s, const struct tinylm_model *m,
		  void *mem, int ctx, uint32_t seed)
{
	s->m = m;
	s->ctx = ctx;
	s->rng = seed ? seed : 1u;
	(void)lay_out(s, m, mem, ctx);
}

static const int8_t *row_values(const struct tinylm_mat *t, const uint8_t *p,
				int8_t *buf)
{
	if (t->bits == 8) {
		return (const int8_t *)p;
	}

	int i = 0;

#ifdef TINYLM_HELIUM
	for (; i + 8 <= t->cols / 2; i += 8) {
		/* 0x00HL in each 16-bit lane becomes the bytes 0x0L, 0x0H */
		uint16x8_t v = vldrbq_u16(p + i);

		v = vandq_u16(vorrq_u16(v, vshlq_n_u16(v, 4)), vdupq_n_u16(0x0F0F));
		vst1q_s8(buf + 2 * i,
			 vsubq_n_s8(vreinterpretq_s8_u16(veorq_u16(v, vdupq_n_u16(0x0808))), 8));
	}
#endif
	for (; i < t->cols / 2; i++) {
		/* sign extend each nibble */
		buf[2 * i] = (int8_t)(((p[i] & 15) ^ 8) - 8);
		buf[2 * i + 1] = (int8_t)(((p[i] >> 4) ^ 8) - 8);
	}
	if (t->cols & 1) {
		buf[t->cols - 1] = (int8_t)(((p[t->cols / 2] & 15) ^ 8) - 8);
	}
	return buf;
}

static int32_t dot_i8(const int8_t *restrict a, const int8_t *restrict b, int n)
{
	int32_t sum = 0;

#ifdef TINYLM_HELIUM
	for (; n > 0; n -= 16, a += 16, b += 16) {
		mve_pred16_t p = vctp8q(n);

		sum = vmladavaq_p_s8(sum, vldrbq_z_s8(a, p), vldrbq_z_s8(b, p), p);
	}
#else
	for (int i = 0; i < n; i++) {
		sum += (int32_t)a[i] * b[i];
	}
#endif
	return sum;
}

/* out = t * x, with x quantised to int8 on the way in */
static void mat_vec(struct tinylm_state *s, float *out,
		    const struct tinylm_mat *t, const float *x)
{
	const int group = s->m->group;
	float peak = 0.0f;

	for (int i = 0; i < t->cols; i++) {
		peak = fmaxf(peak, fabsf(x[i]));
	}
	if (peak == 0.0f) {
		memset(out, 0, t->rows * sizeof(float));
		return;
	}

	const float inv = 127.0f / peak;
	const float x_scale = peak / 127.0f;

	for (int i = 0; i < t->cols; i++) {
		s->xq[i] = (int8_t)lrintf(x[i] * inv);
	}

	for (int r = 0; r < t->rows; r++) {
		const uint8_t *p = t->data + (size_t)r * t->stride;
		const __fp16 *scale = (const __fp16 *)p;
		const int8_t *w = row_values(t, p + t->groups * 2, s->row);
		float acc = 0.0f;

		for (int g = 0, at = 0; g < t->groups; g++, at += group) {
			int n = t->cols - at < group ? t->cols - at : group;

			acc += (float)scale[g] * (float)dot_i8(w + at, s->xq + at, n);
		}
		out[r] = acc * x_scale;
	}
}

static void rms_norm(float *out, const float *x, const float *weight, int n)
{
	float sum = 0.0f;

	for (int i = 0; i < n; i++) {
		sum += x[i] * x[i];
	}
	sum = 1.0f / sqrtf(sum / n + 1e-5f);
	for (int i = 0; i < n; i++) {
		out[i] = weight[i] * x[i] * sum;
	}
}

static void softmax(float *x, int n)
{
	float top = x[0], sum = 0.0f;

	for (int i = 1; i < n; i++) {
		top = fmaxf(top, x[i]);
	}
	for (int i = 0; i < n; i++) {
		x[i] = expf(x[i] - top);
		sum += x[i];
	}
	for (int i = 0; i < n; i++) {
		x[i] /= sum;
	}
}

/* Rotary position embedding, on consecutive pairs of each head */
static void rotate(float *v, int n, int head_dim, int pos)
{
	for (int i = 0; i < head_dim; i += 2) {
		float angle = pos * powf(10000.0f, -(float)i / head_dim);
		float c = cosf(angle), d = sinf(angle);

		for (int j = i; j < n; j += head_dim) {
			float a = v[j], b = v[j + 1];

			v[j] = a * c - b * d;
			v[j + 1] = a * d + b * c;
		}
	}
}

static void attention(struct tinylm_state *s, int l, int pos)
{
	const struct tinylm_model *m = s->m;
	const int hd = m->head_dim, kvd = m->kv_dim;
	const int share = m->heads / m->kv_heads;
	__fp16 *k_layer = s->k_cache + (size_t)l * s->ctx * kvd;
	__fp16 *v_layer = s->v_cache + (size_t)l * s->ctx * kvd;

	mat_vec(s, s->q, &m->wq[l], s->xb);
	rotate(s->q, m->dim, hd, pos);
	mat_vec(s, s->xb2, &m->wk[l], s->xb);
	rotate(s->xb2, kvd, hd, pos);
	for (int i = 0; i < kvd; i++) {
		k_layer[pos * kvd + i] = s->xb2[i];
	}
	mat_vec(s, s->xb2, &m->wv[l], s->xb);
	for (int i = 0; i < kvd; i++) {
		v_layer[pos * kvd + i] = s->xb2[i];
	}

	const float norm = 1.0f / sqrtf(hd);

	memset(s->xb2, 0, m->dim * sizeof(float));
	for (int h = 0; h < m->heads; h++) {
		const float *q = s->q + h * hd;
		const int kv_at = (h / share) * hd;
		float *out = s->xb2 + h * hd;

		for (int t = 0; t <= pos; t++) {
			const __fp16 *k = k_layer + t * kvd + kv_at;
			float score = 0.0f;

			for (int i = 0; i < hd; i++) {
				score += q[i] * (float)k[i];
			}
			s->att[t] = score * norm;
		}
		softmax(s->att, pos + 1);
		for (int t = 0; t <= pos; t++) {
			const __fp16 *v = v_layer + t * kvd + kv_at;

			for (int i = 0; i < hd; i++) {
				out[i] += s->att[t] * (float)v[i];
			}
		}
	}
	mat_vec(s, s->xb, &m->wo[l], s->xb2);
}

const float *tinylm_forward(struct tinylm_state *s, int token, int pos)
{
	const struct tinylm_model *m = s->m;
	const uint8_t *p = m->emb.data + (size_t)token * m->emb.stride;
	const __fp16 *scale = (const __fp16 *)p;
	const int8_t *e = row_values(&m->emb, p + m->emb.groups * 2, s->row);

	for (int i = 0; i < m->dim; i++) {
		s->x[i] = (float)scale[i / m->group] * e[i];
	}

	for (int l = 0; l < m->layers; l++) {
		rms_norm(s->xb, s->x, m->rms_att + l * m->dim, m->dim);
		attention(s, l, pos);
		for (int i = 0; i < m->dim; i++) {
			s->x[i] += s->xb[i];
		}

		rms_norm(s->xb, s->x, m->rms_ffn + l * m->dim, m->dim);
		mat_vec(s, s->h1, &m->w1[l], s->xb);
		mat_vec(s, s->h2, &m->w3[l], s->xb);
		for (int i = 0; i < m->hidden; i++) {
			s->h1[i] = s->h1[i] / (1.0f + expf(-s->h1[i])) * s->h2[i];
		}
		mat_vec(s, s->xb, &m->w2[l], s->h1);
		for (int i = 0; i < m->dim; i++) {
			s->x[i] += s->xb[i];
		}
	}

	rms_norm(s->x, s->x, m->rms_final, m->dim);
	mat_vec(s, s->logits, &m->emb, s->x);
	return s->logits;
}

static float next_random(uint32_t *rng)
{
	*rng ^= *rng << 13;
	*rng ^= *rng >> 17;
	*rng ^= *rng << 5;
	return (float)(*rng >> 8) / 16777216.0f;
}

static int largest(const float *x, int n)
{
	int best = 0;

	for (int i = 1; i < n; i++) {
		if (x[i] > x[best]) {
			best = i;
		}
	}
	return best;
}

int tinylm_sample(struct tinylm_state *s, float temperature, float top_p)
{
	const int n = s->m->vocab;
	float *p = s->logits;

	if (temperature <= 0.0f) {
		return largest(p, n);
	}
	for (int i = 0; i < n; i++) {
		p[i] /= temperature;
	}
	softmax(p, n);

	/* Draw within the top_p mass, then walk down from the likeliest token.
	 * Each step is a scan, but the draw usually lands in the first few.
	 */
	float left = next_random(&s->rng) * fminf(top_p, 1.0f);
	int pick = 0;

	for (int i = 0; i < n; i++) {
		pick = largest(p, n);
		if (left < p[pick]) {
			break;
		}
		left -= p[pick];
		p[pick] = -1.0f;
	}
	return pick;
}

static int find_token(const struct tinylm_model *m, const uint8_t *a, int a_len,
		      const uint8_t *b, int b_len)
{
	for (int i = 0; i < m->vocab; i++) {
		const uint8_t *t = m->tok_bytes + m->tok_offsets[i];

		if (m->tok_offsets[i + 1] - m->tok_offsets[i] == a_len + b_len &&
		    memcmp(t, a, a_len) == 0 && memcmp(t + a_len, b, b_len) == 0) {
			return i;
		}
	}
	return -1;
}

int tinylm_encode(const struct tinylm_model *m, const char *text, size_t len,
		  int *tokens, int max)
{
	const uint8_t *in = (const uint8_t *)text;
	int n = 0;

	if (max < 1) {
		return 0;
	}
	tokens[n++] = TINYLM_BOS;
	if (len > 0 && n < max) {
		int space = find_token(m, (const uint8_t *)" ", 1, NULL, 0);

		if (space >= 0) {
			tokens[n++] = space;
		}
	}

	for (size_t i = 0; i < len;) {
		size_t c = 1;

		while (c < 4 && i + c < len && (in[i + c] & 0xC0) == 0x80) {
			c++;
		}
		int id = find_token(m, in + i, c, NULL, 0);

		if (id >= 0) {
			if (n == max) {
				break;
			}
			tokens[n++] = id;
		} else {
			/* byte tokens follow <unk>, <s> and </s> */
			for (size_t j = 0; j < c && n < max; j++) {
				tokens[n++] = in[i + j] + 3;
			}
		}
		i += c;
	}

	/* Merge the best scoring neighbours until none is a token */
	for (;;) {
		float best = -1e10f;
		int at = -1, merged = -1;

		for (int i = 1; i + 1 < n; i++) {
			const uint16_t *o = m->tok_offsets;
			int a = tokens[i], b = tokens[i + 1];
			int id = find_token(m, m->tok_bytes + o[a], o[a + 1] - o[a],
					    m->tok_bytes + o[b], o[b + 1] - o[b]);

			if (id >= 0 && m->tok_scores[id] > best) {
				best = m->tok_scores[id];
				at = i;
				merged = id;
			}
		}
		if (at < 0) {
			return n;
		}
		tokens[at] = merged;
		memmove(&tokens[at + 1], &tokens[at + 2],
			(n - at - 2) * sizeof(tokens[0]));
		n--;
	}
}

static int hex(uint8_t c)
{
	return c >= '0' && c <= '9' ? c - '0'
	     : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
}

int tinylm_piece(const struct tinylm_model *m, int prev, int token,
		 char *out, size_t out_size)
{
	if (token <= TINYLM_EOS || token >= m->vocab) {
		return 0;
	}

	const uint8_t *t = m->tok_bytes + m->tok_offsets[token];
	int len = m->tok_offsets[token + 1] - m->tok_offsets[token];

	if (prev == TINYLM_BOS && len > 0 && t[0] == ' ') {
		t++;
		len--;
	}
	if (len == 6 && memcmp(t, "<0x", 3) == 0 && t[5] == '>' &&
	    hex(t[3]) >= 0 && hex(t[4]) >= 0 && out_size > 0) {
		out[0] = (char)(hex(t[3]) << 4 | hex(t[4]));
		return 1;
	}
	if ((size_t)len > out_size) {
		len = out_size;
	}
	memcpy(out, t, len);
	return len;
}
