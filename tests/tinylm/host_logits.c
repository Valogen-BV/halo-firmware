/*
 * Copyright (c) 2026 Valogen BV
 * SPDX-License-Identifier: Apache-2.0
 *
 * Host check for tinylm: prints the logits for a fixed token sequence, or
 * generates text from a prompt.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <halo/tinylm.h>

int main(int argc, char **argv)
{
	FILE *f = argc > 1 ? fopen(argv[1], "rb") : NULL;
	struct tinylm_model m;
	struct tinylm_state s;

	if (!f) {
		return 2;
	}
	fseek(f, 0, SEEK_END);
	size_t len = ftell(f);
	uint8_t *blob = malloc(len);

	rewind(f);
	if (fread(blob, 1, len, f) != len || tinylm_open(&m, blob, len) != 0) {
		fprintf(stderr, "bad blob\n");
		return 1;
	}
	if (argc > 3 && strcmp(argv[2], "logits") == 0) {
		int n = argc - 3;

		tinylm_start(&s, &m, malloc(tinylm_work_size(&m, n)), n, 1);
		for (int i = 0; i < n; i++) {
			const float *l = tinylm_forward(&s, atoi(argv[3 + i]), i);

			for (int v = 0; v < m.vocab; v++) {
				printf("%.6g%c", l[v], v + 1 < m.vocab ? ' ' : '\n');
			}
		}
		return 0;
	}

	const char *text = argc > 2 ? argv[2] : "";
	float temperature = argc > 3 ? atof(argv[3]) : 0.0f;
	int tokens[512], ctx = 256;
	int n = tinylm_encode(&m, text, strlen(text), tokens, 200);

	fprintf(stderr, "prompt tokens:");
	for (int i = 0; i < n; i++) {
		fprintf(stderr, " %d", tokens[i]);
	}
	fprintf(stderr, "\nwork memory: %zu bytes\n", tinylm_work_size(&m, ctx));
	tinylm_start(&s, &m, malloc(tinylm_work_size(&m, ctx)), ctx, 42);
	for (int pos = 0, token = tokens[0]; pos < ctx - 1; pos++) {
		char piece[64];

		tinylm_forward(&s, token, pos);
		int next = pos + 1 < n ? tokens[pos + 1] : tinylm_sample(&s, temperature, 0.9f);

		if (next <= TINYLM_EOS) {
			break;
		}
		fwrite(piece, 1, tinylm_piece(&m, token, next, piece, sizeof(piece)), stdout);
		token = next;
	}
	printf("\n");
	return 0;
}
