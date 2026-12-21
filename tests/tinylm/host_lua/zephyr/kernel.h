/* The few Zephyr calls lua_tinylm.c makes, for a host computer */
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <time.h>
#define __aligned(n) __attribute__((aligned(n)))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
static inline uint32_t k_cycle_get_32(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return (uint32_t)(t.tv_sec * 160000000ull + t.tv_nsec * 4 / 25);
}
static inline uint32_t sys_clock_hw_cycles_per_sec(void)
{
	return 160000000;
}
void k_msleep(int ms);
