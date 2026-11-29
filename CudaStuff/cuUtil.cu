/*
 * This file is part of CUVISTA - Cuda Video Stabilizer
 * Copyright (c) 2023 Rainer Bitschi cuvista@a1.net
 *
 * This program is free software : you can redistribute it and /or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.If not, see < http://www.gnu.org/licenses/>.
 */

#include <format>

#include "cuUtil.cuh"
#include "ErrorLogger.hpp"


__device__ int64_t cu::globaltimer() {
	int64_t time = 0;
	asm volatile ("mov.u64 %0, %%globaltimer;" : "=l"(time));
	return time;
}

__device__ bool cu::firstThread() {
	return (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0);
}

__device__ void cu::memcpy(void* dest, const void* src, size_t count) {
	char* destptr = reinterpret_cast<char*>(dest);
	const char* srcptr = reinterpret_cast<const char*>(src);
	for (size_t i = 0; i < count; i++) {
		destptr[i] = srcptr[i];
	}
}

__device__ double cu::clamp(double val, double lo, double hi) {
	double out = val;
	if (val < lo) out = lo;
	if (val > hi) out = hi;
	return out;
}

void cu::handleStatus(cudaError_t status, const std::string& message, std::source_location location) {
	if (status != cudaSuccess) {
		std::string str = std::format(
			"error: {}, source: {}({}:{}) {}",
			cudaGetErrorString(status), location.file_name(), location.line(), location.column(), message
		);
		errorLogger().logError(str);
	}
}
