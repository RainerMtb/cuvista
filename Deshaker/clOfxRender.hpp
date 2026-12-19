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

#pragma once

#include "clHeaders.hpp"
#include "clFunctions.hpp"
#include "ImageClasses.hpp"

namespace cl {

	struct DeviceComparator {
		bool operator () (const Device& a, const Device& b) const;
	};

	struct KernelContext {
		Context ctx;
		Program program;
		Kernel kernelBufferRenderBanner;
		Kernel kernelBufferTransform;
	};

	void oclBufferRenderBanner(CommandQueue queue, Buffer src, Buffer dest, int h, int w, int stride, const im::ImageFloat& banner, int bannerOffset, int bannerY, float alpha);

	void oclBufferTransform(CommandQueue queue, Buffer src, Buffer dest, int h, int w, int stride, AffineDataFloat trf, bool isPreview, std::function<bool()> isAbort);
}

inline std::string kernelsOfxRender = R"(
#pragma OPENCL FP_CONTRACT OFF

__kernel void renderBanner(__global float4* banner, __global float4* dest, int bannerY, float alpha, int stride) {
	int x = get_global_id(0);
	int y = get_global_id(1);
	int w = get_global_size(0);
	int h = get_global_size(1);

	int srcIdx = y * w + x;
	float4 srcPix = banner[srcIdx];
	srcPix.w = 1.0f;

	int destIdx = (y + bannerY) * stride + x;
	dest[destIdx] = dest[destIdx] * (1.0f - alpha) + srcPix * alpha;
}

float4 interpFunc(const float4* p, float x) {
	return p[1] + 0.5f * x * (p[2] - p[0] + x * (2.0f * p[0] - 5.0f * p[1] + 4.0f * p[2] - p[3] + x * (3.0f * (p[1] - p[2]) + p[3] - p[0])));
}

__kernel void transform(__global float4* src, __global float4* dest, float8 trf, int stride) {
	int x = get_global_id(0);
	int y = get_global_id(1);
	int w = get_global_size(0);
	int h = get_global_size(1);
	float4 work[4];
	float4 results[4];

	float xx = fma(x, trf.s0, fma(y, trf.s1, trf.s2));
	float yy = fma(x, trf.s3, fma(y, trf.s4, trf.s5));
	if (xx >= 0.0f && xx <= w - 1 && yy >= 0.0f && yy <= h - 1) {
		float flx = floor(xx);
		float fly = floor(yy);
		float dx = xx - flx;
		float dy = yy - fly;
		int ix = (int) flx;
		int iy = (int) fly;
	
		if (ix > 0 && ix < w - 2 && iy > 0 && iy < h - 2) {
			for (int r = 0; r < 4; r++) {
				int row = iy - 1 + r;
				const float4* ptr = src + row * w + ix - 1;
				results[r] = interpFunc(ptr, dx);
			}

		} else {
			for (int r = 0; r < 4; r++) {
				int row = clamp(iy - 1 + r, 0, h - 1);
				for (int c = 0; c < 4; c++) {
					int col = clamp(ix - 1 + c, 0, w - 1);
					work[c] = src[row * w + col];
				}
				results[r] = interpFunc(work, dx);
			}
		}

		int idx = y * stride + x;
		dest[idx] = interpFunc(results, dy);
	}
}
)";
