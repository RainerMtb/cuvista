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

#include "cuUtil.cuh"
#include "CoreData.hpp"

class CudaExecutor;

namespace cu {
	cudaError_t input(uchar* srcYuv, int srcStep, int srcWidth, uchar* destVuyx, int destStep, int destWidth, int h, const CudaExecutor& ce, cudaStream_t cs = 0);

	cudaError_t scale_8u32f(uchar* src, int srcStep, int srcWidth, float* dest, int destStep, int destWidth, int h, int* d_luma, const CudaExecutor& ce, cudaStream_t cs = 0);
	cudaError_t scale_8u32f_3(uchar* src, int srcStep, int srcWidth, float4* dest, int destStep, int destWidth, int h, const CudaExecutor& ce, cudaStream_t cs = 0);
	cudaError_t lumaSum(int* d_luma, int w, int* h_luma, const CudaExecutor& ce, cudaStream_t cs = 0);
	cudaError_t pyramidAdjust(float* pyramid, int step, int w, int h, float* gamma, const CudaExecutor& ce, cudaStream_t cs = 0);

	cudaError_t warp_back_32f_3(float4* src, int srcStep, float4* dest, int destStep, int w, int h, AffineDataFloat trf, const CudaExecutor& ce, cudaStream_t cs = 0);
	cudaError_t warp_back_32f(float* src, int srcStep, float* dest, int destStep, int w, int h, AffineDataFloat trf, const CudaExecutor& ce, cudaStream_t cs = 0);

	cudaError_t unsharp_32f_3(float4* base, float4* gauss, float4* dest, int step, int w, int h, const CudaExecutor& ce, cudaStream_t cs = 0);

	cudaError_t outputHost(float4* src, int srcStep, uchar* destVuyx, int destStep, int w, int h, const CudaExecutor& ce, cudaStream_t cs = 0);
	cudaError_t outputHostYuv(float4* src, int srcStep, uchar* destVuyx, int destStep, int w, int h, const CudaExecutor& ce, cudaStream_t cs = 0);
	cudaError_t outputNvenc(float4* src, int srcStep, uchar* dest, int stride, int w, int h, const CudaExecutor& ce, cudaStream_t cs = 0);

	cudaError_t remap_downsize_32f(float* src, int srcStep, float* dest, int destStep, int wsrc, int hsrc, const CudaExecutor& ce, cudaStream_t cs = 0);

	cudaError_t filter_32f_h(float* src, float* dest, int srcStep, int w, int h, size_t filterKernelIndex, const CudaExecutor& ce, cudaStream_t cs = 0);
	cudaError_t filter_32f_h_3(float4* src, float4* dest, int step, int w, int h, const CudaExecutor& ce, cudaStream_t cs = 0);

	cudaError_t filter_32f_v(float* src, float* dest, int srcStep, int w, int h, size_t filterKernelIndex, const CudaExecutor& ce, cudaStream_t cs = 0);
	cudaError_t filter_32f_v_3(float4* src, float4* dest, int step, int w, int h, const CudaExecutor& ce, cudaStream_t cs = 0);

	cudaError_t yuv_to_rgba(uchar* src, int srcStep, uchar* dest, int destStep, int w, int h, int4 index, const CudaExecutor& ce, cudaStream_t cs = 0);
	cudaError_t yuv_to_rgba(float4* src, int srcStep, uchar* dest, int destStep, int w, int h, int4 index, const CudaExecutor& ce, cudaStream_t cs = 0);
}
