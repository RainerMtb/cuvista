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

#include "cuOfxRender.cuh"

using namespace im;

__global__ void renderBanner(cuMatf4 bannerMat, cuMatf4 destMat, int bannerOffset, int bannerY, float alpha) {
	uint x = blockIdx.x * blockDim.x + threadIdx.x;
	uint y = blockIdx.y * blockDim.y + threadIdx.y;

	if (x < destMat.w && y < bannerMat.h) {
		float4& dest = destMat.at(y + bannerY, x);
		const float4& src = bannerMat.at(y, x + bannerOffset);
		dest.x = dest.x * (1.0f - alpha) + src.x * alpha;
		dest.y = dest.y * (1.0f - alpha) + src.y * alpha;
		dest.z = dest.z * (1.0f - alpha) + src.z * alpha;
		dest.w = dest.w * (1.0f - alpha) + alpha;
	}
}

cudaError_t cu::cudaRenderBanner(void* cudaStreamPtr, const cuMatf4& src, cuMatf4& dest, const ImageBase<float>& banner, int bannerOffset, int bannerY, float alpha) {
	cudaStream_t cs = static_cast<cudaStream_t>(cudaStreamPtr);

	//copy input to output
	handleStatus(cudaMemcpy2DAsync(dest.data, dest.strideInBytes(), src.data, src.strideInBytes(), src.w * sizeof(float4), src.h, cudaMemcpyDeviceToDevice, cs));

	//copy banner image to cuda device
	float4* d_banner;
	handleStatus(cudaMallocAsync(&d_banner, banner.sizeInBytes(), cs));
	handleStatus(cudaMemcpyAsync(d_banner, banner.data(), banner.sizeInBytes(), cudaMemcpyHostToDevice, cs));

	//copy banner into frame
	cuMatf4 bannerMat(d_banner, banner.height(), banner.width(), banner.strideInBytes() / sizeof(float4));
	cuMatf4 destMat(dest.data, dest.h, dest.w, dest.stride);
	dim3 threads(256, 1, 1);
	dim3 blocks((src.w + threads.x + 1) / threads.x, banner.height(), 1);
	renderBanner << <blocks, threads, 0, cs >> > (bannerMat, destMat, bannerOffset, bannerY, alpha);

	//clenup
	handleStatus(cudaFreeAsync(d_banner, cs));
	return cudaGetLastError();
}

__device__ float4 interpCubic(const float4* p, float x) {
	return p[1] + 0.5f * x * (p[2] - p[0] + x * (2.0f * p[0] - 5.0f * p[1] + 4.0f * p[2] - p[3] + x * (3.0f * (p[1] - p[2]) + p[3] - p[0])));
}

__global__ void renderImage(cudaTextureObject_t src, cuMatf4 dest, AffineDataFloat trf) {
	uint x = blockIdx.x * blockDim.x + threadIdx.x;
	uint y = blockIdx.y * blockDim.y + threadIdx.y;

	float xx = fmaf(x, trf.m00, fmaf(y, trf.m01, trf.m02));
	float yy = fmaf(x, trf.m10, fmaf(y, trf.m11, trf.m12));
	if (x < dest.w && y < dest.h && xx >= 0.0f && xx <= dest.w - 1 && yy >= 0.0f && yy <= dest.h - 1) {
		float flx = floorf(xx);
		float fly = floorf(yy);
		float dx = xx - flx;
		float dy = yy - fly;
		float4 result[4];
		float4 work[4];
		for (int r = 0; r < 4; r++) {
			for (int c = 0; c < 4; c++) {
				work[c] = tex2D<float4>(src, flx - 1 + c, fly - 1 + r);
			}
			result[r] = interpCubic(work, dx);
		}
		dest.at(y, x) = interpCubic(result, dy);
	}
}

cudaError_t cu::cudaTransform(void* cudaStreamPtr, const cuMatf4& src, cuMatf4& dest, AffineDataFloat trf, bool isPreview) {
	cudaStream_t cs = static_cast<cudaStream_t>(cudaStreamPtr);

	//clear output image
	handleStatus(cudaMemsetAsync(dest.data, 0, dest.h * dest.strideInBytes(), cs));

	//input texture
	cudaResourceDesc resDesc {};
	resDesc.resType = cudaResourceTypePitch2D;
	resDesc.res.pitch2D.devPtr = src.data;
	resDesc.res.pitch2D.width = src.w;
	resDesc.res.pitch2D.height = src.h;
	resDesc.res.pitch2D.pitchInBytes = src.strideInBytes();
	resDesc.res.pitch2D.desc = cudaCreateChannelDesc<float4>();

	//texture object parameters
	cudaTextureDesc texDesc {};
	texDesc.addressMode[0] = cudaAddressModeClamp;
	texDesc.addressMode[1] = cudaAddressModeClamp;
	texDesc.filterMode = cudaFilterModePoint;

	//texture object
	cudaTextureObject_t tex;
	handleStatus(cudaCreateTextureObject(&tex, &resDesc, &texDesc, NULL));

	dim3 threads(256, 1, 1);
	dim3 blocks((dest.w + threads.x + 1) / threads.x, dest.h, 1);
	renderImage << <blocks, threads, 0, cs >> > (tex, dest, trf);

	//destroy texture
	handleStatus(cudaDestroyTextureObject(tex));

	return cudaGetLastError();
}

/*
bool cu::cudaCheckImage(void* imagePtr, int imagePitch) {
	int device;
	handleStatus(cudaGetDevice(&device));
	int textureAlignment;
	handleStatus(cudaDeviceGetAttribute(&textureAlignment, cudaDevAttrTextureAlignment, device));
	int texturePitchAlignment;
	handleStatus(cudaDeviceGetAttribute(&texturePitchAlignment, cudaDevAttrTexturePitchAlignment, device));
	return true;
}
*/