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

#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <cassert>
#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <source_location>

#include "Mat.hpp"


void __syncthreads();
void __trap();

namespace cu {
	//check if first thread is running
	__device__ bool firstThread();

	//get time from register
	__device__ int64_t globaltimer();

	//memory copy on device
	__device__ void memcpy(void* dest, const void* src, size_t count);

	//clamp value on device
	__device__ double clamp(double val, double lo, double hi);

	//write data from device pointer to file for debugging
	template <class T> void writeDeviceDataToFile(const T* devData, size_t h, size_t wCount, size_t stride, const std::string& path) {
		cudaDeviceSynchronize();
		std::vector<T> hostData(h * wCount);
		cudaMemcpy2D(hostData.data(), sizeof(T) * wCount, devData, sizeof(T) * stride, sizeof(T) * wCount, h, cudaMemcpyDeviceToHost);
		std::ofstream file(path, std::ios::binary);
		file.write(reinterpret_cast<char*>(&h), sizeof(size_t));
		file.write(reinterpret_cast<char*>(&wCount), sizeof(size_t));
		size_t sizT = sizeof(T);
		file.write(reinterpret_cast<char*>(&sizT), sizeof(size_t));
		file.write(reinterpret_cast<char*>(hostData.data()), hostData.size() * sizeof(T));
	}

	//-----------------------------------
	//matrix implementation in device code
	template <class T> class cuMat {

	public:
		int h, w, stride;
		T* data;

		__host__ __device__ cuMat(T* data, int h, int w, int stride) :
			data { data }, h { h }, w { w }, stride { stride }
		{}

		__host__ __device__ cuMat(void* data, int h, int w, int stride) :
			cuMat(static_cast<T*>(data), h, w, stride)
		{}

		__host__ __device__ cuMat() :
			data { nullptr }, h { 0 }, w { 0 }, stride { 0 }
		{}

		__device__ T& at(int row, int col) {
			assert(row >= 0 && col >= 0 && row < h && col < w);
			return data[row * stride + col];
		}

		__device__ const T& at(int row, int col) const {
			assert(row >= 0 && col >= 0 && row < h && col < w);
			return data[row * stride + col];
		}

		__host__ __device__ T* addr(int row, int col) {
			assert(row >= 0 && col >= 0 && row < h && col < w);
			return data + row * stride + col;
		}

		__host__ __device__ const T* addr(int row, int col) const {
			assert(row >= 0 && col >= 0 && row < h && col < w);
			return data + row * stride + col;
		}

		__host__ __device__ size_t strideInBytes() const {
			return stride * sizeof(T);
		}

		__device__ T* row(int row) {
			assert(row >= 0 && row < h);
			return data + row * stride;
		}

		__device__ void toConsole(int digits = 6, const char* title = "") const {
			if (firstThread()) {
				if (*title) printf("\n%s = ", title); //print title if present
				printf("[\n");

				int d = clamp(digits, 0, 25);
				char fmt[] = " %.??f  "; //replace ?? with numbers
				fmt[3] = (char) (48 + d / 10);
				fmt[4] = (char) (48 + d % 10);
				for (int r = 0; r < h && r < 80; r++) {
					for (int c = 0; c < w && c < 30; c++) {
						const T& val = at(r, c);
						printf(val < 0.0 ? fmt + 1 : fmt, val); //positive values with a leading space
					}
					printf("\n");
				}
				printf("]\n");
			}
			__syncthreads();
		}

		__host__ void saveAsBinary(const std::string& filename) const {
			writeDeviceDataToFile(data, h, w, stride, filename);
		}

		__host__ Mat<T> toMat() const {
			Mat<T> out = Mat<T>::allocate(h, w);
			cudaError_t status = cudaMemcpy2D(out.data(), out.cols() * sizeof(T), data, stride * sizeof(T), w * sizeof(T), h, cudaMemcpyDefault);
			return out;
		}
	};


	//store data from device for debugging on host
	struct DebugData {
		double* d_data;
		size_t maxSize = 1024 * 256; //number of doubles
	};


	//store data for later debugging
	template <class T> __device__ bool storeDebugData(double* debugData, size_t maxSize, size_t h, size_t w, T* data) {
		double siz = debugData[0]; //first value contains size in byte in double
		if (siz + h * w + 2 > maxSize) return false; //check max allowed size
		double* ptr = debugData + (size_t) siz + 1; //pointer to start this data at
		*ptr++ = h; //first value per dataset is height
		*ptr++ = w; //second value per dataset is width
		for (int i = 0; i < h * w; i++) *ptr++ = data[i]; //actual data
		debugData[0] += h * w + 2; //update size
	}

	void handleStatus(cudaError_t status, const std::string& message = "", std::source_location location = std::source_location::current());
}

using uchar = unsigned char;
using uint = unsigned int;
using cuMatf = cu::cuMat<float>;
using cuMatf4 = cu::cuMat<float4>;
using cuMatc = cu::cuMat<uchar>;
using cuMati = cu::cuMat<int>;


__device__ constexpr float4 operator * (const float4& a, float b) {
	return { a.x * b, a.y * b, a.z * b, a.w * b };
}

__device__ constexpr float4 operator * (float a, const float4& b) {
	return { a * b.x, a * b.y, a * b.z, a * b.w };
}

__device__ constexpr float4 operator + (const float4& a, const float4& b) {
	return { a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w };
}

__device__ constexpr float4 operator + (const float4& a, float b) {
	return { a.x + b, a.y + b, a.z + b, a.w + b };
}

__device__ constexpr float4 operator - (const float4& a, const float4& b) {
	return { a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w };
}

__device__ constexpr float4 operator - (const float4& a, float b) {
	return { a.x - b, a.y - b, a.z - b, a.w - b };
}
