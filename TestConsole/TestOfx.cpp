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

#include "TestMain.hpp"

void testOfxRender() {
	AffineTransform trf(1.05, -0.2, 20, -50);
	ThreadPool pool(8);
	ImageRgbaF4 input = ImageRgbaF4::readBmpFile("D:/VideoTest/image.bmp");
	uint64_t crcExpected = 0x5ab1387c66d2ff2;
	auto funcAbort = [] { return false; };

	//cpu
	{
		StridedMat<Float4> src = StridedMat<Float4>::fromData(input.data(), input.height(), input.width(), input.strideInBytes());
		StridedMat<Float4> dest = StridedMat<Float4>::allocate(input.height(), input.width());
		CpuFrame::transform(trf, src, dest, pool, false);
		//dest.as<float>().unpack(4).saveAsBMP("f:/01_cpu.bmp", 1.0f);
		uint64_t crc = dest.crc();
		std::cout << "cpu " << std::hex << crc << std::boolalpha << ", " << (crc == crcExpected) << std::endl;
	}

	//avx512
	{
		StridedMat<Float4> src = StridedMat<Float4>::fromData(input.data(), input.height(), input.width(), input.strideInBytes());
		StridedMat<Float4> dest = StridedMat<Float4>::allocate(input.height(), input.width(), util::alignValue(input.width(), 4));
		AvxFrame::transform(trf, src, dest, pool, false);
		//dest.as<float>().unpack(4).saveAsBMP("f:/02_avx.bmp", 1.0f);
		uint64_t crc = dest.crc();
		std::cout << "avx " << std::hex << crc << std::boolalpha << ", " << (crc == crcExpected) << std::endl;
	}

	//Open Cl
	{
		using namespace cl;

		Platform platform = Platform::getDefault();
		Device device = Device::getDefault();
		Context ctx = Context(device);
		CommandQueue queue = CommandQueue(ctx, device);

		Buffer src = Buffer(ctx, CL_MEM_READ_ONLY, input.sizeInBytes());
		Buffer dest = Buffer(ctx, CL_MEM_WRITE_ONLY, input.sizeInBytes());
		queue.enqueueWriteBuffer(src, CL_FALSE, 0, input.sizeInBytes(), input.data());
		oclBufferTransform(queue, src, dest, input.height(), input.width(), input.strideInBytes() / sizeof(Float4), trf, false, funcAbort);

		Mat<Float4> destMat = Mat<Float4>::allocate(input.height(), input.width());
		queue.enqueueReadBuffer(dest, CL_TRUE, 0, input.sizeInBytes(), destMat.data());
		//destMat.as<float>().unpack(4).saveAsBMP("f:/03_opencl.bmp", 1.0f);
		uint64_t crc = destMat.crc();
		std::cout << "ocl " << std::hex << crc << std::boolalpha << ", " << (crc == crcExpected) << std::endl;
		if (errorLogger().hasError()) errorLogger().printErrors();
	}

	//cuda
	{
		float4* cudaSrc;
		cudaMalloc(&cudaSrc, input.sizeInBytes());
		cudaMemcpy(cudaSrc, input.data(), input.sizeInBytes(), cudaMemcpyDefault);
		cuMatf4 srcMat(cudaSrc, input.height(), input.width(), input.strideInBytes() / 16);
		float4* cudaDest;
		cudaMalloc(&cudaDest, input.sizeInBytes());
		cuMatf4 destMat(cudaDest, input.height(), input.width(), input.strideInBytes() / 16);
		cudaStream_t cs = cudaStreamDefault;
		cudaError_t status = cu::cudaTransform(cs, srcMat, destMat, trf, false, funcAbort);
		//destMat.toMat().as<float>().unpack(4).saveAsBMP("f:/04_cuda.bmp", 1.0f);
		uint64_t crc = destMat.toMat().crc();
		std::cout << "cuda " << std::hex << crc << std::boolalpha << ", " << (crc == crcExpected) << std::endl;
		cudaFree(cudaSrc);
		cudaFree(cudaDest);
	}

	std::cout << "done" << std::endl;
}