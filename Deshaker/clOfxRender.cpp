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

#include "clOfxRender.hpp"
#include "ErrorLogger.hpp"
#include <map>
#include <mutex>

using namespace cl;
using namespace im;

static std::mutex mutex;
static std::map<Device, KernelContext, DeviceComparator> kernelsMap;

//rendering can be called on different OpenCl devices, therefore cache compiled kernels per device
static const KernelContext& getKernels(CommandQueue queue) {
	std::lock_guard lock(mutex);
	Device device = queue.getInfo<CL_QUEUE_DEVICE>();
	auto pair = kernelsMap.try_emplace(device);
	KernelContext& kctx = pair.first->second;
	if (pair.second) {
		debugLogger().format("opencl compile render kernels for '{}'", device.getInfo<CL_DEVICE_NAME>());
		kctx.ctx = queue.getInfo<CL_QUEUE_CONTEXT>();
		kctx.program = Program(kctx.ctx, kernelsOfxRender, true);
		kctx.kernelBufferRenderBanner = Kernel(kctx.program, "renderBanner");
		kctx.kernelBufferTransform = Kernel(kctx.program, "transform");
	}
	return kctx;
}

bool DeviceComparator::operator () (const Device& a, const Device& b) const {
	return a.get() < b.get();
}


//--------------------------------------------------------------------------

void cl::oclBufferRenderBanner(CommandQueue queue, Buffer src, Buffer dest, int h, int w, int stride, const ImageFloat& banner, int bannerOffset, int bannerY, float alpha) {
	size_t srcSize = src.getInfo<CL_MEM_SIZE>();
	size_t destSize = dest.getInfo<CL_MEM_SIZE>();
	assert(destSize >= srcSize && destSize && srcSize >= h * w * 16 && "invalid buffer sizes");

	try {
		//copy input to output
		queue.enqueueCopyBuffer(src, dest, 0, 0, srcSize);

		//write banner
		KernelContext kctx = getKernels(queue);
		size_t wbytes = w * sizeof(Float4);
		Buffer bannerBuffer(kctx.ctx, CL_MEM_READ_ONLY, wbytes * banner.height());
		queue.enqueueWriteBufferRect(bannerBuffer, CL_FALSE, Size2(), Size2(), Size2(wbytes, 1ull * banner.height()), wbytes, 0, banner.strideInBytes(), 0, banner.data() + bannerOffset);

		Kernel kernel = kctx.kernelBufferRenderBanner;
		kernel.setArg(0, bannerBuffer);
		kernel.setArg(1, dest);
		kernel.setArg(2, bannerY);
		kernel.setArg(3, alpha);
		kernel.setArg(4, stride);
		queue.enqueueNDRangeKernel(kernel, NullRange, NDRange(w, banner.height()));

	} catch (const BuildError& err) {
		for (auto& data : err.getBuildLog()) {
			errorLogger().logError("OpenCL build error:\n", data.second.c_str());
		}

	} catch (const Error& err) {
		errorLogger().logError("OpenCL error: ", err.what());
	}
}

void cl::oclBufferTransform(CommandQueue queue, Buffer src, Buffer dest, int h, int w, int stride, AffineDataFloat trf, bool isPreview, std::function<bool()> isAbort) {
	size_t srcSize = src.getInfo<CL_MEM_SIZE>();
	size_t destSize = dest.getInfo<CL_MEM_SIZE>();
	assert(destSize >= srcSize && destSize && srcSize >= h * w * 16 && "invalid buffer sizes");

	try {
		//fill output image with black
		queue.enqueueFillBuffer(dest, 0, 0, srcSize);

		//transform image
		cl_float8 cltrf = { trf.m00, trf.m01, trf.m02, trf.m10, trf.m11, trf.m12 };
		Kernel kernel = getKernels(queue).kernelBufferTransform;
		kernel.setArg(0, src);
		kernel.setArg(1, dest);
		kernel.setArg(2, cltrf);
		kernel.setArg(3, stride);
		queue.enqueueNDRangeKernel(kernel, NullRange, NDRange(w, h));

	} catch (const BuildError& err) {
		for (auto& data : err.getBuildLog()) {
			errorLogger().logError("OpenCL build error:\n", data.second.c_str());
		}

	} catch (const Error& err) {
		errorLogger().logError("OpenCL error: ", err.what());
	}
}
