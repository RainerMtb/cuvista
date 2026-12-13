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

#include "DeviceInfo.hpp"
#include "CpuFrame.hpp"
#include "AvxFrame.hpp"
#include "clMain.hpp"
#include "CudaFrame.hpp"
#include "DummyFrame.hpp"
#include "MainData.hpp"
#include "MovieFrame.hpp"
#include "NvidiaDriver.hpp"

#include <thread>
#include <format>

extern "C" {
#include "cpuinfo_x86.h" 
}

static cpu_features::X86Info cpuInfo = cpu_features::GetX86Info();


 //CPU Device Info -----------------------------------

DeviceInfoCpu::DeviceInfoCpu() :
	DeviceInfoBase(16384) 
{}

DeviceType DeviceInfoCpu::getType() const {
	return DeviceType::CPU;
}

std::string DeviceInfoCpu::getName() const {
	return std::format("CPU, {}, {} threads", cpuInfo.brand_string, std::to_string(std::thread::hardware_concurrency()));
}

std::string DeviceInfoCpu::getNameShort() const {
	return "Cpu";
}

std::shared_ptr<FrameExecutor> DeviceInfoCpu::create(MainData& data, MovieFrame& frame) {
	return std::make_shared<CpuFrame>(data, *this, frame, frame.mPool);
}


//Avx Device Info -----------------------------------

DeviceInfoAvx::DeviceInfoAvx() :
	DeviceInfoBase(16384) 
{}

DeviceType DeviceInfoAvx::getType() const {
	return DeviceType::AVX;
}

std::string DeviceInfoAvx::getName() const {
	return std::format("AVX 512, {}", cpuInfo.brand_string);
}

std::string DeviceInfoAvx::getNameShort() const {
	return "Avx 512";
}

std::shared_ptr<FrameExecutor> DeviceInfoAvx::create(MainData& data, MovieFrame& frame) {
	return std::make_shared<AvxFrame>(data, *this, frame, frame.mPool);
}

bool DeviceInfoAvx::hasAvx512() const {
	auto features = cpuInfo.features;
	return features.avx512f & features.avx512vl & features.avx512bw & features.avx512dq & features.avx512vbmi2 & features.sse3 & features.avx2;
}

bool DeviceInfoAvx::hasAvx10() const {
	auto features = cpuInfo.features;
	return false; //how to get this from cpu_features ???
}

bool DeviceInfoAvx::hasAvx2() const {
	auto features = cpuInfo.features;
	return features.fma3 & features.avx2;
}



//OPENCL Info -----------------------------------

void DeviceInfoOpenCl::probeOpenCl() {
	cl::probeRuntime(*this);
}

OpenClDevice::OpenClDevice(int64_t maxPixel) :
	DeviceInfoBase(maxPixel) 
{}

DeviceType OpenClDevice::getType() const {
	return DeviceType::OPEN_CL;
}

std::string OpenClDevice::getName() const {
	std::string name = device->getInfo<CL_DEVICE_NAME>();
	std::string vendor = device->getInfo<CL_DEVICE_VENDOR>();
	return std::format("OpenCL, {}, {}", name, vendor);
}

std::string OpenClDevice::getNameShort() const {
	return "OpenCL";
}

std::shared_ptr<FrameExecutor> OpenClDevice::create(MainData& data, MovieFrame& frame) {
	return std::make_shared<OpenClFrame>(data, *this, frame, frame.mPool);
}

std::ostream& operator << (std::ostream& os, const OpenClDevice& info) {
	auto w = info.device->getInfo<CL_DEVICE_IMAGE2D_MAX_WIDTH>();
	auto h = info.device->getInfo<CL_DEVICE_IMAGE2D_MAX_HEIGHT>();
	os << "Device Vendor:        " << info.device->getInfo<CL_DEVICE_VENDOR>() << std::endl;
	os << "Device Name:          " << info.device->getInfo<CL_DEVICE_NAME>() << std::endl;
	os << "Total Global Memory:  " << info.device->getInfo<CL_DEVICE_GLOBAL_MEM_SIZE>() / 1024 / 1024 << " Mb" << std::endl;
	os << "Driver Version        " << info.device->getInfo<CL_DRIVER_VERSION>() << std::endl;
	os << "OpenCL Version:       " << info.versionDevice / 1000 << "." << info.versionDevice % 1000 << std::endl;
	os << "OpenCL C Version:     " << info.versionC / 1000 << "." << info.versionC % 1000 << std::endl;
	os << "Compute Units:        " << info.device->getInfo<CL_DEVICE_MAX_COMPUTE_UNITS>() << std::endl;
	os << "Max Image Size:       " << w << " x " << h << std::endl;

	return os;
}


// Cuda Info -----------------------------------

CudaDevice::CudaDevice(int64_t maxPixel) :
	DeviceInfoCudaBase(maxPixel)
{}

std::ostream& operator << (std::ostream& os, const CudaDevice& info) {
	os << "Device Name:          " << info.props->name << std::endl;
	os << "Compute Version:      " << info.props->major << "." << info.props->minor << std::endl;
	os << "Total Global Memory:  " << info.props->totalGlobalMem / 1024 / 1024 << " Mb" << std::endl;
	os << "Multiprocessor count: " << info.props->multiProcessorCount << std::endl;
	os << "Max Texture Size:     " << info.props->maxTexture2D[0] << " x " << info.props->maxTexture2D[1] << std::endl;
	os << "Shared Mem per Block: " << info.props->sharedMemPerBlock / 1024 << " kb" << std::endl;

	return os;
}

DeviceType CudaDevice::getType() const {
	return DeviceType::CUDA;
}

std::string CudaDevice::getName() const {
	return std::format("Cuda, {}, Compute {}.{}", props->name, props->major, props->minor);
}

bool CudaDevice::operator < (const CudaDevice& other) const {
	return props->major == other.props->major ? props->minor < other.props->minor : props->major < other.props->major;
}

std::string CudaDevice::getNameShort() const {
	std::string name = "Cuda";
	if (cudaDeviceCount > 1) name += " #" + std::to_string(cudaIndex);
	return name;
}

std::shared_ptr<FrameExecutor> CudaDevice::create(MainData& data, MovieFrame& frame) {
	return std::make_shared<CudaFrame>(data, *this, frame, frame.mPool);
}

void DeviceInfoCudaCollection::probeCuda() {
	//check Nvidia Driver
	NvidiaDriverInfo driverInfo = probeNvidiaDriver();
	nvidiaDriverVersion = driverInfo.version;
	nvidiaDriverWarning = driverInfo.warning;

	//check software
	CudaProbeResult res = cudaProbeRuntime();
	mCudaDriverVersion = res.driverVersion;
	mCudaRuntimeVersion = res.runtimeVersion;

	//check available cuda devices
	for (int i = 0; i < res.props.size(); i++) {
		cudaDeviceProp& p = res.props[i];
		CudaDevice cuda(p.sharedMemPerBlock / sizeof(float));
		cuda.props = std::make_shared<cudaDeviceProp>(p);
		cuda.cudaIndex = i;
		cuda.cudaDeviceCount = res.props.size();
		devices.push_back(cuda);
	}

	//sort cuda devices by compute
	std::sort(devices.begin(), devices.end());
}

std::string DeviceInfoCudaCollection::runtimeToString() const {
	return std::to_string(mCudaRuntimeVersion / 1000) + "." + std::to_string(mCudaRuntimeVersion % 1000 / 10);
}

std::string DeviceInfoCudaCollection::driverToString() const {
	return std::to_string(mCudaDriverVersion / 1000) + "." + std::to_string(mCudaDriverVersion % 1000 / 10);
}

std::string DeviceInfoCudaCollection::nvencApiToString() const {
	return std::to_string(nvencVersionApi / 1000) + "." + std::to_string(nvencVersionApi % 1000 / 10);
}

std::string DeviceInfoCudaCollection::nvencDriverToString() const {
	return std::to_string(nvencVersionDriver / 1000) + "." + std::to_string(nvencVersionDriver % 1000 / 10);
}


// Vulkan Info, only for video encoding ----------------------------

DeviceInfoVulkanCollection::DeviceInfoVulkanCollection() :
	DeviceInfoBase(0)
{}

DeviceType DeviceInfoVulkanCollection::getType() const {
	return DeviceType::UNKNOWN;
}

std::string DeviceInfoVulkanCollection::getName() const {
	return "Vulkan encoder";
}

std::string DeviceInfoVulkanCollection::getNameShort() const {
	return "Vulkan encoder";
}

std::shared_ptr<FrameExecutor> DeviceInfoVulkanCollection::create(MainData& data, MovieFrame& frame) {
	return std::make_shared<DummyFrame>(data, *this, frame, frame.mPool);
}


//Null Device -----------------------------------

DeviceInfoNull::DeviceInfoNull() :
	DeviceInfoBase(0) 
{}

DeviceType DeviceInfoNull::getType() const {
	return DeviceType::UNKNOWN;
}

std::string DeviceInfoNull::getName() const {
	return "None";
}

std::string DeviceInfoNull::getNameShort() const {
	return "None";
}

std::shared_ptr<FrameExecutor> DeviceInfoNull::create(MainData& data, MovieFrame& frame) {
	return std::make_shared<DummyFrame>(data, *this, frame, frame.mPool);
}
