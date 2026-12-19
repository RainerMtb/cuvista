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

#include <span>

#include "DeviceInfoBase.hpp"
#include "ThreadPoolBase.hpp"
#include "ImageClasses.hpp"
#include "CoreData.hpp"

template <class T> class Mat;
class MovieFrame;
class AffineTransform;

using namespace im;


class FrameExecutor {

public:
	CoreData& mData;
	DeviceInfoBase& mDeviceInfo;
	MovieFrame& mFrame;
	ThreadPoolBase& mPool;

	FrameExecutor(CoreData& data, DeviceInfoBase& deviceInfo, MovieFrame& frame, ThreadPoolBase& pool) :
		mData { data },
		mDeviceInfo { deviceInfo },
		mFrame { frame },
		mPool { pool } 
	{}
	
	//initialize frame executor on its device
	virtual void init() {}
	//get storage where to decode next input frame
	virtual Image8& inputDestination(int64_t frameIndex) = 0;
	//place input frame into executor storage
	virtual void inputData(int64_t frameIndex) = 0;
	//set up image pyramid
	virtual void createPyramid(int64_t frameIndex, std::span<int> hist, AffineDataFloat trf = {}, bool warp = false) = 0;
	//adjust gamma of pyramid
	virtual void adjustPyramid(int64_t frameIndex, std::span<float> lutGamma) = 0;
	//start computation asynchronously
	virtual void computeStart(int64_t frameIndex, std::span<PointResult> results) = 0;
	//complete computation and get results
	virtual void computeTerminate(int64_t frameIndex, std::span<PointResult> results) = 0;
	//prepare data for output to writer
	virtual void outputData(int64_t frameIndex, AffineDataFloat trf) = 0;
	//prepare data for encoding on cpu
	virtual void getOutput(int64_t frameIndex, Image8& image) const = 0;
	//prepare data for encoding on cuda
	virtual bool getOutput(int64_t frameIndex, Image8& image, int nv12stride, unsigned char* cudaNv12ptr) const = 0;
	//get transformed image as Mat<float> for debugging
	virtual Mat<float> getTransformedOutput() const = 0;
	//get image pyramid as Mat<float> for debugging
	virtual Mat<float> getPyramid(int64_t frameIndex) const = 0;
	//get input image as stored in frame buffers
	virtual void getInput(int64_t frameIndex, Image8& image) const = 0;
	//stretch image to square pixels
	virtual void stretchImage(const Image8& srcImage, Image8& destImage, const ImageStretcher& stretcher) const { srcImage.stretchTo(destImage, stretcher, mPool); }
	//destructor
	virtual ~FrameExecutor() = default;

	//identify executor type
	DeviceType getType() const { return mDeviceInfo.getType(); }

	//compute resulting transform for this frame
	const AffineTransform& computeTransform(std::span<PointResult> results, int64_t frameIndex);
};