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

#include "ofxPluginContext.hpp"
#include "ofxMain.hpp"
#include "ofxGuiInterface.hpp"

#include "util.hpp"
#include "ErrorLogger.hpp"
#include "CpuFrame.hpp"
#include "AvxFrame.hpp"
#include "cuOfxRender.cuh"
#include "clOfxRender.hpp"

using namespace ofx;


const OfxImageFloat& PluginContext::getBanner(int h, int w) {
	ImageSize key = { h, w };
	std::lock_guard lock(main.bannerMutex);
	auto pair = main.bannerMap.try_emplace(key, OfxBanner::bannerSize(h, w));
	if (pair.second) {
		debugLogger().format("new banner {}:{}, count={}", w, h, main.bannerMap.size());
	}
	return pair.first->second;
}


//check and set clip parameters
OfxStatus PluginContext::getClipPreferences(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs) {
	OfxRectD rectStart;
	main.imageEffectSuite->clipGetRegionOfDefinition(mSrcClip, 0, &rectStart);
	mClipWidth = (int) (rectStart.x2 - rectStart.x1);
	mClipHeight = (int) (rectStart.y2 - rectStart.y1);
	//debugLogger().format("clip preferences dim {}:{}", mClipW, mClipH);

	OfxPropertySetHandle clipProperties;
	handleStatus(main.imageEffectSuite->clipGetPropertySet(mSrcClip, &clipProperties));
	handleStatus(main.propertySuite->propSetString(clipProperties, kOfxImageEffectPropSupportedPixelDepths, 2, kOfxBitDepthFloat));
	handleStatus(main.propertySuite->propSetString(clipProperties, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA));
	return kOfxStatOK;;
}


//run stabilization on the clip
OfxStatus PluginContext::stabilize(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs) {
	mCancelRequest = false;
	SptrGui gui = main.guiContext.gui;
	OfxStatus status = kOfxStatOK;

	if (gui->checkNewWindow()) {
		debugLogger().format("stabilize start on thread {}", threadId());
		main.paramSetValue(mParamDirtyFlag, true);
		OfxPropertySetHandle clipProperties;
		status = main.imageEffectSuite->clipGetPropertySet(mSrcClip, &clipProperties);

		double frameRange[2];
		status = main.propertySuite->propGetDoubleN(clipProperties, kOfxImageEffectPropFrameRange, 2, frameRange);
		double frameRate = main.getDouble(clipProperties, kOfxImageEffectPropFrameRate);
		double timelineStart = 0.0;
		double timelineEnd = 0.0;
		status = main.timelineSuite->getTimeBounds(effect, &timelineStart, &timelineEnd);
		int tempAccess = main.getInt(clipProperties, kOfxImageEffectPropTemporalClipAccess);
		double par = main.getDouble(clipProperties, kOfxImagePropPixelAspectRatio);
		std::string pixelDepth = main.getString(clipProperties, kOfxImageEffectPropPixelDepth);
		std::string components = main.getString(clipProperties, kOfxImageEffectPropComponents);

		double radsec = main.getParamValue<double>(mParamRadius);
		int radius = (int) std::round(radsec * frameRate);

		debugLogger().format(
			"clip dim {}:{}, frames {}:{}, timeline {}:{}, fps {:.3f}, par {:.3f}, temp {}, {}, {}", 
			mClipWidth, mClipHeight, frameRange[0], frameRange[1], timelineStart, timelineEnd, frameRate, par, tempAccess, components, pixelDepth
		);

		gui->init();
		ImageRgba inputImage(mClipHeight, mClipWidth);
		mTrajectory.clear();
		bool isCancel = false;

		auto func = [&] {
			for (double time = timelineStart; time <= timelineEnd && isCancel == false && errorLogger().hasNoError(); time += 1.0) {
				//debugLogger().format("frame {}", time);
				OfxPropertySetHandle srcImg = nullptr;
				status = main.imageEffectSuite->clipGetImage(mSrcClip, time, NULL, &srcImg);
				if (srcImg == nullptr || status != kOfxStatOK) throw OfxException("no image, " + status);

				std::string pixelDepth = main.getString(srcImg, kOfxImageEffectPropPixelDepth);
				std::string components = main.getString(srcImg, kOfxImageEffectPropComponents);

				int srcRowBytes = main.getInt(srcImg, kOfxImagePropRowBytes);
				int srcBounds[4];
				status = main.propertySuite->propGetIntN(srcImg, kOfxImagePropBounds, 4, srcBounds);
				void* srcPtr;
				status = main.propertySuite->propGetPointer(srcImg, kOfxImagePropData, 0, &srcPtr);
				int h = srcBounds[3] - srcBounds[1];
				int w = srcBounds[2] - srcBounds[0];
				uint8_t* srcData = static_cast<uint8_t*>(srcPtr);
				//debugLogger().format("time {} image {}:{} stride {} depth {} comp {}", time, w, h, srcRowBytes, pixelDepth, components);

				OfxImageByte srcImage(h, w, srcRowBytes, srcData);
				srcImage.copyTo(inputImage);
				double progress = (time - timelineStart) / (timelineEnd - timelineStart);
				gui->updateProgress(progress, inputImage);

				status = main.imageEffectSuite->clipReleaseImage(srcImg);
				isCancel = gui->isCancelled() || mCancelRequest || main.imageEffectSuite->abort(effect);
			}

			for (int64_t idx = 0; idx < mTrajectory.size(); idx++) {
				mTrajectory.computeSmoothTransform(mClipHeight, mClipWidth, radius, 1.25, idx);
			}

			gui->close(); //send signal to break the event loop
		};
		std::thread thread(func);
		gui->openProgress(); //start the event loop in the gui, blocking call
		thread.join();
		gui->shutdown();

		if (errorLogger().hasError()) {
			main.messageSuite->message(effect, kOfxMessageWarning, "", "Cuvista Error: %s", errorLogger().getErrorMessage().c_str());
			errorLogger().clear();

		} else if (isCancel) {
			debugLogger().log("stabilize cancelled");

		} else {
			debugLogger().format("stabilize done, frames {}:{}", timelineStart, timelineEnd);
			main.paramSetValue(mParamDirtyFlag, false);
			mTimelineStart = (int64_t) timelineStart;
			mTimelineEnd = (int64_t) timelineEnd;

			//set flag parameter for all instances, otherwise preview clip will not render, and we cannot tell which instance is which
			for (PluginContext* pc : pluginContextList) {
				pc->setFlagValue();
			}
		}
	}
	return status;
}


//setup buffers for rendering
OfxStatus PluginContext::renderBegin(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs) {
	return kOfxStatOK;
}


//clear buffers after for rendering
OfxStatus PluginContext::renderEnd(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs) {
	return kOfxStatOK;
}


//render a frame
OfxStatus PluginContext::render(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs) {
	ConsoleTimer timer("render");
	OfxRectI renderWindow;
	double time = main.getDouble(inArgs, kOfxPropTime);
	handleStatus(main.propertySuite->propGetIntN(inArgs, kOfxImageEffectPropRenderWindow, 4, &renderWindow.x1));
	
	//input image
	OfxPropertySetHandle srcImg = nullptr;
	OfxStatus srcStatus = main.imageEffectSuite->clipGetImage(mSrcClip, time, NULL, &srcImg);
	if (srcStatus != kOfxStatOK) {
		debugLogger().log("error: no input image");
		return kOfxStatFailed;
	}

	OfxRectI srcBounds;
	void* srcPtr = nullptr;
	int srcRowBytes = main.getInt(srcImg, kOfxImagePropRowBytes);
	main.propertySuite->propGetIntN(srcImg, kOfxImagePropBounds, 4, &srcBounds.x1);
	main.propertySuite->propGetPointer(srcImg, kOfxImagePropData, 0, &srcPtr);
	int srcH = srcBounds.y2 - srcBounds.y1;
	int srcW = srcBounds.x2 - srcBounds.x1;
	std::string srcPixelDepth = main.getString(srcImg, kOfxImageEffectPropPixelDepth);
	std::string srcComponents = main.getString(srcImg, kOfxImageEffectPropComponents);

	//output image
	OfxPropertySetHandle destImg = nullptr;
	OfxStatus destStatus = main.imageEffectSuite->clipGetImage(mDestClip, time, NULL, &destImg);
	if (destStatus != kOfxStatOK) {
		debugLogger().log("error: no output image");
		return kOfxStatFailed;
	}

	OfxRectI destBounds;
	void* destPtr = nullptr;
	int destRowBytes = main.getInt(destImg, kOfxImagePropRowBytes);
	main.propertySuite->propGetIntN(destImg, kOfxImagePropBounds, 4, &destBounds.x1);
	main.propertySuite->propGetPointer(destImg, kOfxImagePropData, 0, &destPtr);
	int destH = destBounds.y2 - destBounds.y1;
	int destW = destBounds.x2 - destBounds.x1;
	std::string destPixelDepth = main.getString(srcImg, kOfxImageEffectPropPixelDepth);
	std::string destComponents = main.getString(srcImg, kOfxImageEffectPropComponents);

	OfxRectD rectStart;
	main.imageEffectSuite->clipGetRegionOfDefinition(mSrcClip, 0, &rectStart);
	int clipW = (int) (rectStart.x2 - rectStart.x1);
	int clipH = (int) (rectStart.y2 - rectStart.y1);

	//render status from host
	int isPreview = 0;
	isPreview &= main.getIntOrDefault(0, inArgs, kOfxImageEffectPropRenderQualityDraft);
	isPreview &= main.getIntOrDefault(0, inArgs, kOfxImageEffectPropThumbnailRender);

	double renderScale[2];
	handleStatus(main.propertySuite->propGetDoubleN(inArgs, kOfxImageEffectPropRenderScale, 2, renderScale));
	if (renderScale[0] < 0.25 || renderScale[1] < 0.25) {
		isPreview = 1;
	}

	//check rendering device
	RenderDevice renderDevice = RenderDevice::CPU;
	if (main.mData.hasAvx512() && srcRowBytes % 64 == 0 && destRowBytes % 64 == 0)
		renderDevice = RenderDevice::AVX512;
	if (main.getIntOrDefault(0, inArgs, kOfxImageEffectPropOpenCLEnabled))
		renderDevice = RenderDevice::OPEN_CL;
	if (main.getIntOrDefault(0, inArgs, kOfxImageEffectPropCudaEnabled) && destRowBytes % 32 == 0 && srcRowBytes % 32 == 0)
		renderDevice = RenderDevice::CUDA;

	//check properties
	bool isSame = true;
	isSame &= srcW == destW && srcH == destH;
	isSame &= srcPixelDepth == kOfxBitDepthFloat && destPixelDepth == kOfxBitDepthFloat;
	isSame &= srcComponents == kOfxImageComponentRGBA && destComponents == kOfxImageComponentRGBA;
	isSame &= srcRowBytes == destRowBytes;

	//shall we render and output frame or show the banner
	int dirtyFlag = main.getParamValue<int>(mParamDirtyFlag);

	//zoom for this frame
	double zoom = main.getParamValueAtTime<double>(mParamZoom, time);

	//debug message
	debugLogger().format(
		"render ctx={} dev={} dirty={:s} frame={} clip={}:{} src={}:{} dest={}:{}, renderScale={:.3f}:{:.3f}, thread={}", 
		mPluginIndex, renderDeviceNames[renderDevice], dirtyFlag == 1, time, clipW, clipH, srcW, srcH, destW, destH, renderScale[0], renderScale[1], threadId()
	);

	if (isSame) {
		renderFunc(effect, inArgs, outArgs, renderDevice, srcPtr, destPtr, time, zoom, srcH, srcW, srcRowBytes, renderScale, dirtyFlag, isPreview);

	} else {
		errorLogger().logError("invalid properties for input and output frame");
	}

	//check after render
	OfxStatus returnStatus = kOfxStatOK;
	if (errorLogger().hasError()) {
		for (const ErrorEntry& entry : errorLogger().getErrors()) {
			debugLogger().log(entry.msg);
		}
		returnStatus = kOfxStatFailed;
	}

	// release images
	main.imageEffectSuite->clipReleaseImage(destImg);
	main.imageEffectSuite->clipReleaseImage(srcImg);
	return returnStatus;
}


void PluginContext::renderFunc(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs, RenderDevice renderDevice,
	void* srcPtr, void* destPtr, double time, double zoom, int h, int w, int rowBytes, double renderScale[2], int isDirty, int isPreview) 
{
	//check for abort call from host
	auto funcAbort = [&] {
		int abort = main.imageEffectSuite->abort(effect);
		if (abort) debugLogger().log("render abort");
		return abort;
	};

	//transform
	int64_t frameIndex = int64_t(time) - mTimelineStart;
	double dx = 20 * renderScale[0];
	double dy = -50 * renderScale[1];
	AffineTransform trf(zoom, -0.2, dx, dy);

	//get banner
	const OfxImageFloat& banner = getBanner(h, w);
	int bannerOffset = int(time * 4) % w;
	int bannerY = (h - banner.height()) / 2;
	float bannerAlpha = 0.6f;

	if (renderDevice == RenderDevice::CUDA) {
		//----------------- render with cuda ----------------------------
		void* cudaStreamPtr;
		main.propertySuite->propGetPointer(inArgs, kOfxImageEffectPropCudaStream, 0, &cudaStreamPtr);
		cudaStream_t cs = static_cast<cudaStream_t>(cudaStreamPtr);

		//source and destination frames
		cuMatf4 srcMat(srcPtr, h, w, rowBytes / sizeof(float4));
		cuMatf4 destMat(destPtr, h, w, rowBytes / sizeof(float4));

		if (isDirty) {
			cu::cudaRenderBanner(cs, srcMat, destMat, banner, bannerOffset, bannerY, bannerAlpha);

		} else {
			cu::cudaTransform(cs, srcMat, destMat, trf, isPreview);
		}

	} else if (renderDevice == RenderDevice::OPEN_CL) {
		//----------------- render with opencl ----------------------------
		void* cl_queue_ptr;
		main.propertySuite->propGetPointer(inArgs, kOfxImageEffectPropOpenCLCommandQueue, 0, &cl_queue_ptr);
		cl_command_queue cl_queue = static_cast<cl_command_queue>(cl_queue_ptr);
		cl::CommandQueue queue(cl_queue, true); //do not delete the command queue on exit, is handled by host

		cl::Buffer srcBuffer(static_cast<cl_mem>(srcPtr), true);
		cl::Buffer destBuffer(static_cast<cl_mem>(destPtr), true);

		if (isDirty) {
			cl::oclBufferRenderBanner(queue, srcBuffer, destBuffer, h, w, rowBytes / sizeof(float4), banner, bannerOffset, bannerY, bannerAlpha);

		} else {
			cl::oclBufferTransform(queue, srcBuffer, destBuffer, h, w, rowBytes / sizeof(float4), trf, isPreview);
		}

	} else if (renderDevice == RenderDevice::AVX512) {
		//----------------- render with avx512 ----------------------------
		if (isDirty) {
			OfxImageFloat destImage(h, w, rowBytes, destPtr);
			std::memcpy(destPtr, srcPtr, h * rowBytes);
			AvxFrame::renderBanner(destImage, banner, main.mPool, bannerOffset, bannerY, bannerAlpha);

		} else {
			StridedMat<Float4> srcMat = StridedMat<Float4>::fromData(srcPtr, h, w, rowBytes);
			StridedMat<Float4> destMat = StridedMat<Float4>::fromData(destPtr, h, w, rowBytes);
			std::memset(destPtr, 0, h * rowBytes);
			AvxFrame::transform(trf, srcMat, destMat, main.mPool, isPreview);
		}

	} else if (renderDevice == RenderDevice::CPU) {
		//----------------- render with cpu ----------------------------
		if (isDirty) {
			OfxImageFloat destImage(h, w, rowBytes, destPtr);
			std::memcpy(destPtr, srcPtr, h * rowBytes);

			//insert banner
			if (funcAbort() == false) {
				banner.copyTo(0, bannerOffset, banner.height(), w, destImage, bannerY, 0, bannerAlpha);
			}

		} else {
			//source and destination frames
			StridedMat<Float4> srcMat = StridedMat<Float4>::fromData(srcPtr, h, w, rowBytes);
			StridedMat<Float4> destMat = StridedMat<Float4>::fromData(destPtr, h, w, rowBytes);
			std::memset(destPtr, 0, h * rowBytes);

			if (funcAbort() == false) {
				CpuFrame::transform(trf, srcMat, destMat, main.mPool, isPreview, funcAbort);
			}
		}

	} else {
		errorLogger().logError("invalid render device selection");
	}
}


std::string PluginContext::contextInfo(OfxImageEffectHandle effect) {
	double frameRange[2];
	double timelineStart = 0.0;
	double timelineEnd = 0.0;
	OfxStatus status;

	//host info
	std::string hasOclRenderBuffer = main.getStringOrDefault("false", main.host->host, kOfxImageEffectPropOpenCLRenderSupported);
	std::string hasOclRenderImages = main.getStringOrDefault("false", main.host->host, kOfxImageEffectPropOpenCLSupported);
	std::string hasCudaRender = main.getStringOrDefault("false", main.host->host, kOfxImageEffectPropCudaRenderSupported);
	
	std::string hostInfo = std::format(
		"Plugin Host:\n{}, Api Version {}\nRender OpenCl Buffer: {}\nRender OpenCl Images: {}\nRender Cuda: {}",
		main.hostName, main.hostApiVersion, hasOclRenderBuffer, hasOclRenderImages, hasCudaRender
	);

	//clip info
	OfxPropertySetHandle clipProperties;
	status = main.imageEffectSuite->clipGetPropertySet(mSrcClip, &clipProperties);
	status = main.propertySuite->propGetDoubleN(clipProperties, kOfxImageEffectPropFrameRange, 2, frameRange);
	double frameRate = main.getDouble(clipProperties, kOfxImageEffectPropFrameRate);
	status = main.timelineSuite->getTimeBounds(effect, &timelineStart, &timelineEnd);
	double par = main.getDouble(clipProperties, kOfxImagePropPixelAspectRatio);

	std::string clipInfo = std::format("Current Clip:\nFrame Size: {} x {}, frames: {}, fps: {:.3f}, par: {:.3f}\nCurrent Timeline from {} to {}\n\n",
		mClipWidth, mClipHeight, frameRange[1] - frameRange[0], frameRate, par, timelineStart, timelineEnd
	);

	return hostInfo + "\n\n" + clipInfo;
}


void PluginContext::showInfo(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs) {
	SptrGui gui = main.guiContext.gui;
	if (gui->checkNewWindow()) {
		debugLogger().log("info show");

		std::string strInfo = contextInfo(effect) + main.mData.showDeviceInfo();
		gui->init();
		gui->openInfo(strInfo);
		gui->shutdown();
		debugLogger().log("info done");
	}
}


void PluginContext::setFlagValue() {
	int flagValue = main.getParamValue<int>(mParamFlag);
	main.paramSetValue(mParamFlag, flagValue + 1);
}


void PluginContext::setDeviceIndex(int index) {
	main.paramSetValue(mParamDevice, index);
}


//---------------------------------------------------------------------------------

InfoPrinter::InfoPrinter(SptrGui gui) :
	gui { gui }
{}

void InfoPrinter::print(const std::string& str) {
	gui->updateInfo(str);
}

void InfoPrinter::printNewLine() {
	gui->updateInfo("\n");
}
