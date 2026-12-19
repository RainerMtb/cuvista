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

#include <map>
#include <mutex>
#include "ofxGuiInterface.hpp"
#include "ofxUtil.hpp"
#include "MainData.hpp"
#include "ThreadPool.hpp"

namespace ofx {

	enum class PluginState {
		STARTED,
		LOADED,
		DESCRIBED,
		DESCRIBED_IN_CONTEXT,
		UNLOADED,
		UNKNOWN,
	};

	class MainContext {

	private:
		bool guiLoadLibrary(OfxGuiContext& guiContext);
		void guiFreeLibrary(OfxGuiContext& guiContext);
		void setupParameters(OfxParamSetHandle paramSet);

	public:
		std::vector<Float4> filterKernel4 = {
			{ 0.0625f,  0.0625f,  0.0625f, 0.0f  },
			{ 0.25f,    0.25f,    0.25f,   0.25f },
			{ 0.375f,   0.375f,   0.375f,  0.5f  },
			{ 0.25f,    0.25f,    0.25f,   0.25f },
			{ 0.0625f,  0.0625f,  0.0625f, 0.0f  }
		};
		Quartet unsharp4 = { 0.4f, 0.4f, 0.4f, 0.3f };

		std::mutex bannerMutex;
		std::map<ImageSize, OfxBanner> bannerMap;

		const OfxHost* host = nullptr;
		int pluginIndex = 0;
		PluginState pluginState = PluginState::UNKNOWN;

		OfxPropertySuiteV1* propertySuite = nullptr;
		OfxImageEffectSuiteV1* imageEffectSuite = nullptr;
		OfxParameterSuiteV1* parameterSuite = nullptr;
		OfxTimeLineSuiteV1* timelineSuite = nullptr;
		OfxMessageSuiteV1* messageSuite = nullptr;
		OfxMultiThreadSuiteV1* multiThreadSuite = nullptr;

		OfxGuiContext guiContext;
		std::string hostName;
		std::string hostApiVersion;
		std::vector<int> hostApiVersionNumbers;
		unsigned int cpuCount = 0;

		MainData mData;
		ThreadPool mPool = ThreadPool(std::thread::hardware_concurrency() * 2 / 3);

		std::string getString(OfxPropertySetHandle handle, const char* id, 
			int index = 0, StatusHandling handling = StatusHandling::DEBUG, std::source_location location = std::source_location::current());
		double getDouble(OfxPropertySetHandle handle, const char* id, 
			int index = 0, StatusHandling handling = StatusHandling::DEBUG, std::source_location location = std::source_location::current());
		int getInt(OfxPropertySetHandle handle, const char* id, 
			int index = 0, StatusHandling handling = StatusHandling::DEBUG, std::source_location location = std::source_location::current());

		int getIntOrDefault(int defaultValue, OfxPropertySetHandle handle, const char* id, int index = 0);
		double getDoubleOrDefault(double defaultValue, OfxPropertySetHandle handle, const char* id, int index = 0);
		std::string getStringOrDefault(std::string defaultValue, OfxPropertySetHandle handle, const char* id, int index = 0);

		template <class T> T getParamValue(OfxParamHandle handle, StatusHandling handling = StatusHandling::DEBUG) {
			T value;
			handleStatus(parameterSuite->paramGetValue(handle, &value), handling);
			return value;
		}

		template <class T> T getParamValueAtTime(OfxParamHandle handle, OfxTime time, StatusHandling handling = StatusHandling::DEBUG) {
			T value;
			handleStatus(parameterSuite->paramGetValueAtTime(handle, time, &value), handling);
			return value;
		}

		template <class T> void paramSetValue(OfxParamHandle handle, T value, StatusHandling handling = StatusHandling::DEBUG) {
			handleStatus(parameterSuite->paramSetValue(handle, value), handling);
		}

		OfxStatus actionLoad(OfxImageEffectHandle effect);
		OfxStatus actionDescribe(OfxImageEffectHandle effect);
		OfxStatus actionDescribeInContext(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs);
		OfxStatus actionCreateInstance(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs);
		OfxStatus actionFramesNeeded(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs);
		OfxStatus actionInstanceChanged(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs);
		OfxStatus actionBeginSequenceRender(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs);
		OfxStatus actionRender(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs);
		OfxStatus actionEndSequenceRender(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs);
		OfxStatus actionUnload();
	};
}
