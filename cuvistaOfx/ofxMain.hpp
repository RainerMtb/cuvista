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

#include <list>
#include <string>
#include <source_location>
#include "ofxMainContext.hpp"

namespace ofx {

	enum class RenderDevice {
		CPU,
		AVX2,
		AVX512,
		OPEN_CL,
		CUDA,
		UNKNOWN,
	};
	inline std::map<RenderDevice, std::string> renderDeviceNames {
		{ RenderDevice::CPU, "CPU" },
		{ RenderDevice::AVX2, "AVX2" },
		{ RenderDevice::AVX512, "AVX512" },
		{ RenderDevice::OPEN_CL, "OPEN_CL" },
		{ RenderDevice::CUDA, "CUDA" },
		{ RenderDevice::UNKNOWN, "UNKNOWN" },
	};

	class ProgressContext;
	class PluginContext;

	struct ParamNames {
		const char* device = "device";
		const char* mode = "mode";
		const char* radius = "radius";
		const char* dbscan = "dbscan";
		const char* zoom = "zoom";
		const char* stabilize = "stabilize";
		const char* info = "info";
		const char* flag = "flag";
		const char* dirtyFlag = "dirtyFlag";
		const char* cheatCode = "cheatCode";
	};
	inline ParamNames paramNames;

	inline std::list<PluginContext*> pluginContextList;
	inline MainContext main;

	PluginContext* getPluginContext(OfxImageEffectHandle effect);
	void openLogger();
}
