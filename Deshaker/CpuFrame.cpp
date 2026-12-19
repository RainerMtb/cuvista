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

#include "CpuFrame.hpp"
#include "MovieFrame.hpp"
#include "BaseData.hpp"

//constructor
CpuFrame::CpuFrame(MainData& data, DeviceInfoBase& deviceInfo, MovieFrame& frame, ThreadPoolBase& pool) :
	FrameExecutor(data, deviceInfo, frame, pool)
{}

//construct data for one pyramid
CpuFrame::CpuPyramid::CpuPyramid(CoreData& data) {
	//allocate matrices for pyramid
	for (int z = 0; z <= data.zMax; z++) {
		int hz = data.h >> z;
		int wz = data.w >> z;
		mY.push_back(Matf::allocate(hz, wz));
	}
}

void CpuFrame::init() {
	assert(mDeviceInfo.getType() == DeviceType::CPU && "device type must be CPU here");

	//buffer to hold input frames in vuyx format
	mReadBuffer = ImageYuv(mData.h, mData.w, mData.stride);
	for (int i = 0; i < mData.bufferCount; i++) mInput.emplace_back(mData.h, mData.w, mData.stride);

	//init pyramid structures
	for (int i = 0; i < mData.pyramidCount; i++) mPyr.emplace_back(mData);

	//init storage for previous output frame to background colors
	mPrevOut = Matf4::values(mData.h, mData.w, mData.bgcol4);
	mBackground = Matf4::values(mData.h, mData.w, mData.bgcol4);
	
	//buffer for output and pyramid creation
	mFilterBuffer1 = Matf::allocate(mData.h, mData.w);
	mFilterBuffer2 = Matf::allocate(mData.h, mData.w);

	mBuffer4 = Matf4::allocate(mData.h, mData.w);
	mFilterBuffer4 = Matf4::allocate(mData.h, mData.w);
	mFilterResult4 = Matf4::allocate(mData.h, mData.w);

	mOutput = ImageFloat4(mData.h, mData.w, mData.stride4);
}

//return storage of next input frame
Image8& CpuFrame::inputDestination(int64_t frameIndex) {
	return mReadBuffer;
}

//nothing to do here
void CpuFrame::inputData(int64_t frameIndex) {
	size_t idx = frameIndex % mInput.size();
	std::swap(mReadBuffer, mInput[idx]);
}

void CpuFrame::createPyramidLevels(CpuPyramid& pyr) {
	//create pyramid levels below by downsampling level above
	for (size_t z = 0; z < mData.zMax; z++) {
		auto func = [&] (size_t r, size_t c) { return pyr.mY[z].interpBilinear(c * 2, r * 2, 0.5f, 0.5f); };
		Matf& dest = pyr.mY[z + 1];
		dest.setArea(func, mPool);
		//if (z == 0) std::printf("cpu %.14f\n", dest.at(100, 100));
		//if (z == 1) mat.saveAsBinary("f:/filterCpu.dat");
	}
}

void CpuFrame::createPyramid(int64_t frameIndex, std::span<int> hist, AffineDataFloat trf, bool warp) {
	//util::ConsoleTimer ic("cpu pyramid");
	size_t pyrIdx = frameIndex % mPyr.size();
	CpuPyramid& pyr = mPyr[pyrIdx];
	pyr.frameIndex = frameIndex;

	//fill topmost level of pyramid
	size_t yuvIdx = frameIndex % mInput.size();
	const ImageYuv& yuv = mInput[yuvIdx];
	Matf& y0 = pyr.mY[0];

	//convert input y values to float
	constexpr float f = 1.0f / 255.0f;
	auto funcConvert = [&] (size_t r) {
		const uchar* src = yuv.row(r);
		float* dest = mFilterBuffer1.addr(r, 0);
		for (size_t c = 0; c < mData.w; c++) {
			dest[c] = src[c] * f;
		}
	};
	mPool.addAndWait(funcConvert, 0, mData.h);

	if (warp) {
		//transform input
		auto funcTrf = [&] (size_t r, size_t c) {
			float x0 = float(c);
			float y0 = float(r);
			float x = std::fma(x0, trf.m00, std::fma(y0, trf.m01, trf.m02));
			float y = std::fma(x0, trf.m10, std::fma(y0, trf.m11, trf.m12));
			return mFilterBuffer1.interpBilinear(x, y).value_or(0.0f);
		};
		y0.setValues(funcTrf, mPool);

	} else {
		//filter first level of pyramid
		mFilterBuffer1.filter1D(filterKernelY, Direction::HORIZONTAL, mFilterBuffer2, mPool);
		mFilterBuffer2.filter1D(filterKernelY, Direction::VERTICAL, y0, mPool);
	}

	createPyramidLevels(pyr);
	//Matf mat = getPyramid(frameIndex); ImageMatY<float>(mat.rows(), mat.cols(), mat.cols(), mat.data(), 1.0).saveBmpPlanes("f:/test.bmp");

	std::fill(hist.begin(), hist.end(), 0);
	for (int r = 0; r < mData.h; r++) {
		const uchar* src = yuv.row(r);
		for (int c = 0; c < mData.w; c++) {
			hist[src[c]]++;
		}
	}
}

void CpuFrame::adjustPyramid(int64_t frameIndex, std::span<float> lutGamma) {
	size_t pyrIdx = (frameIndex) % mPyr.size();
	CpuPyramid& pyr = mPyr[pyrIdx];
	Matf& Y = pyr.mY[0];

	auto func = [&] (size_t r) {
		float* y = Y.addr(r, 0);
		for (size_t c = 0; c < mData.w; c++) {
			float x = y[c] * (mData.lutGammaSize - 1);
			float flx = std::floor(x);
			float dx = x - flx;
			size_t idx = (size_t) flx;
			y[c] = dx == 0.0 ? lutGamma[idx] : (1.0f - dx) * lutGamma[idx] + dx * lutGamma[idx + 1];
		}
	};
	mPool.addAndWait(func, 0, mData.h);

	createPyramidLevels(pyr);
}

void CpuFrame::computeStart(int64_t frameIndex, std::span<PointResult> results) {}

void CpuFrame::computeTerminate(int64_t frameIndex, std::span<PointResult> results) {
	//util::ConsoleTimer ic("cpu compute");
	size_t idx0 = frameIndex % mPyr.size();
	size_t idx1 = (frameIndex - 1) % mPyr.size();
	assert(mPyr[idx0].frameIndex > 0 && mPyr[idx0].frameIndex == mPyr[idx1].frameIndex + 1 && "wrong frames to compute");
	//Mat<double>::precision(16);

	auto func = [&] (FuncIndex workIndex) {
		int ir = mData.ir;
		int iw = mData.iw;
		Matd jm = Matd::allocate(iw, iw);
		Matd delta = Matd::allocate(iw, iw);
		Matd sd = Matd::allocate(6, 1ull * iw * iw);
		Matd etaMat = Matd::allocate(6, 1);
		Matd wp = Matd::allocate(3, 3);
		Matd dwp = Matd::allocate(3, 3);
		Matd g = Matd::allocate(6, 6);
		Matd I = Matd::eye(6);

		for (size_t idx = workIndex(); idx < mData.iyCount; idx = workIndex()) {
			int iy0 = int(idx);
			for (int ix0 = 0; ix0 < mData.ixCount; ix0++) {
				//pattern of forward and backwards pattern matching
				int direction = (ix0 % 2) ^ (iy0 % 2);
				CpuPyramid& pyr0 = mPyr[(frameIndex - direction) % mPyr.size()];
				CpuPyramid& pyr1 = mPyr[(frameIndex - direction + 1) % mPyr.size()];

				//start with null transform
				wp.setDiag(1.0);
				dwp.setDiag(1.0);

				// xm and ym are center of integration window
				// one pixel padding around so delta can be computed without checking borders
				// values are doubled as z level increases
				int ym = iy0 + ir + 1;
				int xm = ix0 + ir + 1;
				PointResultType result = PointResultType::RUNNING;
				int z = mData.zMax;
				double err = 0.0;

				for (; z >= mData.zMin && result >= PointResultType::RUNNING; z--) {
					Matf& Y = pyr1.mY[z];
					StridedMat<float> im = StridedMat<float>::from(Y, 0ll + ym - ir, 0ll + xm - ir, iw, iw);

					//affine transform
					for (int r = 0; r < iw; r++) {
						for (int c = 0; c < iw; c++) {
							int iy = ym - ir + c;
							int ix = xm - ir + r;
							double dx = Y.at(iy, ix + 1) / 2 - Y.at(iy, ix - 1) / 2;
							double dy = Y.at(iy + 1, ix) / 2 - Y.at(iy - 1, ix) / 2;
							int idx = r * iw + c;
							sd.at(0, idx) = dx;
							sd.at(1, idx) = dy;
							sd.at(2, idx) = dx * (r - ir);
							sd.at(3, idx) = dy * (r - ir);
							sd.at(4, idx) = dx * (c - ir);
							sd.at(5, idx) = dy * (c - ir);
						}
					}
					//if (frameIndex == 1 && ix0 == 63 && iy0 == 1 && z == mData.zMax) sd.toConsole(); //----------------

					Mat s = sd.timesTransposed();
					//s.saveAsBinary(std::format("f:/1/{}-{}-{}-{}.mat", frameIndex, z, iy0, ix0));
					//if (frameIndex == 1 && ix0 == 63 && iy0 == 1) s.toConsole(); //----------------

					double ns = s.norm1();
					LUDecompositor<double>(s).solve(I, g); //decomposing will overwrite content of s
					double gs = g.norm1();
					double rcond = 1 / (ns * gs); //reciprocal condition number
					result = (std::isnan(rcond) || rcond < mData.deps) ? PointResultType::FAIL_SINGULAR : PointResultType::RUNNING;
					//g = PseudoInverter(s, 6).inv();
					//result = g.has_value() ? PointResultType::RUNNING : PointResultType::FAIL_SINGULAR;

					int iter = 0;
					double bestErr = std::numeric_limits<double>::max();
					while (result == PointResultType::RUNNING) {
						//search for selected patch in current frame
						jm.setValues([&] (size_t r, size_t c) {
							double x = (double) (c) - ir;
							double y = (double) (r) - ir;
							double ix = xm + x * wp.at(0, 0) + y * wp.at(1, 0) + wp.at(0, 2);
							double iy = ym + x * wp.at(0, 1) + y * wp.at(1, 1) + wp.at(1, 2);
							return pyr0.mY[z].interpBilinear<double, double>(ix, iy).value_or(mData.dnan);
						});

						delta.setValues([&] (size_t r, size_t c) {
							return im.at(r, c) - jm.at(r, c);
						});

						//eta = g.times(sd.times(delta.flatToCol())) //[6 x 1]
						etaMat.setValuesByRow({ 0, 0, 1, 0, 0, 1 });
						for (int r = 0; r < 6; r++) {
							double b = 0.0;
							for (int idx = 0, cc = 0; cc < iw; cc++) {
								for (int rr = 0; rr < iw; rr++) {
									b += sd.at(r, idx) * delta.at(rr, cc);
									idx++;
								}
							}
							for (int i = 0; i < 6; i++) {
								etaMat[i][0] += g[i][r] * b;
							}
						}
						//if (frameIndex == 1 && ix0 == 48 && iy0 == 0 && iter == 1) etaMat.toConsole("cpu", 18); //------------------------

						double* eta = etaMat.data(); //[6 x 1]
						dwp.setValuesByRow(0, 0, 2, 3, { eta[2], eta[3], eta[0], eta[4], eta[5], eta[1] }); //set first 6 values
						wp = wp.times(dwp);
						//if (frameIndex == 1 && ix0 == 48 && iy0 == 0 && iter == 1) wp.toConsole("cpu", 18); //------------------------

						err = eta[0] * eta[0] + eta[1] * eta[1];
						if (std::isnan(err)) result = PointResultType::FAIL_ETA_NAN;
						if (err < mData.compMaxTol) result = PointResultType::SUCCESS_ABSOLUTE_ERR;
						if (std::abs(err - bestErr) / bestErr < mData.compMaxTol * mData.compMaxTol) result = PointResultType::SUCCESS_STABLE_ITER;
						if (err < bestErr) bestErr = err;
						iter++;
						if (iter == mData.compMaxIter && result == PointResultType::RUNNING) result = PointResultType::FAIL_ITERATIONS;
					}

					//center of integration window on next level
					ym *= 2;
					xm *= 2;

					//transformation * 2
					wp[0][2] *= 2.0;
					wp[1][2] *= 2.0;
				}
				//bring values to level 0
				double u = wp.at(0, 2);
				double v = wp.at(1, 2);
				int zp = z;

				while (z < 0) {
					xm /= 2; ym /= 2; u /= 2.0; v /= 2.0; z++;
				}
				while (z > 0) {
					xm *= 2; ym *= 2; u *= 2.0; v *= 2.0; z--;
				}

				//transformation for points with respect to center of image and level 0 of pyramid
				int idx = iy0 * mData.ixCount + ix0;
				double x0 = xm - mData.w / 2.0 + u * direction;
				double y0 = ym - mData.h / 2.0 + v * direction;
				double fdir = 1.0 - 2.0 * direction;
				double length = std::sqrt(u * u + v * v);
				results[idx] = { idx, ix0, iy0, x0, y0, u * fdir, v * fdir, result, zp, direction, length };
			}
		}
	};
	mPool.workAndWait(func, 0, mData.iyCount);
}

void CpuFrame::transform(AffineDataFloat trf, const Matf4& src, Matf4& dest, ThreadPoolBase& pool, bool isPreview, std::function<bool()> isAbort) {
	assert(src.cols() == dest.cols() && src.rows() == dest.rows() && "invalid dimensions");
	//apply transform
	auto funcWarpBack = [&] (size_t r) {
		if (isAbort()) {
			return;
		}

		for (size_t c = 0; c < src.cols(); c++) {
			float x0 = float(c);
			float y0 = float(r);
			float x = std::fmaf(x0, trf.m00, std::fmaf(y0, trf.m01, trf.m02));
			float y = std::fmaf(x0, trf.m10, std::fmaf(y0, trf.m11, trf.m12));
			if (x >= 0.0f && x <= src.width() - 1 && y >= 0.0f && y <= src.height() - 1) {
				Float4 result = src.interpBicubic(x, y);
				dest.at(r, c) = result;
			}
		}
	};
	//forward to thread pool for iteration
	pool.addAndWait(funcWarpBack, 0, src.rows());
}

void CpuFrame::outputData(int64_t frameIndex, AffineDataFloat trf) {
	//util::ConsoleTimer ic("cpu output data");
	size_t yuvidx = frameIndex % mInput.size();
	const ImageYuv& input = mInput[yuvidx];
	constexpr float f = 1.0f / 255.0f;
	auto funcConvert = [&] (size_t r, size_t c) -> Float4 { 
		return { input.at(2, r, c) * f, input.at(1, r, c) * f, input.at(0, r, c) * f, 1.0f };
	};
	mFilterBuffer4.setValues(funcConvert, mPool);
	Matf4& bgframe = (mData.bgmode == BackgroundMode::COLOR) ? mBackground : mPrevOut;
	bgframe.copyTo(mBuffer4);
	
	//apply transform
	auto funcWarpBack = [&] (size_t r) {
		for (size_t c = 0; c < mData.w; c++) {
			float x0 = float(c);
			float y0 = float(r);
			float x = std::fmaf(x0, trf.m00, std::fmaf(y0, trf.m01, trf.m02));
			float y = std::fmaf(x0, trf.m10, std::fmaf(y0, trf.m11, trf.m12));
			Float4 bg = bgframe.at(r, c);
			Float4 result = mFilterBuffer4.interpBilinear(x, y).value_or(bg);
			//if (z == 0 && r == 228 && c == 1082) std::printf("\ncpu %16.12f\n", y);
			mBuffer4.at(r, c) = result;
		}
	};
	//forward to thread pool for iteration
	mPool.addAndWait(funcWarpBack, 0, mData.h);

	//unsharp masking
	mBuffer4.filter1D(filterKernel4, Direction::HORIZONTAL, mFilterBuffer4, mPool);
	mFilterBuffer4.filter1D(filterKernel4, Direction::VERTICAL, mFilterResult4, mPool);

	//write output
	auto funcOutput = [&] (size_t r) {
		float* dest = mOutput.row(r);
		for (size_t c = 0; c < mData.w; c++) {
			Float4 pixel = mBuffer4.at(r, c) + (mBuffer4.at(r, c) - mFilterResult4.at(r, c)) * mData.unsharp4;
			*dest++ = std::clamp(pixel.f0, 0.0f, 1.0f);
			*dest++ = std::clamp(pixel.f1, 0.0f, 1.0f);
			*dest++ = std::clamp(pixel.f2, 0.0f, 1.0f);
			*dest++ = std::clamp(pixel.f3, 0.0f, 1.0f);
		}
	};
	//forward to thread pool for iteration
	mPool.addAndWait(funcOutput, 0, mData.h);

	mBuffer4.copyTo(mPrevOut);
	mOutput.index = frameIndex;
}

void CpuFrame::getOutput(int64_t frameIndex, Image8& image) const {
	//util::ConsoleTimer ic("cpu output");
	assert(frameIndex == mOutput.index && "invalid frame index");
	mOutput.convertTo(image, mPool);
	image.index = frameIndex;
}

bool CpuFrame::getOutput(int64_t frameIndex, Image8& image, int nv12stride, unsigned char* cudaNv12ptr) const {
	assert(frameIndex == mOutput.index && "invalid frame index");
	mOutput.convertTo(image, mPool);
	return true;
}

Matf CpuFrame::getTransformedOutput() const {
	return Matf::generate(mData.h, mData.w * 4ull, [&] (size_t r, size_t c) { return mBuffer4.at(r, c / 4)[c % 4]; });
}

Matf CpuFrame::getPyramid(int64_t frameIndex) const {
	size_t pyrIdx = frameIndex % mData.pyramidCount;
	return mPyr[pyrIdx].getCompletePyramid(pyrIdx, mData.pyramidRowCount, mData.w);
}

void CpuFrame::getInput(int64_t frameIndex, Image8& image) const {
	size_t idx = frameIndex % mInput.size();
	mInput[idx].convertTo(image, mPool);
}

Matf CpuFrame::CpuPyramid::getCompletePyramid(int64_t index, size_t h, size_t w) const {
	Matf out = Matf::zeros(h, w);
	size_t row = 0;
	for (const Matf& mat : mY) {
		out.setArea(row, 0, mat);
		row += mat.rows();
	}
	return out;
}
