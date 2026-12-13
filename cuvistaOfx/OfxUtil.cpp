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


#include "ofxMain.hpp"
#include "ofxUtil.hpp"
#include "ofxBanner.hpp"
#include "ErrorLogger.hpp"
#include "ImageClasses.hpp"

namespace ofx {

	bool ImageSize::operator < (const ImageSize& other) const {
		return std::tie(h, w) < std::tie(other.h, other.w);
	}


	//------------------------------------------------------------------------------------

	OfxMemory::OfxMemory() :
		mHandle { nullptr },
		mPtr { nullptr },
		siz { 0 }
	{}

	OfxMemory::OfxMemory(size_t bytes) :
		siz { bytes }
	{
		handleStatus(main.imageEffectSuite->imageMemoryAlloc(nullptr, bytes, &mHandle));
		handleStatus(main.imageEffectSuite->imageMemoryLock(mHandle, &mPtr));
	}

	OfxMemory::~OfxMemory() {
		if (mHandle) {
			handleStatus(main.imageEffectSuite->imageMemoryUnlock(mHandle));
			handleStatus(main.imageEffectSuite->imageMemoryFree(mHandle));
		}
	}


	//------------------------------------------------------------------------------------

	OfxImageFloat::OfxImageFloat(int h, int w, int stride, float* data, im::YAxisDir yDir) {
		storePtr = std::make_shared<im::ImageStore<float>>(h, w, stride, 4, (int) (h * stride * sizeof(float)), yDir, std::vector<int>{ 0, 1, 2, 3 }, 1.0f, data);
		typePtr = std::make_shared<im::ImageTypePacked<float>>(storePtr);
		colorPtr = std::make_shared<im::ImageColorRgb<float>>(typePtr);
	}

	OfxImageFloat::OfxImageFloat(int h, int w, int strideInBytes, void* data, im::YAxisDir yDir) :
		OfxImageFloat(h, w, strideInBytes / sizeof(float), static_cast<float*>(data), yDir)
	{}

	OfxImageFloat::OfxImageFloat(int h, int w, int stride, im::YAxisDir yDir) :
		OfxMemory(h * stride * sizeof(float))
	{
		storePtr = std::make_shared<im::ImageStore<float>>(h, w, stride, 4, (int) (OfxMemory::siz), yDir, std::vector<int>{ 0, 1, 2, 3 }, 1.0f, static_cast<float*>(mPtr));
		typePtr = std::make_shared<im::ImageTypePacked<float>>(storePtr);
		colorPtr = std::make_shared<im::ImageColorRgb<float>>(typePtr);
	}

	OfxImageFloat::OfxImageFloat(int h, int w, im::YAxisDir yDir) :
		OfxImageFloat(h, w, util::alignValue(w * 4, 16), yDir)
	{}

	OfxImageFloat::OfxImageFloat() :
		OfxImageFloat(0, 0)
	{}

	void OfxImageFloat::saveBmpColor(const std::string& filename) const {
		std::ofstream os(filename, std::ios::binary);
		im::BmpColorHeader(width(), height()).writeHeader(os);
		std::vector<unsigned char> imageRow(util::alignValue(width() * 3, 4));

		for (int r = 0; r < height(); r++) {
			const float* src = data() + r * stride();
			unsigned char* dest = imageRow.data();
			for (int c = 0; c < width(); c++) {
				*dest++ = (unsigned char) std::clamp(src[2] * 255.0f, 0.0f, 255.0f);
				*dest++ = (unsigned char) std::clamp(src[1] * 255.0f, 0.0f, 255.0f);
				*dest++ = (unsigned char) std::clamp(src[0] * 255.0f, 0.0f, 255.0f);
				src += 4;
			}
			os.write(reinterpret_cast<char*>(imageRow.data()), imageRow.size());
		}
	}

	void OfxImageFloat::copyTo(int y, int x, int h, int w, ImageBase<float>& dest, int destY, int destX, float alpha, ThreadPoolBase& pool) const {
		if (imageType() != dest.imageType()) {
			ImageBase<float>::copyTo(y, x, h, w, dest, destY, destX, alpha, pool);
		}

		assert(x + w <= this->width() && destY + h <= dest.height() && y + h <= this->height() && destX + w <= dest.width() && "invalid parameters for copy");

		for (int r = 0; r < h; r++) {
			const float* srcPtr = row(y + r) + x * 4;
			float* destPtr = dest.row(destY + r) + destX * 4;
			for (int c = 0; c < w; c++) {
				destPtr[0] = destPtr[0] * (1.0f - alpha) + srcPtr[0] * alpha;
				destPtr[1] = destPtr[1] * (1.0f - alpha) + srcPtr[1] * alpha;
				destPtr[2] = destPtr[2] * (1.0f - alpha) + srcPtr[2] * alpha;
				destPtr[3] = destPtr[3] * (1.0f - alpha) + alpha;
				destPtr += 4;
				srcPtr += 4;
			}
		}
	}

	void  OfxImageFloat::copyTo(int y, int x, int h, int w, ImageBase<float>& dest, int destY, int destX) const {
		if (imageType() != dest.imageType()) {
			ImageBase<float>::copyTo(y, x, h, w, dest, destY, destX);
		}

		assert(x + w <= this->width() && destY + h <= dest.height() && y + h <= this->height() && destX + w <= dest.width() && "invalid parameters for copy");

		for (int r = 0; r < h; r++) {
			const float* srcPtr = row(y + r) + x * 4;
			float* destPtr = dest.row(destY + r) + destX * 4;
			std::copy_n(srcPtr, w * 4, destPtr);
		}
	}

	void  OfxImageFloat::copyTo(ImageBase<float>& dest, int destY, int destX) const {
		copyTo(0, 0, height(), width(), dest, destY, destX);
	}

	void OfxImageFloat::copyTo(ImageBase<float>& dest) const {
		copyTo(0, 0, height(), width(), dest, 0, 0);
	}


	//----------------------------------------------------------------------------

	OfxImageByte::OfxImageByte(int h, int w, int stride, uint8_t* data) {
		storePtr = std::make_shared<im::ImageStore<uint8_t>>(h, w, stride, 4, h * stride, im::YAxisDir::UP, std::vector<int>{ 0, 1, 2, 3 }, 255, data);
		typePtr = std::make_shared<im::ImageTypePacked<uint8_t>>(storePtr);
		colorPtr = std::make_shared<im::ImageColorRgb<uint8_t>>(typePtr);
	}

	OfxImageByte::OfxImageByte(int h, int w, int stride) {
		storePtr = std::make_shared<im::ImageStore<uint8_t>>(h, w, stride, 4, h * stride, im::YAxisDir::UP, std::vector<int>{ 0, 1, 2, 3 }, 255);
		typePtr = std::make_shared<im::ImageTypePacked<uint8_t>>(storePtr);
		colorPtr = std::make_shared<im::ImageColorRgb<uint8_t>>(typePtr);
	}

	void OfxImageByte::saveBmpColor(const std::string& filename) const {
		std::ofstream os(filename, std::ios::binary);
		im::BmpColorHeader(width(), height()).writeHeader(os);
		std::vector<uint8_t> imageRow(util::alignValue(width() * 3, 4));

		for (int r = 0; r < height(); r++) {
			const uint8_t* src = data() + r * stride();
			uint8_t* dest = imageRow.data();
			for (int c = 0; c < width(); c++) {
				*dest++ = src[2];
				*dest++ = src[1];
				*dest++ = src[0];
				src += 4;
			}
			os.write(reinterpret_cast<char*>(imageRow.data()), imageRow.size());
		}
	}


	//----------------------------------------------------------------------------

	void handleStatus(OfxStatus status, StatusHandling handling, const std::string& message, std::source_location location) {
		if (status != kOfxStatOK) {
			std::string str = std::format(
				"error: {}, source: {}({}:{}) {}", 
				ofxStatsMap.at(status), location.file_name(), location.line(), location.column(), message
			);

			if (handling == StatusHandling::EXCEPTION) {
				throw OfxException(str);

			} else if (handling == StatusHandling::DEBUG) {
				debugLogger().log(str);
			}
		}
	}


	OfxBanner::OfxBanner(ImageSize siz) :
		OfxImageFloat(siz.h, siz.w)
	{
		//load banner element from base64 data
		int elemW = 2600;
		int elemH = 340;
		int stripeSize = 100;

		uchar r = 245;
		uchar g = 200;
		uchar b = 35;

		std::vector<std::vector<uchar>> colorMap = {
			{ b, g, r, 255 },
			{ 0, 0, 0, 255 }
		};
		std::vector<uchar> imageData = util::base64_decode(ofxBannerText);
		ImageBgr bannerText = ImageBgr::readBmpFile(imageData, colorMap);
		ImageBgr bannerImage(elemH, elemW);
		bannerImage.setColor(Color::rgb(r, g, b));

		for (int r = 0; r < bannerImage.height(); r++) {
			uchar* ptr = bannerImage.row(r);
			for (int c = 0; c < bannerImage.width(); c++) {
				int flag = (c + r) / stripeSize;
				if (flag & 1) std::fill_n(ptr, 3, 0);
				ptr += 3;
			}
		}

		int y = (bannerImage.height() - bannerText.height()) / 2;
		int x = (bannerImage.width() - bannerText.width()) / 2;
		bannerText.copyTo(bannerImage, y, x);

		OfxImageFloat element(elemH, elemW);
		bannerImage.convertTo(element);

		//scale to first instance
		int instanceHeight = height();
		int instanceWidth = 2600 * instanceHeight / 340;
		for (int r = 0; r < instanceHeight; r++) {
			float y = 1.0f * r / instanceHeight * element.height();
			float* ptr = row(r);
			for (int c = 0; c < instanceWidth; c++) {
				float x = 1.0f * c / instanceWidth * element.width();
				*ptr++ = element.sample(0, x, y);
				*ptr++ = element.sample(1, x, y);
				*ptr++ = element.sample(2, x, y);
				ptr++;
			}
		}

		//copy instances
		int n = width() / instanceWidth;
		for (int r = 0; r < instanceHeight; r++) {
			float* src = row(r);
			for (int i = 1; i < n; i++) {
				std::copy_n(src, instanceWidth * 4, src + i * instanceWidth * 4);
			}
		}

		//set alpha
		setColor(3, 1.0f);
	}

	ImageSize OfxBanner::bannerSize(int targetHeight, int targetWidth) {
		int h = std::min(targetHeight, targetWidth) / 8;
		int w = 2600 * h / 340;
		int n = 1;
		while (n * w < targetWidth * 2) n++;

		return { h, n * w };
	}


	//--------------------------- Mat in ofx memory ---------------

	OfxMatf::OfxMatf(size_t rows, size_t cols) :
		OfxMemory(rows * cols * sizeof(float)),
		Mat<float>(static_cast<float*>(mPtr), rows, cols, false)
	{}

	OfxMatf::OfxMatf() :
		OfxMatf(0, 0)
	{}

	OfxMatf OfxMatf::allocate(size_t rows, size_t cols) {
		return OfxMatf(rows, cols);
	}


	//------------------------------------------------------------------------------------

	OfxMatf4::OfxMatf4(size_t rows, size_t cols) :
		OfxMemory(rows * cols * sizeof(Float4)),
		Mat<Float4>(static_cast<Float4*>(mPtr), rows, cols, false)
	{}

	OfxMatf4::OfxMatf4() :
		OfxMatf4(0, 0)
	{}

	OfxMatf4 OfxMatf4::allocate(size_t rows, size_t cols) {
		return OfxMatf4(rows, cols);
	}
}
