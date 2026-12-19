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

#include "BaseData.hpp"
#include "ImageBase.hpp"

namespace im {

	class Image8;

	class ImageStretcher {

	public:
		int sourceWidth, targetWidth;
		std::vector<uint32_t> x0;
		std::vector<uint32_t> x1;
		std::vector<uint32_t> f;

		ImageStretcher(int sourceWidth, int targetWidth, int targetColums);
		ImageStretcher(const Image8& srcImage, const Image8& destImage);
		ImageStretcher();
	};


	//-----------------------------------------------------------------------

	template <class T> class ImageY : public ImageBase<T> {

	public:
		ImageY(int h, int w, int stride, T maxValue, T* data) {
			this->storePtr = std::make_shared<ImageStore<T>>(h, w, stride, 1, h * stride, YAxisDir::DOWN, std::vector<int>{ 0 }, maxValue, data);
			this->typePtr = std::make_shared<ImageTypePlanar<T>>(this->storePtr);
			this->colorPtr = std::make_shared<ImageColorYuv<T>>(this->typePtr);
		}

		ImageY(int h, int w, int stride, T maxValue) {
			this->storePtr = std::make_shared<ImageStore<T>>(h, w, stride, 1, h * stride, YAxisDir::DOWN, std::vector<int>{ 0 }, maxValue);
			this->typePtr = std::make_shared<ImageTypePlanar<T>>(this->storePtr);
			this->colorPtr = std::make_shared<ImageColorYuv<T>>(this->typePtr);
		}

		ImageY(int h, int w, T maxValue) :
			ImageY<T>(h, w, util::alignValue(w, 32), maxValue)
		{}

		ImageY() :
			ImageY<T>(0, 0, 0, 0)
		{}

		constexpr ImageType imageType() const override { return ImageType::Y; }
	};


	using ImageFloat = ImageBase<float>;


	class ImageFloat4 : public ImageBase<float> {

	public:
		ImageFloat4(int h, int w, int stride, Float4* data);
		ImageFloat4(int h, int w, int stride, float* data);
		ImageFloat4(int h, int w, int stride);
		ImageFloat4(int h, int w);
		ImageFloat4();

		constexpr ImageType imageType() const override { return ImageType::VUYX; }
	};


	class Image8 : public ImageBase<uchar> {

	public:
		ImageStretcher createStretcherFrom(const Image8& srcImage) const;
		virtual void stretchTo(Image8& destImage, const ImageStretcher& stretcher, ThreadPoolBase& pool = defaultPool) const;
	};


	class Image8yuv : public Image8 {};

	class ImageVuyx : public Image8yuv {

	public:
		ImageVuyx(int h, int w, int stride);
		ImageVuyx(int h, int w, size_t stride);
		ImageVuyx(int h, int w);
		ImageVuyx();

		static ImageVuyx readPgmFile(const std::string& filename);

		static ImageVuyx readBmpFile(const std::string& filename);

		constexpr ImageType imageType() const override { return ImageType::VUYX; }

		virtual uchar* addr(size_t idx, size_t r, size_t c) override;
		virtual const uchar* addr(size_t idx, size_t r, size_t c) const override;

		virtual uchar& at(size_t idx, size_t r, size_t c) override;
		virtual const uchar& at(size_t idx, size_t r, size_t c) const override;

		virtual uchar* row(size_t r) override;
		virtual const uchar* row(size_t r) const override;
	};


	class ImageYuv : public Image8yuv {

	public:
		ImageYuv(int h, int w, int stride);
		ImageYuv(int h, int w, size_t stride);
		ImageYuv(int h, int w);
		ImageYuv();

		static ImageYuv readPgmFile(const std::string& filename);

		static ImageYuv readBmpFile(const std::string& filename);

		constexpr ImageType imageType() const override { return ImageType::YUV; }

		virtual void convertTo(Image8& dest, ThreadPoolBase& pool = defaultPool) const;

		double lumaRms() const;

		void adjustGamma(float value);
	};


	class ImageNV12 : public Image8yuv {

	public:
		ImageNV12(int h, int w, int stride);
		ImageNV12(int h, int w);
		ImageNV12();

		constexpr ImageType imageType() const override { return ImageType::NV12; }

		Size writeText(std::string_view text, int x, int y, TextAlign alignment, int sx, int sy, const Color& fg, const Color& bg) override;
		Size writeText(std::string_view text, int x, int y, TextAlign alignment, int sx, int sy) override;
		Size writeText(std::string_view text, int x, int y, TextAlign alignment) override;
	};


	class Image8bgr : public Image8 {};

	class ImageBgr : public Image8bgr {

	private:
		static uint32_t readBytes(const uchar* ptr, int byteCount);

	public:
		ImageBgr(int h, int w);
		ImageBgr();

		constexpr ImageType imageType() const override { return ImageType::BGR; }

		static ImageBgr readBmpFile(const std::string& filename);
		static ImageBgr readBmpFile(std::span<uchar> data, std::span<std::vector<uchar>> customColorMap = {});
		static ImageBgr loadTestImage();

		virtual void saveBmpColor(const std::string& filename) const override;
	};


	class ImageBgra : public Image8bgr {

	public:
		ImageBgra(int h, int w, int stride, uchar* data);
		ImageBgra(int h, int w, int stride);
		ImageBgra(int h, int w);
		ImageBgra();

		static ImageBgra readBmpFile(const std::string& filename);

		constexpr ImageType imageType() const override { return ImageType::BGRA; }

		virtual void saveBmpColor(const std::string& filename) const override;
	};


	class ImageRgba : public Image8bgr {

	public:
		ImageRgba(int h, int w, int stride, uchar* data);
		ImageRgba(int h, int w, int stride);
		ImageRgba(int h, int w);
		ImageRgba();

		static ImageRgba readBmpFile(const std::string& filename);

		constexpr ImageType imageType() const override { return ImageType::RGBA; }
	};


	class ImageRgbaF4 : public ImageBase<float> {

	public:
		ImageRgbaF4(int h, int w, int stride, Float4* data);
		ImageRgbaF4(int h, int w, int stride, float* data);
		ImageRgbaF4(int h, int w, int stride);
		ImageRgbaF4(int h, int w);
		ImageRgbaF4();

		static ImageRgbaF4 readBmpFile(const std::string& filename);

		constexpr ImageType imageType() const override { return ImageType::RGBA; }
	};


	//implement template method here
	template <class T> void ImageBase<T>::saveBmpColor(const std::string& filename) const {
		ImageBgr bgr(height(), width());
		this->convertTo(bgr);
		bgr.saveBmpColor(filename);
	}
}
