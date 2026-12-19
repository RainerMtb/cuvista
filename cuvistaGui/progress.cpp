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

#include "progress.h"
#include "MovieFrame.hpp"
#include "MovieReader.hpp"
#include <QCloseEvent>

ProgressWindow::ProgressWindow(QWidget* parent) :
	QMainWindow(parent)
{
	ui.setupUi(this);
	resize(minimumSize());
	setWindowModality(Qt::ApplicationModal);
	connect(ui.btnStop, &QPushButton::clicked, this, &ProgressWindow::close); //connect button to close signal
}

void ProgressWindow::changeEvent(QEvent* event) {
	if (event->type() == QEvent::WindowStateChange && isMinimized()) {
		parentWidget()->showMinimized();
	}
}

void ProgressWindow::showEvent(QShowEvent* event) {
	ui.btnStop->setEnabled(true);
	ui.progressBar->reset();
}

void ProgressWindow::closeEvent(QCloseEvent* event) {
	ui.btnStop->setEnabled(false);
	event->ignore(); //hide only after output is terminated in main window
	cancel();
}

void ProgressWindow::progress(double value) {
	if (std::isfinite(value)) {
		ui.progressBar->setMaximum(1000);
		ui.progressBar->setValue((int) (value * 10.0));

	} else {
		ui.progressBar->setMaximum(0);
	}
}

void ProgressWindow::updateInput(QImage im, QString time) {
	ui.imageInput->setImage(im);
	ui.lblTimeInput->setText(time);
}

void ProgressWindow::updateOutput(QImage im, QString time) {
	ui.imageOutput->setImage(im);
	ui.lblTimeOutput->setText(time);
}

void ProgressWindow::updateStatus(QString msg) {
	ui.lblStatus->setText(msg);
}

void ProgressWindow::setBackgroundColor(QString style) {
	ui.imageInput->setStyleSheet(style);
	ui.imageOutput->setStyleSheet(style);
}

//-----------------------------------------
//-------- handle progess update ----------
//-----------------------------------------

ProgressGui::ProgressGui(MainData& data, ProgressWindow* progressWindow, FrameExecutor& executor) :
	ProgressDisplay(50),
	mProgressImage(data.h, data.w),
	mInputDisplay(data.h, data.wOut),
	mOutputDisplay(data.h, data.wOut),
	mInputImage(mInputDisplay.data(), mInputDisplay.width(), mInputDisplay.height(), mInputDisplay.stride(), QImage::Format_RGBX8888),
	mOutputImage(mOutputDisplay.data(), mOutputDisplay.width(), mOutputDisplay.height(), mOutputDisplay.stride(), QImage::Format_RGBX8888),
	mProgressWindow { progressWindow },
	mExecutor { executor },
	mStretcher(data.w, data.wOut, data.wOut * 4)
{}

void ProgressGui::update(const ProgressInfo& progress, bool force) {
	mProgressWindow->sigProgress(progress.totalProgress);

	auto timePointNow = std::chrono::steady_clock::now();
	std::chrono::nanoseconds delta = timePointNow - mTimePoint;
	bool imageDue = delta.count() / 1'000'000 > 250;

	if (imageDue && progress.readIndex > 0 && mProgressWindow->isVisible()) {
		mTimePoint = timePointNow;
		uint64_t idx = progress.readIndex - 1;
		mExecutor.getInput(idx, mProgressImage);
		mExecutor.stretchImage(mProgressImage, mInputDisplay, mStretcher);
		mProgressWindow->sigUpdateInput(mInputImage, QString::fromStdString(mExecutor.mFrame.ptsForFrameAsString(idx)));
	}
	if (imageDue && progress.writeIndex > 0 && mProgressWindow->isVisible()) {
		mTimePoint = timePointNow;
		uint64_t idx = progress.writeIndex - 1;
		mExecutor.getOutput(idx, mProgressImage);
		mExecutor.stretchImage(mProgressImage, mOutputDisplay, mStretcher);
		mProgressWindow->sigUpdateOutput(mOutputImage, QString::fromStdString(mExecutor.mFrame.ptsForFrameAsString(idx)));
	}
}

void ProgressGui::updateStatus(const std::string& msg) {
	mProgressWindow->sigUpdateStatus(QString::fromStdString(msg));
}